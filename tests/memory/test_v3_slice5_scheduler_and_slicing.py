"""Unit tests for starvation-free Compactor scheduler (R6) and full-input slicing."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    FileOp,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    PublishRequest,
    SeatProfile,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    init_v3_pool,
    load_routing,
    publish,
    run_compactor,
)
from agentkit.memory._compactor_scheduler import (
    ChannelProgress,
    CompactorState,
    ItemBackoff,
    load_compactor_state,
    next_unit,
    record_buffer_item_failure,
    record_channel_completed,
    record_channel_failure,
    save_compactor_state,
)
from agentkit.memory._compactor_slice import paginate_compactor_slices
from agentkit.memory._routing import Channel, PoolRouting
from agentkit.memory._selector_format import _est_tokens, available_input_tokens


def _make_ids(prefix: str, count: int) -> tuple[str, ...]:
    alphabet = "0123456789abcdefghjkmnpqrstvwxyz"
    out: list[str] = []
    for i in range(count):
        seq = alphabet[(i // 1024) % 32] + alphabet[(i // 32) % 32] + alphabet[i % 32]
        out.append(f"{prefix}-03k9ma10{seq}")
    return tuple(out)


def _routing(
    *,
    channels: dict[str, Channel],
    buffer_ids: tuple[str, ...] = (),
) -> PoolRouting:
    item_ids = tuple(
        sorted({*buffer_ids, *(m for ch in channels.values() for m in ch.members)})
    )
    return PoolRouting(
        pool=Pool.SYNCED,
        root=Path("/tmp/fake-synced"),
        item_ids=item_ids,
        channels=channels,
        buffer_ids=buffer_ids,
        conflicts=(),
        redirects=(),
    )


def test_r6_min_gap_and_quota_breaker_skip() -> None:
    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        min_gap_minutes=10.0,
        patrol_interval_hours=4.0,
    )
    ch = Channel(
        "global", Pool.SYNCED, "Global rules", "always", "2026-01-01", _make_ids("s", 2)
    )
    rt = _routing(channels={"global": ch})
    st = CompactorState(last_run_at=now - 300.0, last_patrol_at=now - 20_000.0)

    assert next_unit(rt, st, policy, now, enforce_min_gap=True) is None
    assert next_unit(rt, st, policy, now, enforce_min_gap=False) is not None


def test_r6_reserved_patrol_beats_aged_buffer_and_oversized_channel() -> None:
    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        drawer_soft_max=5,
        buffer_high=2,
        buffer_max_age_hours=6.0,
        patrol_interval_hours=4.0,
        min_gap_minutes=10.0,
    )
    buf = _make_ids("s", 4)
    ch_global = Channel(
        "global", Pool.SYNCED, "Global", "always", "2026-12-01", _make_ids("s", 2)
    )
    ch_big = Channel(
        "big", Pool.SYNCED, "Big", "matched", "2026-12-10", _make_ids("s", 10)
    )
    ch_old = Channel(
        "alpha", Pool.SYNCED, "Alpha", "matched", "2026-12-01", _make_ids("s", 3)
    )
    rt = _routing(
        channels={"global": ch_global, "big": ch_big, "alpha": ch_old}, buffer_ids=buf
    )
    st = CompactorState(last_run_at=now - 900.0, last_patrol_at=now - 5 * 3600.0)

    unit = next_unit(
        rt,
        st,
        policy,
        now,
        miss_counts={"alpha": 7, "global": 2},
        buffer_created_at={b: now - 10 * 3600.0 for b in buf},
    )
    assert unit is not None
    assert unit.kind == "patrol"
    assert unit.channel == "alpha"


def test_r6_failing_patrol_channel_backs_off_without_starving_peers() -> None:
    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        patrol_interval_hours=4.0,
        min_gap_minutes=0.0,
    )
    ch_a = Channel(
        "alpha", Pool.SYNCED, "Alpha", "matched", "2026-12-01", _make_ids("s", 2)
    )
    ch_b = Channel(
        "beta", Pool.SYNCED, "Beta", "matched", "2026-12-02", _make_ids("s", 2)
    )
    rt = _routing(channels={"alpha": ch_a, "beta": ch_b})
    st = CompactorState(last_patrol_at=now - 5 * 3600.0)

    u1 = next_unit(rt, st, policy, now)
    assert u1 is not None and u1.channel == "alpha"
    record_channel_failure(st, "alpha", now=now)

    u2 = next_unit(rt, st, policy, now + 10.0)
    assert u2 is not None and u2.kind == "patrol" and u2.channel == "beta"


def test_r6_aged_buffer_beats_oversized_and_no_progress_prevents_l0_starvation() -> (
    None
):
    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        drawer_soft_max=5,
        buffer_high=3,
        buffer_max_age_hours=6.0,
        buffer_batch_size=2,
        patrol_interval_hours=4.0,
        min_gap_minutes=0.0,
    )
    buf = _make_ids("s", 4)
    ch_big = Channel(
        "big", Pool.SYNCED, "Big", "matched", "2026-12-13", _make_ids("s", 8)
    )
    rt = _routing(channels={"big": ch_big}, buffer_ids=buf)
    st = CompactorState(last_patrol_at=now - 60.0)

    # Priority 3: aged buffer beats oversized channel
    u_aged = next_unit(
        rt,
        st,
        policy,
        now,
        buffer_created_at={
            buf[0]: now - 7 * 3600.0,
            **{b: now - 60.0 for b in buf[1:]},
        },
    )
    assert u_aged is not None and u_aged.kind == "buffer"
    assert u_aged.buffer_ids == (buf[0], buf[1])

    # Priority 4: fresh high-count buffer yields to eligible oversized channel
    fresh_times = {b: now - 60.0 for b in buf}
    u_over = next_unit(rt, st, policy, now, buffer_created_at=fresh_times)
    assert u_over is not None and u_over.kind == "oversized" and u_over.channel == "big"

    # After oversized completes without shrinking <= drawer_soft_max, no_progress_until lets L0 run
    record_channel_completed(
        st,
        "big",
        member_count=8,
        policy=policy,
        now=now,
        was_patrol=False,
        was_oversized=True,
    )
    assert st.channels["big"].no_progress_until > now
    u_high = next_unit(rt, st, policy, now + 60.0, buffer_created_at=fresh_times)
    assert u_high is not None and u_high.kind == "buffer"
    assert len(u_high.buffer_ids) == 2


def test_r6_per_item_flush_backoff_prevents_hol_blocking() -> None:
    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        buffer_high=2,
        buffer_max_age_hours=6.0,
        buffer_batch_size=2,
        patrol_interval_hours=4.0,
        min_gap_minutes=0.0,
    )
    buf = _make_ids("s", 3)
    rt = _routing(channels={}, buffer_ids=buf)
    st = CompactorState(last_patrol_at=now)
    record_buffer_item_failure(st, buf[0], now=now)

    unit = next_unit(
        rt,
        st,
        policy,
        now + 30.0,
        buffer_created_at={
            buf[0]: now - 10 * 3600.0,
            buf[1]: now - 60.0,
            buf[2]: now - 30.0,
        },
    )
    assert unit is not None and unit.kind == "buffer"
    assert buf[0] not in unit.buffer_ids
    assert unit.buffer_ids == (buf[1], buf[2])


def test_compactor_state_persistence_roundtrip(tmp_path: Path) -> None:
    st = CompactorState(
        last_run_at=100.5,
        last_patrol_at=50.25,
        channels={
            "ops": ChannelProgress(
                retry_after=200.0,
                failures=2,
                no_progress_until=300.0,
                no_progress_count=1,
                cursor_item_id="s-03k9ma10001",
                small_streak=2,
            )
        },
        buffer_items={
            "s-03k9ma10002": ItemBackoff(flush_retry_after=400.0, failures=1)
        },
    )
    save_compactor_state(tmp_path, Pool.SYNCED, st)
    loaded = load_compactor_state(tmp_path, Pool.SYNCED)
    assert loaded.last_run_at == 100.5
    assert loaded.last_patrol_at == 50.25
    assert loaded.channels["ops"].cursor_item_id == "s-03k9ma10001"
    assert loaded.channels["ops"].small_streak == 2
    assert loaded.buffer_items["s-03k9ma10002"].failures == 1


def test_r6_full_input_context_pagination_bounds_every_section() -> None:
    max_tok = 900
    guide_tok = 150
    labels = [
        f"- ch-{i:02d} (scan=matched, count=10): " + ("topic " * 15) for i in range(25)
    ]
    global_lines = [
        f"- s-03k9ma100{i:02d} [2026-12-13]: " + ("rule " * 14) for i in range(20)
    ]
    conflicts = [
        "- (s-03k9ma10001, s-03k9ma10002) status=open " + ("note " * 12)
        for _ in range(10)
    ]
    signals = [f"- signal_{i}: " + ("detail " * 10) for i in range(10)]
    items = [
        (f"s-03k9ma100{i:02d}", f"### s-03k9ma100{i:02d}\n" + ("fact sentence " * 25))
        for i in range(12)
    ]

    slices = paginate_compactor_slices(
        wake_header="Wake: patrol on `ops`",
        guide_tokens=guide_tok,
        channel_labels=labels,
        global_lines=global_lines,
        conflict_lines=conflicts,
        signal_lines=signals,
        primary_items=items,
        max_input_tokens=max_tok,
    )
    assert len(slices) >= 3
    budget = available_input_tokens(max_tok)
    for idx, slc in enumerate(slices):
        assert guide_tok + _est_tokens(slc.section_text) <= budget
        assert slc.is_final_page == (idx + 1 == len(slices))

    # Resuming after cursor skips already-processed primary items
    resumed = paginate_compactor_slices(
        wake_header="Wake: patrol on `ops`",
        guide_tokens=guide_tok,
        channel_labels=labels[:2],
        global_lines=global_lines[:2],
        conflict_lines=[],
        signal_lines=[],
        primary_items=items,
        cursor_item_id="s-03k9ma10008",
        max_input_tokens=max_tok,
    )
    seen_ids = [iid for s in resumed for iid in s.item_ids]
    assert seen_ids == ["s-03k9ma10009", "s-03k9ma10010", "s-03k9ma10011"]


def test_i02_buffer_absorption_paginates_aux_sections_and_keeps_aux_only_page0(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    ext = SeatProfile(name="extractor", runner="fake", model="m", effort="low")
    cfg = HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=tmp_path / "state"
        ),
        extractor=ExtractorConfig(profile=ext),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            drawer_soft_min=2,
            drawer_soft_max=5,
            buffer_high=1,
            buffer_batch_size=10,
            patrol_interval_hours=4.0,
            min_gap_minutes=0.0,
        ),
        custom_runners=MappingProxyType({}),
    )

    extra_ch_ops = [
        FileOp(
            rel_path=f"v3/channels/domain-{i:02d}.md",
            content=format_channel(
                slug=f"domain-{i:02d}",
                label=f"Domain {i:02d} " + (f"label_tok_{i:02d} " * 18),
                scan="matched",
                checked="2026-12-14",
                members=(),
                pool=Pool.SYNCED,
            ).encode("utf-8"),
        )
        for i in range(14)
    ]
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=cfg.paths.state_dir,
            ops=tuple(extra_ch_ops),
            auto_commit=False,
        )
    )

    bid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="domain-00, aux",
        summary="Buffered card waiting on full aux labels",
        sources=("repo:aux.md#L1#sha:0123456789ab",),
        body="Buffered card content. " + ("card_tok " * 40),
    )
    absorption_prompts: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        if "Wake: L0 buffer triage" in req.prompt:
            if f"### {bid} " in req.prompt:
                return OrganizerResult(
                    reply=json.dumps({"channel_assignments": {bid: ["domain-00"]}})
                )
            return OrganizerResult(reply=json.dumps({"channel_assignments": {}}))
        absorption_prompts.append(req.prompt)
        if "label_tok_13" in req.prompt:
            return OrganizerResult(
                reply=json.dumps(
                    {
                        "operations": [
                            {"op": "file", "id": bid, "channels": ["domain-00"]}
                        ]
                    }
                )
            )
        return OrganizerResult(reply=json.dumps({"operations": []}))

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": runner},
        enforce_min_gap=False,
        max_input_tokens=4300,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"
    assert len(absorption_prompts) >= 2
    seen_all = "\n".join(absorption_prompts)
    for i in range(14):
        assert f"label_tok_{i:02d}" in seen_all
    assert "- global (" in absorption_prompts[0]
    assert "- global (" not in absorption_prompts[1]
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert bid in rt.channels["domain-00"].synced_members
    assert rt.buffer_ids == ()

    # Aux-only page 0 (no item fits alongside aux page 0) is still presented, not skipped.
    bid2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="domain-00, aux_only",
        summary="Large buffered card after aux-only page 0",
        sources=("repo:aux2.md#L1#sha:0123456789ac",),
        body="Large buffered card. " + ("big_card_tok " * 55),
    )
    aux_only_prompts: list[str] = []

    def runner_aux_only(req: OrganizerRequest) -> OrganizerResult:
        if "Wake: L0 buffer triage" in req.prompt:
            if f"### {bid2} " in req.prompt:
                return OrganizerResult(
                    reply=json.dumps({"channel_assignments": {bid2: ["domain-00"]}})
                )
            return OrganizerResult(reply=json.dumps({"channel_assignments": {}}))
        aux_only_prompts.append(req.prompt)
        if f"### {bid2} " in req.prompt:
            return OrganizerResult(
                reply=json.dumps(
                    {
                        "operations": [
                            {"op": "file", "id": bid2, "channels": ["domain-00"]}
                        ]
                    }
                )
            )
        return OrganizerResult(reply=json.dumps({"operations": []}))

    out2 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": runner_aux_only},
        enforce_min_gap=False,
        max_input_tokens=3600,
    )
    assert out2.status == "applied", f"{out2.error_kind}: {out2.error_message}"
    assert "- global (" in aux_only_prompts[0]
    assert f"### {bid2} " not in aux_only_prompts[0]
    assert any(f"### {bid2} " in p for p in aux_only_prompts[1:])
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).buffer_ids == ()
