"""Unit tests for starvation-free Compactor scheduler (R6) and full-input slicing."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import (
    CompactorConfig,
    FileOp,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    PublishRequest,
    SeatProfile,
    format_channel,
    init_v3_pool,
    load_routing,
    publish,
)
from agentkit.memory._compactor import select_unit
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_due import spawn_due_compactors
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
from agentkit.memory._compactor_slice import CompactorSlice, next_slice
from agentkit.memory._routing import Channel, PoolRouting
from agentkit.memory._selector_format import _est_tokens, available_input_tokens
from agentkit.memory._stats_signals import ChannelSignal
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import SMALL_DRAWERS, append_a1, compact, host_config

_SLICE_LIMIT = "agentkit.memory._compactor_slice.MAX_INPUT_TOKENS"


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

    u1 = next_unit(rt, st, policy, now, buffer_created_at={})
    assert u1 is not None and u1.channel == "alpha"
    record_channel_failure(st, "alpha", now=now)

    u2 = next_unit(rt, st, policy, now + 10.0, buffer_created_at={})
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


def test_r6_full_input_context_pagination_bounds_every_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    sections = {
        "labels": labels,
        "global_lines": global_lines,
        "conflicts": conflicts,
        "signals": signals,
    }
    pages: list[CompactorSlice] = []
    waiting, shown = items, frozenset[str]()
    while not pages or not pages[-1].is_final_page:
        monkeypatch.setattr(_SLICE_LIMIT, max_tok)
        page = next_slice(
            wake_header="Wake: patrol on `ops`",
            guide_tokens=guide_tok,
            sections=sections,
            cards=waiting,
            shown=shown,
            page_number=len(pages) + 1,
        )
        assert page.item_ids or page.shown_lines
        pages.append(page)
        shown |= page.shown_lines
        waiting = [card for card in waiting if card[0] not in page.item_ids]
    assert len(pages) >= 3
    budget = available_input_tokens(max_tok)
    assert all(guide_tok + _est_tokens(p.section_text) <= budget for p in pages)
    assert [iid for p in pages for iid in p.item_ids] == [iid for iid, _ in items]
    assert shown == {line for lines in sections.values() for line in lines}


def test_i02_buffer_absorption_paginates_aux_sections_and_keeps_aux_only_page0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        compactor={**SMALL_DRAWERS, "buffer_high": 1, "min_gap_minutes": 0.0},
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

    bid, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="domain-00, aux",
        summary="Buffered card waiting on full aux labels",
        sources=("repo:aux.md#L1#sha:0123456789ab",),
        body="Buffered card content. " + ("card_tok " * 40),
    )
    flush_prompts: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        flush_prompts.append(req.prompt)
        ops = (
            [{"op": "file", "id": bid, "channels": ["domain-00"]}]
            if f"### {bid} " in req.prompt
            else []
        )
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call("apply_operations", {"operations": ops})
            assert not res.is_error, res.text
        return OrganizerResult(reply="Processed buffer flush slice.")

    monkeypatch.setattr(_SLICE_LIMIT, 4300)
    out = compact(
        synced, config=cfg, runner_override={"fake": runner}, enforce_min_gap=False
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"
    assert len(flush_prompts) >= 2
    seen_all = "\n".join(flush_prompts)
    for i in range(14):
        assert f"label_tok_{i:02d}" in seen_all
    assert "- global (" in flush_prompts[0]
    assert "- global (" not in flush_prompts[1]
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert bid in rt.channels["domain-00"].synced_members
    assert rt.buffer_ids == ()

    bid2, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="domain-00, aux_only",
        summary="Large buffered card after aux-only page 0",
        sources=("repo:aux2.md#L1#sha:0123456789ac",),
        body="Large buffered card. " + ("big_card_tok " * 55),
    )
    aux_only_prompts: list[str] = []

    def runner_aux_only(req: OrganizerRequest) -> OrganizerResult:
        aux_only_prompts.append(req.prompt)
        ops = (
            [{"op": "file", "id": bid2, "channels": ["domain-00"]}]
            if f"### {bid2} " in req.prompt
            else []
        )
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call("apply_operations", {"operations": ops})
            assert not res.is_error, res.text
        return OrganizerResult(reply="Processed aux-only slice.")

    monkeypatch.setattr(_SLICE_LIMIT, 3450)
    out2 = compact(
        synced,
        config=cfg,
        runner_override={"fake": runner_aux_only},
        enforce_min_gap=False,
    )
    assert out2.status == "applied", f"{out2.error_kind}: {out2.error_message}"
    assert "- global (" in aux_only_prompts[0]
    assert f"### {bid2} " not in aux_only_prompts[0]
    assert any(f"### {bid2} " in p for p in aux_only_prompts[1:])
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).buffer_ids == ()


def test_select_unit_computes_miss_counts_only_when_patrol_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000.0
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-02")
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        compactor={
            **SMALL_DRAWERS,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 10.0,
        },
    )
    i1, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="alpha",
        summary="Alpha fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Alpha body.",
    )
    i2, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="beta",
        summary="Beta fact",
        sources=("repo:b.md#L1#sha:0123456789ac",),
        body="Beta body.",
    )
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=cfg.paths.state_dir,
            ops=(
                FileOp(
                    rel_path="v3/channels/alpha.md",
                    content=format_channel(
                        slug="alpha",
                        label="Alpha",
                        scan="matched",
                        checked="2026-12-01",
                        members=(i1,),
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
                FileOp(
                    rel_path="v3/channels/beta.md",
                    content=format_channel(
                        slug="beta",
                        label="Beta",
                        scan="matched",
                        checked="2026-12-01",
                        members=(i2,),
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    snap = load_pool_snapshot(
        synced, Pool.SYNCED, synced_root=None, state_dir=cfg.paths.state_dir
    )
    signal_calls = 0

    def fake_signals(*_args: object, **_kwargs: object) -> dict[str, ChannelSignal]:
        nonlocal signal_calls
        signal_calls += 1
        return {
            "global": ChannelSignal("global", miss_count_14d=0),
            "alpha": ChannelSignal("alpha", miss_count_14d=1),
            "beta": ChannelSignal("beta", miss_count_14d=5),
        }

    monkeypatch.setattr(
        "agentkit.memory._compactor.compute_channel_signals", fake_signals
    )

    # Idle auto tick (patrol not due): never computes signals.
    idle_state = CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0)
    assert (
        select_unit(
            snap,
            mode="auto",
            channel=None,
            state=idle_state,
            config=cfg,
            state_dir=cfg.paths.state_dir,
            now=now,
        )
        is None
    )
    assert signal_calls == 0

    # Auto tick with patrol due: computes signals and honors miss_count tie-break.
    due_state = CompactorState(
        last_run_at=now - 1200.0, last_patrol_at=now - 5 * 3600.0
    )
    patrol = select_unit(
        snap,
        mode="auto",
        channel=None,
        state=due_state,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        now=now,
    )
    assert patrol is not None and patrol.kind == "patrol" and patrol.channel == "beta"
    assert signal_calls == 1

    # Explicit patrol mode still computes signals even when last_patrol_at is recent.
    explicit = select_unit(
        snap,
        mode="patrol",
        channel=None,
        state=idle_state,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        now=now,
    )
    assert (
        explicit is not None
        and explicit.kind == "patrol"
        and explicit.channel == "beta"
    )
    assert signal_calls == 2

    # Deferred patrol preempted by buffer work does not evaluate lazy miss_counts.
    defer_policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        patrol_interval_hours=0.1,
        min_gap_minutes=10.0,
        buffer_max_age_hours=1.0,
    )
    buf_id = _make_ids("s", 1)[0]
    rt_defer = _routing(
        channels={
            "alpha": Channel(
                "alpha", Pool.SYNCED, "Alpha", "matched", "2026-12-01", (i1,)
            )
        },
        buffer_ids=(buf_id,),
    )
    st_defer = CompactorState(last_run_at=now - 700.0, last_patrol_at=now - 700.0)
    preempted = next_unit(
        rt_defer,
        st_defer,
        defer_policy,
        now,
        miss_counts=lambda: pytest.fail("deferred patrol preempted by buffer"),
        buffer_created_at={buf_id: now - 7200.0},
    )
    assert preempted is not None and preempted.kind == "buffer"


def test_spawn_due_compactors_skips_synced_overlay_for_local_and_keeps_local_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000.0
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    cfg = host_config(
        state,
        synced=synced,
        local=local,
        compactor={
            **SMALL_DRAWERS,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 10.0,
        },
    )
    for pool in (Pool.SYNCED, Pool.LOCAL):
        save_compactor_state(
            state,
            pool,
            CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0),
        )

    calls: list[tuple[Pool, Path | None]] = []
    real_load = load_pool_snapshot

    def spy_load(
        pool_root: Path,
        pool: Pool,
        *,
        synced_root: Path | None,
        state_dir: Path,
    ):
        calls.append((pool, synced_root))
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    monkeypatch.setattr(
        "agentkit.memory._compactor_due.load_host_config", lambda *_a, **_kw: cfg
    )
    monkeypatch.setattr("agentkit.memory._compactor_due.load_pool_snapshot", spy_load)
    monkeypatch.setattr(
        "agentkit.memory._compactor.compute_channel_signals",
        lambda *_a, **_kw: pytest.fail(
            "compute_channel_signals must not run on idle tick"
        ),
    )

    out = spawn_due_compactors(state, spawn=False, now=now)
    assert out == {"synced": {"status": "noop"}, "local": {"status": "noop"}}
    assert calls == [(Pool.SYNCED, None), (Pool.LOCAL, None)]

    # Corrupt local item still surfaces as a validation error.
    (local / "v3" / "items" / "l-03k9ma10001.md").write_text(
        "not valid frontmatter\n", encoding="utf-8"
    )
    warnings: list[str] = []
    out_err = spawn_due_compactors(state, spawn=False, now=now, warnings=warnings)
    assert out_err["local"]["status"] == "error"
    assert warnings and "compactor spawn local failed" in warnings[0]
