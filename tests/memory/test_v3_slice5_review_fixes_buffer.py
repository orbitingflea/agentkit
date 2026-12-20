"""Regression tests for Slice 5 L0 buffer triage & absorption review findings."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

from agentkit.agent import FileSessionTarget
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
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    format_item,
    init_v3_pool,
    load_item,
    load_routing,
    publish,
    run_compactor,
)
from agentkit.memory._compactor_scheduler import load_compactor_state


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path,
    transcript_roots: tuple[Path, ...] = (),
) -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    ext = SeatProfile(name="extractor", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(transcript_roots=transcript_roots),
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


def test_i09_supervisor_note2_two_channel_triage_preserved_and_absorbed(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    bid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="dual, topic",
        summary="Cross-topic rule",
        sources=("repo:x.md#L1#sha:0123456789ab",),
        body="Applies to both alpha and beta domains.",
    )
    prompts: list[str] = []

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        n = len(prompts)
        if n == 1:
            return OrganizerResult(
                reply=json.dumps(
                    {
                        "new_channels": [
                            {"slug": "alpha", "label": "Alpha domain"},
                            {"slug": "beta", "label": "Beta domain"},
                        ],
                        "channel_assignments": {bid: ["alpha", "beta"]},
                    }
                )
            )
        if n == 2:
            assert "triage_suggested=alpha,beta" in req.prompt
            return OrganizerResult(
                reply=json.dumps(
                    {"operations": [{"op": "file", "id": bid, "channels": ["alpha"]}]}
                )
            )
        assert "triage_suggested=alpha,beta" in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {"op": "file", "id": bid, "channels": ["alpha", "beta"]}
                    ]
                }
            )
        )

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
    )
    assert out.status == "applied"
    assert len(prompts) == 3
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert bid in rt.channels["alpha"].synced_members
    assert bid in rt.channels["beta"].synced_members


def test_i08_i15_i37_buffer_verify_cas_and_untouched_backoff(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    tr_dir = tmp_path / "tr"
    tr_dir.mkdir()
    t1, t2 = tr_dir / "s1.jsonl", tr_dir / "s2.jsonl"
    t1.write_text('{"m": "old rule 111"}\n', encoding="utf-8")
    t2.write_text('{"m": "new rule 222"}\n', encoding="utf-8")
    b1 = FileSessionTarget.from_input(t1).read()
    b2 = FileSessionTarget.from_input(t2).read()
    assert b1 is not None and b2 is not None
    src1 = b1.source_locator(1, 1, '{"m": "old rule 111"}', session_id="s1")
    src2 = b2.source_locator(1, 1, '{"m": "new rule 222"}', session_id="s2")
    cfg = _make_cfg(tmp_path, synced=synced, transcript_roots=(tr_dir,))

    id1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="rule",
        summary="Old rule",
        sources=(src1,),
        body="Use 111.",
    )
    id2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="rule",
        summary="New rule",
        sources=(src2,),
        body="Use 222.",
        revises=(id1,),
    )
    id3, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="other",
        summary="Untouched card",
        sources=("repo:u.md#L1#sha:cccccccccccc",),
        body="Stays in buffer.",
    )

    calls = 0

    def _triage_verify(req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OrganizerResult(reply=json.dumps({"verify_sources": [id1, id2]}))
        assert "old rule 111" in req.prompt and "new rule 222" in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id1,
                            "id_b": id2,
                            "action": "keep_b",
                        },
                        {"op": "file", "id": id2, "channels": ["global"]},
                    ]
                }
            )
        )

    now = 1_700_000_000.0
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _triage_verify},
        enforce_min_gap=False,
        now_fn=lambda: now,
    )
    assert out.status == "applied"
    assert not (synced / "v3" / "items" / f"{id1}.md").exists()
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts == ()
    st = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    assert id2 not in st.buffer_items
    assert id3 in st.buffer_items and st.buffer_items[id3].flush_retry_after > now

    def _concurrent_edit_runner(_req: OrganizerRequest) -> OrganizerResult:
        (synced / "v3" / "items" / f"{id3}.md").write_text(
            format_item(
                id3,
                "other",
                "Edited concurrently",
                ("repo:u.md#L1#sha:cccccccccccc",),
                "Concurrent body update!",
            ),
            encoding="utf-8",
        )
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": id3,
                            "body": "Stale overwrite attempt.",
                        }
                    ]
                }
            )
        )

    out_cas = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _concurrent_edit_runner},
        enforce_min_gap=False,
        now_fn=lambda: now + 3600.0,
    )
    assert out_cas.status == "runner_failed" and out_cas.error_kind == "conflict"
    assert (
        "Concurrent body update!"
        in load_item(synced / "v3" / "items" / f"{id3}.md", pool=Pool.SYNCED).body
    )


def test_i03_mixed_triage_pages_keep_assignments_and_direct_ops(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    b1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="p1 " + ("x" * 60),
        summary="Page 1 item " + ("y" * 60),
        sources=("repo:1.md#L1#sha:111111111111",),
        body="Body 1 " + ("detail " * 80),
    )
    b2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="p2 " + ("x" * 60),
        summary="Page 2 item " + ("y" * 60),
        sources=("repo:2.md#L1#sha:222222222222",),
        body="Body 2 " + ("detail " * 80),
    )
    calls = 0

    def _mixed_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OrganizerResult(
                reply=json.dumps(
                    {"operations": [{"op": "file", "id": b1, "channels": ["global"]}]}
                )
            )
        if calls == 2:
            return OrganizerResult(
                reply=json.dumps({"channel_assignments": {b2: ["global"]}})
            )
        return OrganizerResult(
            reply=json.dumps(
                {"operations": [{"op": "file", "id": b2, "channels": ["global"]}]}
            )
        )

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _mixed_runner},
        enforce_min_gap=False,
        max_input_tokens=3600,
    )
    assert out.status == "applied"
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert b1 in rt.channels["global"].synced_members
    assert b2 in rt.channels["global"].synced_members


def test_multipage_buffer_absorption_does_not_skip_shifted_items(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)

    m1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="alpha, existing1",
        summary="Existing alpha member one",
        sources=("repo:m1.md#L1#sha:111111111111",),
        body="Existing member one details. " + ("alpha_m1 " * 45),
    )
    m2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="alpha, existing2",
        summary="Existing alpha member two",
        sources=("repo:m2.md#L1#sha:222222222222",),
        body="Existing member two details. " + ("alpha_m2 " * 45),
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
                        label="Alpha domain",
                        scan="matched",
                        checked="2026-12-14",
                        members=(m1, m2),
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )

    buf_ids: list[str] = []
    for idx in range(3):
        bid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="a1",
            keywords=f"alpha, buffered{idx}",
            summary=f"Buffered alpha rule {idx}",
            sources=(f"repo:b{idx}.md#L1#sha:{idx:012d}",),
            body=f"Buffered card {idx} details. " + (f"buf_payload_{idx} " * 45),
        )
        buf_ids.append(bid)

    absorption_prompts: list[str] = []
    filed_per_page: list[list[str]] = []
    filed_set: set[str] = set()

    def runner(req: OrganizerRequest) -> OrganizerResult:
        if "Wake: L0 buffer triage" in req.prompt:
            in_page = [b for b in buf_ids if f"### {b} " in req.prompt]
            return OrganizerResult(
                reply=json.dumps(
                    {"channel_assignments": {b: ["alpha"] for b in in_page}}
                )
            )
        absorption_prompts.append(req.prompt)
        visible_bufs = [
            b for b in buf_ids if f"### {b} " in req.prompt and b not in filed_set
        ]
        filed_per_page.append(visible_bufs)
        filed_set.update(visible_bufs)
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {"op": "file", "id": b, "channels": ["alpha"]}
                        for b in visible_bufs
                    ]
                }
            )
        )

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
    assert 0 < len(filed_per_page[0]) < len(buf_ids)
    assert filed_set == set(buf_ids)
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    for b in buf_ids:
        assert b in rt.channels["alpha"].synced_members
    assert rt.buffer_ids == ()
    assert load_compactor_state(cfg.paths.state_dir, Pool.SYNCED).buffer_items == {}

    tight_bufs: list[str] = []
    for idx in range(2):
        bid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="a1",
            keywords=f"alpha, tight{idx}",
            summary=f"Tight-budget buffered rule {idx}",
            sources=(f"repo:t{idx}.md#L1#sha:{idx + 10:012d}",),
            body=f"Tight buffered card {idx}. " + (f"tight_payload_{idx} " * 45),
        )
        tight_bufs.append(bid)

    tight_filed: set[str] = set()

    def tight_runner(req: OrganizerRequest) -> OrganizerResult:
        if "Wake: L0 buffer triage" in req.prompt:
            in_page = [b for b in tight_bufs if f"### {b} " in req.prompt]
            return OrganizerResult(
                reply=json.dumps(
                    {"channel_assignments": {b: ["alpha"] for b in in_page}}
                )
            )
        visible = [
            b for b in tight_bufs if f"### {b} " in req.prompt and b not in tight_filed
        ]
        tight_filed.update(visible)
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {"op": "file", "id": b, "channels": ["alpha"]} for b in visible
                    ]
                }
            )
        )

    out_tight = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": tight_runner},
        enforce_min_gap=False,
        max_input_tokens=3900,
    )
    assert (
        out_tight.status == "applied"
    ), f"{out_tight.error_kind}: {out_tight.error_message}"
    assert tight_filed == set(tight_bufs)
    rt2 = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert rt2.buffer_ids == ()
    assert load_compactor_state(cfg.paths.state_dir, Pool.SYNCED).buffer_items == {}
