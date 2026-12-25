"""Regression tests for agentic L0 buffer flush: multi-channel filing, CAS, pagination, and backoff."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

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
from tests.memory._compactor_mcp_client import CompactorMcpClient

_SLICE_LIMIT = "agentkit.memory._compactor_slice.MAX_INPUT_TOKENS"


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


def test_i09_two_channel_filing_with_channel_creation_in_one_agentic_run(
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
    calls = 0

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        with CompactorMcpClient(req.mcp_server) as mcp:
            r1 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "create_channel",
                            "slug": "alpha",
                            "label": "Alpha domain",
                        },
                        {
                            "op": "create_channel",
                            "slug": "beta",
                            "label": "Beta domain",
                        },
                    ]
                },
            )
            assert not r1.is_error, r1.text
            ch = mcp.call("read_channel", {"slug": "alpha"})
            assert (
                not ch.is_error and ch.data is not None and ch.data["slug"] == "alpha"
            )
            r2 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": bid, "channels": ["alpha", "beta"]}
                    ]
                },
            )
            assert not r2.is_error, r2.text
        return OrganizerResult(reply="Created channels and filed cross-topic card.")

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
    assert calls == 1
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

    def _flush_verify(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id1, id2]})
            assert "old rule 111" in v_res.text and "new rule 222" in v_res.text
            a_res = mcp.call(
                "apply_operations",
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
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Verified and resolved buffered conflict.")

    now = 1_700_000_000.0
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _flush_verify},
        enforce_min_gap=False,
        now_fn=lambda: now,
    )
    assert out.status == "applied"
    assert not (synced / "v3" / "items" / f"{id1}.md").exists()
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts == ()
    st = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    assert id2 not in st.buffer_items
    assert id3 in st.buffer_items and st.buffer_items[id3].flush_retry_after > now

    def _concurrent_edit_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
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
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": id3,
                            "body": "Stale overwrite attempt.",
                        }
                    ]
                },
            )
            assert res.is_error and "read_item" in res.text
        return OrganizerResult(reply="Conflict detected.")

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


def test_multipage_buffer_flush_files_all_pages_without_skipping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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

    pages_seen: list[list[str]] = []
    filed_set: set[str] = set()

    def runner(req: OrganizerRequest) -> OrganizerResult:
        visible_bufs = [
            b for b in buf_ids if f"### {b} " in req.prompt and b not in filed_set
        ]
        pages_seen.append(visible_bufs)
        with CompactorMcpClient(req.mcp_server) as mcp:
            ch = mcp.call("read_channel", {"slug": "alpha"})
            assert not ch.is_error and ch.data is not None
            assert {it["id"] for it in ch.data["items"]} >= {m1, m2}
            if visible_bufs:
                res = mcp.call(
                    "apply_operations",
                    {
                        "operations": [
                            {"op": "file", "id": b, "channels": ["alpha"]}
                            for b in visible_bufs
                        ]
                    },
                )
                assert not res.is_error, res.text
                filed_set.update(visible_bufs)
        return OrganizerResult(reply="Filed visible buffer slice.")

    monkeypatch.setattr(_SLICE_LIMIT, 3600)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": runner},
        enforce_min_gap=False,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"
    assert len(pages_seen) >= 2
    assert filed_set == set(buf_ids)
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    for b in buf_ids:
        assert b in rt.channels["alpha"].synced_members
    assert rt.buffer_ids == ()
    assert load_compactor_state(cfg.paths.state_dir, Pool.SYNCED).buffer_items == {}
