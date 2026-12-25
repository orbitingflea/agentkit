"""E2E tests for 2-step L0 buffer flush, rediscovery merge, paginated patrol resume, and quota breaker."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    init_v3_pool,
    lint_store,
    load_item,
    load_routing,
    run_compactor,
)
from agentkit.memory._compactor_scheduler import load_compactor_state
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from tests.memory._compactor_mcp_client import (
    CompactorMcpClient,
    noop_compactor_runner,
)

_SLICE_LIMIT = "agentkit.memory._compactor_slice.MAX_INPUT_TOKENS"


def _make_config(tmp_path: Path, *, synced: Path) -> HostConfig:
    seat = SeatProfile(
        name="compactor", runner="fake", model="test-model", effort="high"
    )
    ext_seat = SeatProfile(
        name="extractor", runner="fake", model="ext-model", effort="low"
    )
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=ext_seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            drawer_soft_min=2,
            drawer_soft_max=5,
            buffer_high=2,
            buffer_batch_size=10,
            patrol_interval_hours=4.0,
            min_gap_minutes=10.0,
        ),
        custom_runners=MappingProxyType({}),
    )


def test_two_step_buffer_flush_rediscovery_merge_and_redirects(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced)

    base_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="sqlite, lock",
        summary="Isolate sqlite paths per worker",
        sources=("session:s-orig@11111111#L1-L1#sha:0123456789ab",),
        body="Use temp dirs per test worker to avoid sqlite locks.",
        as_of="2026-12-01",
    )

    def _file_base(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": base_id, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed base card.")

    run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_base},
        enforce_min_gap=False,
    )

    dup_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="pytest-xdist, database locked",
        summary="Parallel pytest workers hit sqlite lock on shared db",
        sources=("session:s-new@22222222#L5-L6#sha:abcdef012345",),
        body="Separate sqlite files per pytest-xdist worker.",
        as_of="2026-12-12",
    )
    junk_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="pr status",
        summary="Merged PR #99",
        sources=("session:s-new@22222222#L9-L9#sha:abcdef012346",),
        body="Finished step 1 and merged PR #99.",
        as_of="2026-12-12",
    )

    def _agentic_flush(req: OrganizerRequest) -> OrganizerResult:
        assert COMPACTOR_OPERATING_GUIDE in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            ch = mcp.call("read_channel", {"slug": "global"})
            assert not ch.is_error and ch.data is not None
            assert any(it["id"] == base_id for it in ch.data["items"])
            res1 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "delete_item", "id": junk_id, "reason": "progress_log"}
                    ]
                },
            )
            assert not res1.is_error, res1.text
            res2 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "merge",
                            "source_ids": [dup_id],
                            "target_id": base_id,
                            "keywords": "sqlite, lock, pytest-xdist, database locked",
                            "summary": "Isolate sqlite paths per pytest-xdist worker",
                            "body": "Use per-worker temp paths for sqlite to avoid parallel locks.",
                            "rediscovery": True,
                        }
                    ]
                },
            )
            assert not res2.is_error, res2.text
        return OrganizerResult(reply="Merged rediscovery and discarded progress log.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _agentic_flush},
        enforce_min_gap=False,
    )
    assert out.status == "applied"
    assert not (synced / "v3" / "items" / f"{dup_id}.md").exists()
    assert not (synced / "v3" / "items" / f"{junk_id}.md").exists()
    merged = load_item(synced / "v3" / "items" / f"{base_id}.md", pool=Pool.SYNCED)
    assert "pytest-xdist" in merged.keywords
    assert len(merged.sources) == 2
    assert merged.as_of == "2026-12-12"
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert dup_id in rt.redirects
    assert rt.redirects[dup_id].new_ids == (base_id,)
    assert lint_store(synced, None, state_dir=cfg.paths.state_dir).ok

    log_rows = [
        json.loads(line)
        for line in (cfg.paths.state_dir / "compactor.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert log_rows[-1]["rediscovery_merges"] == 1
    assert log_rows[-1]["discarded_count"] == 1


def test_paginated_patrol_resume_and_checked_updates_only_on_final_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced)
    ids: list[str] = []
    for i in range(6):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="a1",
            keywords=f"kw-{i}, " + ("alpha " * 10),
            summary=f"Summary {i} " + ("beta " * 10),
            sources=(f"repo:f{i}.md#L1#sha:0123456789a{i}",),
            body=f"Fact {i}: " + ("important domain detail " * 22),
            as_of="2026-12-10",
        )
        ids.append(iid)

    def _file_all(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": iid, "channels": ["global"]} for iid in ids
                    ]
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed all items.")

    run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_all},
        enforce_min_gap=False,
    )

    calls = 0

    def _fail_page_2(req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return noop_compactor_runner(req)
        return OrganizerResult(
            error_kind="runner_error", error_message="boom on page 2"
        )

    monkeypatch.setattr(_SLICE_LIMIT, 3600)
    out1 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _fail_page_2},
        enforce_min_gap=False,
    )
    assert out1.status == "runner_failed"
    assert out1.pages_processed >= 1
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
        .checked_synced
        == "1970-01-01"
    )
    assert (
        load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
        .channels["global"]
        .cursor_item_id
        != ""
    )

    monkeypatch.setattr(_SLICE_LIMIT, 3600)
    out2 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": noop_compactor_runner},
        enforce_min_gap=False,
    )
    assert out2.status in {"applied", "noop"}
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
        .checked_synced
        != "1970-01-01"
    )
    assert (
        load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
        .channels["global"]
        .cursor_item_id
        == ""
    )


def test_quota_outage_trips_breaker_without_penalizing_channel(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced)
    now = 1_700_000_000.0
    out1 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={
            "fake": lambda _: OrganizerResult(
                error_kind="quota_exhausted", error_message="rate limit hit"
            )
        },
        enforce_min_gap=False,
        now_fn=lambda: now,
    )
    assert out1.status == "runner_failed"
    st = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    assert "global" not in st.channels or st.channels["global"].failures == 0

    out2 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={
            "fake": lambda _: pytest.fail(
                "should not invoke runner while quota blocked"
            )
        },
        enforce_min_gap=False,
        now_fn=lambda: now + 5.0,
    )
    assert out2.status == "quota_blocked"
