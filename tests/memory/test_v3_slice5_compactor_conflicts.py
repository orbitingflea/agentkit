"""E2E tests for Compactor H7 source-receipt enforcement, R1 trailers, and H5 pool isolation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import MappingProxyType

from agentkit.agent import FileSessionTarget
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
    load_routing,
    run_compactor,
    show_source,
)
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from tests.memory._compactor_mcp_client import CompactorMcpClient


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@test"], check=True
    )


def _make_config(
    tmp_path: Path,
    *,
    synced: Path | None,
    local: Path | None,
    transcript_roots: tuple[Path, ...] = (),
) -> HostConfig:
    seat = SeatProfile(
        name="compactor", runner="fake", model="test-model", effort="high"
    )
    ext_seat = SeatProfile(
        name="extractor", runner="fake", model="ext-model", effort="low"
    )
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(transcript_roots=transcript_roots),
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


def _write_transcript(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_h7_unbypassable_source_receipt_enforcement_and_resolution_trailer(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    _init_git_repo(synced)
    init_v3_pool(synced, Pool.SYNCED)
    tr_dir = tmp_path / "transcripts"
    p1 = _write_transcript(
        tr_dir / "s1.jsonl", ['{"msg": "Old rule: use port 8080 for dev server"}']
    )
    p2 = _write_transcript(
        tr_dir / "s2.jsonl", ['{"msg": "New rule: use port 9090 for dev server"}']
    )
    b1 = FileSessionTarget.from_input(p1).read()
    b2 = FileSessionTarget.from_input(p2).read()
    assert b1 is not None and b2 is not None
    src1 = b1.source_locator(
        1,
        1,
        '{"msg": "Old rule: use port 8080 for dev server"}',
        session_id="sess-1",
    )
    src2 = b2.source_locator(
        1,
        1,
        '{"msg": "New rule: use port 9090 for dev server"}',
        session_id="sess-2",
    )
    cfg = _make_config(tmp_path, synced=synced, local=None, transcript_roots=(tr_dir,))

    id_old, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="dev server, port",
        summary="Dev server listens on port 8080",
        sources=(src1,),
        body="Run the local dev server on port 8080.",
        as_of="2026-12-01",
    )
    id_new, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="dev server, port",
        summary="Dev server listens on port 9090",
        sources=(src2,),
        body="Run the local dev server on port 9090.",
        as_of="2026-12-13",
        revises=(id_old,),
    )

    def _file_only(req: OrganizerRequest) -> OrganizerResult:
        assert COMPACTOR_OPERATING_GUIDE in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": id_old, "channels": ["global"]},
                        {"op": "file", "id": id_new, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed both cards.")

    out_a = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_only},
        enforce_min_gap=False,
    )
    assert out_a.status == "applied"
    assert len(load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts) == 1

    def _cheat_resolve(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_old,
                            "id_b": id_new,
                            "action": "keep_b",
                        }
                    ]
                },
            )
            assert res.is_error and "verify_source" in res.text
        return OrganizerResult(reply="Blocked by conflict gate.")

    out_blocked = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _cheat_resolve},
        enforce_min_gap=False,
    )
    assert out_blocked.status == "runner_failed"
    assert out_blocked.error_kind == "gate_error"
    assert len(load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts) == 1

    def _verified_resolve(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_old, id_new]})
            assert not v_res.is_error
            assert "use port 8080" in v_res.text and "use port 9090" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_old,
                            "id_b": id_new,
                            "action": "keep_b",
                        }
                    ]
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Resolved conflict after verifying both sources.")

    out_ok = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _verified_resolve},
        enforce_min_gap=False,
    )
    assert out_ok.status == "applied"
    assert out_ok.conflicts_resolved == 1
    assert id_old in out_ok.deleted_ids
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts == ()
    assert lint_store(synced, None, state_dir=cfg.paths.state_dir).ok


def test_unverifiable_source_preserves_conflict_and_logs_event(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced, local=None)
    id_a, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Legacy rule",
        sources=("legacy:session:2025-01-01#1",),
        body="Legacy assertion A.",
        allow_legacy_sources=True,
    )
    id_b, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Unreachable rule",
        sources=("session:missing@deadbeef#L1-L1#sha:0123456789ab",),
        body="New assertion B.",
        revises=(id_a,),
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_a, id_b]})
            assert "legacy_unverifiable" in v_res.text
            assert "source_not_found" in v_res.text
            done = mcp.call("apply_operations", {"operations": []})
            assert not done.is_error
        return OrganizerResult(reply="Preserved unverifiable conflict.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
    )
    assert out.status in {"applied", "noop"}
    assert out.unverified_conflicts == 2
    assert len(load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts) == 1
    events_log = (cfg.paths.state_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "unverified_conflict" in events_log


def test_h5_pool_isolation_synced_never_reads_local_and_local_never_mutates_synced(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    cfg = _make_config(tmp_path, synced=synced, local=local)

    s_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="deploy, shared",
        summary="Shared deploy rule",
        sources=("repo:README.md#L1#sha:0123456789ab",),
        body="Use standard deploy flow.",
    )
    l_id, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="host-secret-marker",
        summary="Local workstation path",
        sources=("repo:local.md#L1#sha:0123456789ab",),
        body="Host cache lives at /home/alice/cache.",
    )

    def _check_synced(req: OrganizerRequest) -> OrganizerResult:
        assert l_id not in req.prompt
        assert "host-secret-marker" not in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            blocked = mcp.call("read_item", {"id": l_id})
            assert blocked.is_error and "H5" in blocked.text
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": s_id, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed synced item.")

    out_s = run_compactor(
        synced,
        local,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _check_synced},
        enforce_min_gap=False,
    )
    assert out_s.status == "applied"

    def _bad_local(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "delete_item", "id": s_id, "reason": "obsolete"}
                    ]
                },
            )
            assert res.is_error and "H5" in res.text
        return OrganizerResult(reply="Rejected H5 mutation.")

    out_bad = run_compactor(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _bad_local},
        enforce_min_gap=False,
    )
    assert out_bad.status == "runner_failed"
    assert (synced / "v3" / "items" / f"{s_id}.md").exists()

    def _record_cross(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            s_read = mcp.call("read_item", {"id": s_id})
            assert not s_read.is_error and s_read.data is not None
            assert s_read.data["read_only"] is True
            # `as_of` is the only date that says which card is newer.
            assert s_read.data["as_of"] and "recorded_at" not in s_read.data
            assert "as_of=" in req.prompt and "recorded_at" not in req.prompt
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": l_id, "channels": ["global"]},
                        {"op": "record_conflict", "id_a": l_id, "id_b": s_id},
                    ]
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Recorded cross-pool conflict.")

    out_l = run_compactor(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _record_cross},
        enforce_min_gap=False,
    )
    assert out_l.status == "applied"
    rt = load_routing(synced, local, state_dir=cfg.paths.state_dir)
    assert len(rt.conflicts) == 1
    assert rt.conflicts[0].partner_snapshot is not None
    assert rt.conflicts[0].partner_snapshot.id == s_id
    assert lint_store(synced, local, state_dir=cfg.paths.state_dir).ok

    # The kept copy of the synced card is found when the card and its redirects are lost.
    (synced / "v3" / "items" / f"{s_id}.md").unlink()
    (synced / "v3" / "redirects.tsv").write_text("bad row\n", encoding="utf-8")
    found = show_source(synced, local, s_id, state_dir=cfg.paths.state_dir)
    assert [r.ref for r in found] == list(rt.conflicts[0].partner_snapshot.sources)
