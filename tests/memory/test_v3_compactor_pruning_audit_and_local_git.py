"""Tests for Compactor pruning guidance, per-deletion audit trail, and local-only git archival."""

from __future__ import annotations

import json
import os
import subprocess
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
    ValidationError,
    WriteLintConfig,
    append_item,
    commit_v3_snapshot,
    init_v3_pool,
    run_compactor,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_ops import (
    DELETE_ITEM_REASONS,
    compile_compactor_operations,
)
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from tests.memory._compactor_mcp_client import CompactorMcpClient


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout


def _init_git(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")


def _make_config(
    tmp_path: Path, *, synced: Path | None, local: Path | None = None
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
            min_gap_minutes=0.0,
        ),
        custom_runners=MappingProxyType({}),
    )


def test_pruning_guide_reasons_and_cold_drawer_rejection(tmp_path: Path) -> None:
    assert "no_longer_useful" in COMPACTOR_OPERATING_GUIDE
    assert (
        "obsolete|progress_log|superseded|no_longer_useful" in COMPACTOR_OPERATING_GUIDE
    )
    assert "recoverable in git history" in COMPACTOR_OPERATING_GUIDE
    assert "cold" in COMPACTOR_OPERATING_GUIDE
    assert DELETE_ITEM_REASONS == frozenset(
        {"obsolete", "progress_log", "superseded", "no_longer_useful"}
    )

    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    iid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="retired",
        summary="Retired project setting",
        sources=("repo:old.md#L1#sha:0123456789ab",),
        body="Still accurate historically but project is retired.",
        as_of="2025-01-01",
    )
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)

    for reason in sorted(DELETE_ITEM_REASONS):
        plan = compile_compactor_operations(
            pool=Pool.SYNCED,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=[{"op": "delete_item", "id": iid, "reason": reason}],
            host_tag="a1",
            state_dir=state,
        )
        assert plan.deleted_reasons == ((iid, reason),)

    with pytest.raises(ValidationError, match="reason"):
        compile_compactor_operations(
            pool=Pool.SYNCED,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=[{"op": "delete_item", "id": iid}],
            host_tag="a1",
            state_dir=state,
        )

    with pytest.raises(ValidationError, match="invalid reason"):
        compile_compactor_operations(
            pool=Pool.SYNCED,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=[{"op": "delete_item", "id": iid, "reason": "stale_junk"}],
            host_tag="a1",
            state_dir=state,
        )

    with pytest.raises(ValidationError, match="cold"):
        compile_compactor_operations(
            pool=Pool.SYNCED,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=[
                {"op": "create_channel", "slug": "cold", "label": "Cold archive"}
            ],
            host_tag="a1",
            state_dir=state,
        )


def test_patrol_deletion_audit_trail_in_jsonl_and_git_commit_with_recovery(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    _init_git(synced)
    init_v3_pool(synced, Pool.SYNCED)
    _git(synced, "add", "v3")
    _git(synced, "commit", "-qm", "init v3")
    cfg = _make_config(tmp_path, synced=synced)

    old_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="retired, migration",
        summary="Legacy migration step",
        sources=("repo:mig.md#L1#sha:0123456789ab",),
        body="Accurate detail about a finished 2024 migration.",
        as_of="2024-06-01",
    )

    def _file_old(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": old_id, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed old card.")

    run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_old},
        enforce_min_gap=False,
    )

    attempts = 0

    def _patrol_runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal attempts
        with CompactorMcpClient(req.mcp_server) as mcp:
            attempts += 1
            bad = mcp.call(
                "apply_operations",
                {"operations": [{"op": "delete_item", "id": old_id}]},
            )
            assert bad.is_error and "reason" in bad.text
            attempts += 1
            good = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_item",
                            "id": old_id,
                            "reason": "no_longer_useful",
                        }
                    ],
                    "notes": "Pruned finished migration card.\nResolution: pair=s-a,s-b revs=1,2 hashes=3,4 host=fake",
                },
            )
            assert not good.is_error, good.text
        return OrganizerResult(reply="Pruned finished migration card.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _patrol_runner},
        enforce_min_gap=False,
    )
    assert out.status == "applied"
    assert attempts == 2
    assert out.deleted_reasons == ((old_id, "no_longer_useful"),)
    assert len(out.notes) == 1
    assert not (synced / "v3" / "items" / f"{old_id}.md").exists()

    log_rows = [
        json.loads(line)
        for line in (cfg.paths.state_dir / "compactor.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    last_row = log_rows[-1]
    assert last_row["deleted"] == [{"id": old_id, "reason": "no_longer_useful"}]
    assert len(last_row["notes"]) == 1
    assert "Pruned finished migration card." in last_row["notes"][0]

    commit_msg = _git(synced, "show", "-s", "--format=%B", "HEAD")
    assert "Deleted:" in commit_msg
    assert f"- {old_id} (no_longer_useful)" in commit_msg
    assert "Notes:" not in commit_msg
    assert "Resolution:" not in commit_msg

    recovered = _git(synced, "show", f"HEAD~1:v3/items/{old_id}.md")
    assert "finished 2024 migration" in recovered


def test_buffer_triage_preserves_explicit_discard_reasons_and_notes(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    _init_git(synced)
    init_v3_pool(synced, Pool.SYNCED)
    _git(synced, "add", "v3")
    _git(synced, "commit", "-qm", "init v3")
    cfg = _make_config(tmp_path, synced=synced)

    id_obj, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="retired-a",
        summary="Low-value card A",
        sources=("repo:a.md#L1#sha:0123456789aa",),
        body="Low-value card A.",
    )
    id_map, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="obsolete-b",
        summary="Obsolete card B",
        sources=("repo:b.md#L1#sha:0123456789ab",),
        body="Obsolete card B.",
    )
    id_default, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="pr-log",
        summary="Progress log C",
        sources=("repo:c.md#L1#sha:0123456789ac",),
        body="Merged PR #12.",
    )
    id_direct, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="superseded-d",
        summary="Superseded card D",
        sources=("repo:d.md#L1#sha:0123456789ad",),
        body="Superseded card D.",
    )

    def _triage_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_item",
                            "id": id_obj,
                            "reason": "no_longer_useful",
                        },
                        {"op": "delete_item", "id": id_map, "reason": "obsolete"},
                        {
                            "op": "delete_item",
                            "id": id_default,
                            "reason": "progress_log",
                        },
                        {
                            "op": "delete_item",
                            "id": id_direct,
                            "reason": "superseded",
                        },
                    ],
                    "notes": "Cleaned four buffered cards with explicit reasons.",
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Cleaned four buffered cards.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _triage_runner},
        enforce_min_gap=False,
    )
    assert out.status == "applied"
    reasons_by_id = dict(out.deleted_reasons)
    assert reasons_by_id == {
        id_obj: "no_longer_useful",
        id_map: "obsolete",
        id_default: "progress_log",
        id_direct: "superseded",
    }

    log_rows = [
        json.loads(line)
        for line in (cfg.paths.state_dir / "compactor.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {e["id"]: e["reason"] for e in log_rows[-1]["deleted"]} == reasons_by_id
    assert log_rows[-1]["notes"] == [
        "Cleaned four buffered cards with explicit reasons."
    ]

    commit_msg = _git(synced, "show", "-s", "--format=%B", "HEAD")
    for iid, reason in reasons_by_id.items():
        assert f"- {iid} ({reason})" in commit_msg
    assert "Notes:" not in commit_msg


def test_local_init_cutover_git_archival_and_never_auto_pushed(tmp_path: Path) -> None:
    cli_local = tmp_path / "cli-local"
    rc = cli_main(["init", "--local", str(cli_local), "--json"])
    assert rc == 0
    assert (cli_local / ".git").is_dir()
    assert _git(cli_local, "remote").strip() == ""
    assert "init local v3 snapshot" in _git(cli_local, "log", "-n1", "--format=%s")

    # Configure a bare remote on local pool and verify auto_push NEVER pushes local.
    bare = tmp_path / "local-remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-q")
    _git(cli_local, "remote", "add", "origin", str(bare))
    branch = _git(cli_local, "symbolic-ref", "--short", "HEAD").strip()
    _git(cli_local, "config", f"branch.{branch}.remote", "origin")
    _git(cli_local, "config", f"branch.{branch}.merge", f"refs/heads/{branch}")

    cfg = _make_config(tmp_path, synced=None, local=cli_local)
    lid, pub_res = append_item(
        cli_local,
        Pool.LOCAL,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="local-only",
        summary="Local workstation cache path",
        sources=("repo:local.md#L1#sha:0123456789ab",),
        body="Use /var/tmp/cache on this host.",
        auto_push=True,
    )
    assert pub_res.git is not None and pub_res.git.committed and not pub_res.git.pushed
    assert _git(bare, "branch").strip() == ""

    snap_res = commit_v3_snapshot(
        cli_local, Pool.LOCAL, state_dir=cfg.paths.state_dir, auto_push=True
    )
    assert not snap_res.pushed
    assert _git(bare, "branch").strip() == ""

    def _delete_local(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_item",
                            "id": lid,
                            "reason": "no_longer_useful",
                        }
                    ],
                    "notes": "Host cache moved.",
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Host cache moved.")

    out_local = run_compactor(
        None,
        cli_local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        auto_push=True,
        runner_override={"fake": _delete_local},
        enforce_min_gap=False,
    )
    assert out_local.status == "applied"
    assert _git(bare, "branch").strip() == ""
    assert not (cli_local / "v3" / "items" / f"{lid}.md").exists()
    assert f"- {lid} (no_longer_useful)" in _git(
        cli_local, "show", "-s", "--format=%B", "HEAD"
    )
    assert "/var/tmp/cache" in _git(cli_local, "show", f"HEAD~1:v3/items/{lid}.md")
