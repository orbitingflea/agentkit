"""Regression tests for PR #396 pre-merge and follow-up review findings (#403, #407)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    AgentKitMemoryError,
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
    run_compactor,
)
from agentkit.memory._compactor_context import (
    RunAccumulator,
    format_compactor_commit_message,
    record_compactor_notes,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._git_commit import _resolve_pool_repo
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._source import mint_repo_source
from agentkit.memory._store import init_v3_pool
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
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-qm", "initial")
    return _git(repo, "rev-parse", "HEAD")


def _make_local_config(
    tmp_path: Path, *, local: Path, state_dir: Path, repo_root: Path | None = None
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
            layout=StoreLayout(local=local),
            state_dir=state_dir,
            sources=SourcesConfig(repo_root=repo_root),
        ),
        extractor=ExtractorConfig(profile=ext_seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat, min_gap_minutes=0.0),
        custom_runners=MappingProxyType({}),
    )


def test_i02_pruning_guide_qualifies_git_backed_recovery() -> None:
    assert (
        "In git-backed pools, committed deletions remain recoverable"
        in COMPACTOR_OPERATING_GUIDE
    )


def test_i03_and_i09_ops_validation_rejects_bad_reasons_and_cold_channel(
    tmp_path: Path,
) -> None:
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(local, Pool.LOCAL)
    iid, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Card 1",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Card 1.",
        auto_commit=False,
    )
    from agentkit.memory._compactor_context import load_pool_snapshot

    snap = load_pool_snapshot(local, Pool.LOCAL, synced_root=None, state_dir=state)
    with pytest.raises(ValidationError, match="cold"):
        compile_compactor_operations(
            pool=Pool.LOCAL,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=[{"op": "create_channel", "slug": "cold", "label": "Archive"}],
            host_tag="a1",
            state_dir=state,
        )
    for bad_reason in ("stale_junk", "   "):
        with pytest.raises(ValidationError, match="reason"):
            compile_compactor_operations(
                pool=Pool.LOCAL,
                routing=snap.routing,
                items=snap.items,
                before_files=snap.before_files,
                operations=[{"op": "delete_item", "id": iid, "reason": bad_reason}],
                host_tag="a1",
                state_dir=state,
            )


def test_i04_and_i08_notes_strip_nul_and_stay_out_of_synced_commits() -> None:
    acc = RunAccumulator()
    acc.deleted_reasons.append(("s-1", "no_longer_useful"))
    record_compactor_notes(acc, "Dropped /home/alice/secret\x00 and l-42 reference.")
    assert acc.notes == ["Dropped /home/alice/secret and l-42 reference."]
    assert "\x00" not in acc.notes[0]

    synced_msg = format_compactor_commit_message(Pool.SYNCED, "patrol", acc)
    assert "Deleted:\n- s-1 (no_longer_useful)" in synced_msg
    assert "Notes:" not in synced_msg
    assert "/home/alice" not in synced_msg
    assert "l-42" not in synced_msg

    local_msg = format_compactor_commit_message(Pool.LOCAL, "patrol", acc)
    assert "Deleted:\n- s-1 (no_longer_useful)" in local_msg
    assert "Notes:\n- Dropped /home/alice/secret and l-42 reference." in local_msg
    assert "\x00" not in local_msg


def test_i16_init_v3_pool_tolerates_git_init_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._store as store_mod

    def _boom(_root: Path) -> bool:
        raise AgentKitMemoryError("git unavailable")

    monkeypatch.setattr(store_mod, "ensure_local_pool_git_repo", _boom)
    local = tmp_path / "local"
    init_v3_pool(local, Pool.LOCAL)
    assert (local / "v3" / "channels" / "global.md").is_file()


def test_403_symlinked_git_rejected_by_init_and_commit_snapshot(tmp_path: Path) -> None:
    victim = tmp_path / "victim-repo"
    initial_sha = _init_git_repo(victim)

    local = tmp_path / "local-poisoned"
    local.mkdir()
    (local / ".git").symlink_to(victim / ".git")

    with pytest.raises(ValidationError, match="symlink"):
        init_v3_pool(local, Pool.LOCAL)
    assert not (local / "v3").exists()
    assert _resolve_pool_repo(local) is None

    # Even if .git is replaced with a symlink after init, commit_v3_snapshot must not
    # touch the symlink target repository.
    local_after = tmp_path / "local-after"
    init_v3_pool(local_after, Pool.LOCAL)
    git_dir = local_after / ".git"
    assert git_dir.is_dir() and not git_dir.is_symlink()
    subprocess.run(["rm", "-rf", str(git_dir)], check=True)
    git_dir.symlink_to(victim / ".git")

    assert _resolve_pool_repo(local_after) is None
    res = commit_v3_snapshot(local_after, Pool.LOCAL, state_dir=tmp_path / "state-403")
    assert not res.committed
    assert any("symlink" in w for w in res.warnings)
    assert _git(victim, "rev-parse", "HEAD") == initial_sha

    # Synced pools with a symlinked .git are also rejected.
    synced = tmp_path / "synced-poisoned"
    init_v3_pool(synced, Pool.SYNCED)
    (synced / ".git").symlink_to(victim / ".git")
    assert _resolve_pool_repo(synced) is None
    res_s = commit_v3_snapshot(synced, Pool.SYNCED, state_dir=tmp_path / "state-403")
    assert not res_s.committed
    assert any("symlink" in w for w in res_s.warnings)
    assert _git(victim, "rev-parse", "HEAD") == initial_sha


def test_403_init_v3_pool_propagates_validation_error_from_ensure_local_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._store as store_mod

    def _val_err(_root: Path) -> bool:
        raise ValidationError("local pool .git cannot be a symlink")

    monkeypatch.setattr(store_mod, "ensure_local_pool_git_repo", _val_err)
    with pytest.raises(ValidationError, match="symlink"):
        init_v3_pool(tmp_path / "local-val", Pool.LOCAL)


def test_407_record_compactor_notes_scrubs_declared_secrets_and_credentials() -> None:
    acc = RunAccumulator()
    declared = "CUSTOM_RUNNER_SECRET_VAL_777"
    gh_tok = "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    record_compactor_notes(
        acc,
        (
            f"Saw {declared} and {gh_tok} plus "
            "api_key=live_secret_value_123456 and https://alice:topsecretpw@db.example.com/app"
        ),
        secrets=(declared,),
    )
    assert len(acc.notes) == 1
    note = acc.notes[0]
    assert declared not in note
    assert gh_tok not in note
    assert "live_secret_value_123456" not in note
    assert "topsecretpw" not in note
    assert "[REDACTED_SECRET]" in note


def test_407_compactor_scrubs_notes_and_verified_excerpts_across_flush_and_patrol(
    tmp_path: Path,
) -> None:
    local = tmp_path / "local-407"
    state = tmp_path / "state-407"
    repo = tmp_path / "repo-407"
    repo.mkdir()
    src_line = "Config uses api_key=from_verified_source_999999 for staging"
    (repo / "cfg.txt").write_text(src_line + "\n", encoding="utf-8")
    src_ref = mint_repo_source("cfg.txt", 1, 1, src_line)

    init_v3_pool(local, Pool.LOCAL)
    cfg = _make_local_config(tmp_path, local=local, state_dir=state, repo_root=repo)

    id_flush, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="flush-card",
        summary="Flush card",
        sources=(src_ref,),
        body="References cfg.txt.",
    )
    id_patrol, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="patrol-card",
        summary="Patrol card",
        sources=(src_ref,),
        body="Also references cfg.txt.",
    )

    runner_secret_r1 = "RUNNER_SECRET_ROUND1_ALPHA"
    runner_secret_r2 = "RUNNER_SECRET_ROUND2_BETA"
    copied_tok = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    verified_texts: list[str] = []

    def _flush_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_flush]})
            verified_texts.append(v_res.text)
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_item",
                            "id": id_flush,
                            "reason": "no_longer_useful",
                        },
                        {"op": "file", "id": id_patrol, "channels": ["global"]},
                    ],
                    "notes": (
                        f"Flush saw {runner_secret_r1}, {runner_secret_r2}, {copied_tok}, "
                        "and api_key=from_verified_source_999999"
                    ),
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(
            reply="Flushed items.",
            secrets=(runner_secret_r1, runner_secret_r2),
        )

    out_flush = run_compactor(
        None,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=state,
        mode="flush",
        runner_override={"fake": _flush_runner},
        enforce_min_gap=False,
        repo_root=repo,
    )
    assert out_flush.status == "applied"
    assert len(verified_texts) == 1
    assert "from_verified_source_999999" not in verified_texts[0]
    assert "[REDACTED_SECRET]" in verified_texts[0]

    patrol_secret = "PATROL_DECLARED_SECRET_88888"

    def _patrol_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            mcp.call("verify_source", {"ids": [id_patrol]})
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_item",
                            "id": id_patrol,
                            "reason": "no_longer_useful",
                        }
                    ],
                    "notes": (
                        f"Patrol saw {patrol_secret} and Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456"
                    ),
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Patrolled.", secrets=(patrol_secret,))

    out_patrol = run_compactor(
        None,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=state,
        mode="patrol",
        channel="global",
        runner_override={"fake": _patrol_runner},
        enforce_min_gap=False,
        repo_root=repo,
    )
    assert out_patrol.status == "applied"

    audit_log = (state / "compactor.jsonl").read_text(encoding="utf-8")
    git_log = _git(local, "log", "--format=%B")
    all_notes = "\n".join((*out_flush.notes, *out_patrol.notes))

    for leaked in (
        runner_secret_r1,
        runner_secret_r2,
        copied_tok,
        "from_verified_source_999999",
        patrol_secret,
        "eyJhbGciOiJIUzI1NiJ9.abcdef123456",
    ):
        assert leaked not in all_notes
        assert leaked not in audit_log
        assert leaked not in git_log

    assert "Notes:" in git_log
    assert "[REDACTED_SECRET]" in git_log
    assert "[REDACTED_SECRET]" in audit_log


def test_pr412_i04_i05_synced_symlink_pool_and_nested_repo_git_symlink_rejected(
    tmp_path: Path,
) -> None:
    target_repo = tmp_path / "target-repo"
    target_repo.mkdir()
    _git(target_repo, "init", "-b", "main")
    _git(target_repo, "config", "user.name", "Test")
    _git(target_repo, "config", "user.email", "test@example.com")
    (target_repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(target_repo, "add", "seed.txt")
    _git(target_repo, "commit", "-m", "seed")

    state = tmp_path / "state"
    state.mkdir()

    # I05: symlinked Pool.SYNCED root must be rejected
    symlinked_synced = tmp_path / "synced-link"
    symlinked_synced.symlink_to(target_repo)
    assert _resolve_pool_repo(symlinked_synced) is None
    res_sym = commit_v3_snapshot(
        symlinked_synced, Pool.SYNCED, state_dir=state, message="should skip"
    )
    assert res_sym.committed is False
    assert any("cannot be a symlink" in w for w in res_sym.warnings)

    # I04: nested synced pool whose ancestor real_repo/.git is a symlink must be rejected under lock
    outer = tmp_path / "outer"
    nested = outer / "subpool"
    nested.mkdir(parents=True)
    init_v3_pool(nested, Pool.SYNCED, checked_date="2026-12-14")
    (outer / ".git").symlink_to(target_repo / ".git")
    from agentkit.memory._git_commit import (
        _commit_v3_snapshot_locked,
        _sanitized_git_env,
    )

    warnings: list[str] = []
    ok, _ = _commit_v3_snapshot_locked(
        os.path.realpath(outer),
        "subpool/v3",
        nested,
        Pool.SYNCED,
        message="nested skip",
        env=_sanitized_git_env(),
        warnings=warnings,
    )
    assert ok is False
    assert any(".git cannot be a symlink" in w for w in warnings)


def test_pr412_i01_i03_i08_runner_secrets_scrubbed_in_excerpts_retries_and_triage_errors(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    custom_secret = "PLAIN_CUSTOM_SECRET_VAL_777"
    src_file = repo / "note.txt"
    src_file.write_text(
        f"context mentions {custom_secret} directly\n", encoding="utf-8"
    )
    src_ref = mint_repo_source(
        "note.txt", 1, 1, f"context mentions {custom_secret} directly"
    )

    local = tmp_path / "local"
    state = tmp_path / "state"
    local.mkdir()
    state.mkdir()
    init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-14")
    item_id, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="t1",
        keywords="k1, k2",
        summary="custom secret source",
        sources=[src_ref],
        body="Durable fact.",
        as_of="2026-12-14",
        auto_commit=False,
    )

    seat = SeatProfile(name="s", runner="fake", model="m", effort="high")
    cfg = HostConfig(
        host=HostIdentity(id="h1", tag="t1"),
        paths=HostPaths(
            layout=StoreLayout(local=local),
            state_dir=state,
            sources=SourcesConfig(repo_root=repo),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=True, model_enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat),
        custom_runners=MappingProxyType({}),
    )

    def _flush_err_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "file",
                            "id": item_id,
                            "channels": [f"missing-{custom_secret}"],
                        }
                    ]
                },
            )
            assert res.is_error
        return OrganizerResult(reply="Failed to file.", secrets=(custom_secret,))

    out_buf = run_compactor(
        None,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=state,
        mode="flush",
        runner_override={"fake": _flush_err_runner},
        enforce_min_gap=False,
        repo_root=repo,
    )
    assert out_buf.status == "runner_failed"
    assert custom_secret not in out_buf.error_message
    assert "*" * len(custom_secret) in out_buf.error_message
    assert custom_secret not in (state / "compactor.jsonl").read_text(encoding="utf-8")

    retry_secret = "SLICE_RETRY_SECRET_555"

    def _patrol_retry_fail(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            bad = mcp.call("apply_operations", {"operations": [{"op": "unknown_op"}]})
            assert bad.is_error
        return OrganizerResult(
            reply=None,
            error_kind="runner_error",
            error_message=f"failed after {retry_secret}",
            secrets=(retry_secret,),
        )

    out_patrol = run_compactor(
        None,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=state,
        mode="patrol",
        channel="global",
        runner_override={"fake": _patrol_retry_fail},
        enforce_min_gap=False,
        repo_root=repo,
    )
    assert out_patrol.status == "runner_failed"
    assert retry_secret not in out_patrol.error_message
    assert "*" * len(retry_secret) in out_patrol.error_message
    assert retry_secret not in (state / "compactor.jsonl").read_text(encoding="utf-8")
