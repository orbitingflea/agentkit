"""Low-level git tree inspection, native merge commits, and WAL apply."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentkit.memory import V3_DIRNAME, AgentKitMemoryError, Pool
from agentkit.memory._git_commit import (
    _commit_v3_snapshot_locked,
    _git_detail,
    _identity_args,
    _run_git,
    _v3_tree_matches_head,
)
from agentkit.memory._journal import build_journal_op, commit_and_apply_journal_locked
from agentkit.memory._lint import lint_virtual_pool, snapshot_pool_v3_files
from agentkit.memory._locks import sha256_bytes


def validate_sync_snapshot(
    snapshot: Mapping[str, bytes], *, label: str = "synced v3 snapshot"
) -> str | None:
    """Run H1–H5 lint on a virtual `synced/v3/` snapshot, returning an error summary or None."""
    _, lint_issues = lint_virtual_pool(Pool.SYNCED, snapshot, allow_legacy_sources=True)
    if not lint_issues:
        return None
    return f"{label} failed H1-H5 lint: " + "; ".join(
        f"{i.file}: {i.message}" for i in lint_issues[:5]
    )


def read_git_v3_snapshot(
    repo: str, rev: str, rel_v3: str, env: Mapping[str, str]
) -> dict[str, bytes]:
    """Read all `v3/` blobs from git commit `rev`, preserving `v3/...` relative keys."""
    ls = _run_git(repo, ["ls-tree", "-r", "-z", rev, "--", rel_v3], env)
    if ls.returncode != 0:
        raise AgentKitMemoryError(f"git ls-tree failed for {rev}: {_git_detail(ls)}")
    prefix = f"{rel_v3}/"
    files: dict[str, bytes] = {}
    for entry in ls.stdout.split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob" or not path.startswith(prefix):
            continue
        rel = f"{V3_DIRNAME}/{path[len(prefix):]}"
        cat = subprocess.run(
            ["git", "-C", repo, "cat-file", "blob", parts[2]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30.0,
            env=dict(env),
            check=False,
        )
        if cat.returncode != 0:
            detail = (cat.stderr or cat.stdout).decode(
                "utf-8", errors="replace"
            ).strip() or f"exit {cat.returncode}"
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({parts[2]}): {detail}"
            )
        files[rel] = cat.stdout
    return files


def apply_v3_snapshot_via_journal_locked(
    pool_root: Path,
    state_dir: Path,
    new_files: Mapping[str, bytes],
) -> None:
    """Apply a merged `synced/v3/` snapshot atomically via the WAL recovery journal."""
    before, fs_issues = snapshot_pool_v3_files(pool_root, Pool.SYNCED)
    if fs_issues:
        raise AgentKitMemoryError(
            "store filesystem hazard(s): "
            + "; ".join(f"{i.file}: {i.message}" for i in fs_issues[:3])
        )
    journal_ops: list[dict[str, Any]] = []
    for rel in sorted(set(before) | set(new_files)):
        old_bytes = before.get(rel)
        new_bytes = new_files.get(rel)
        if old_bytes == new_bytes:
            continue
        journal_ops.append(
            build_journal_op(rel, old_sha256=sha256_bytes(old_bytes), content=new_bytes)
        )
    if not journal_ops:
        return
    commit_and_apply_journal_locked(
        state_dir=state_dir,
        pool=Pool.SYNCED,
        pool_root=pool_root,
        ops=journal_ops,
    )


def create_merge_commit(
    repo: str,
    rel_v3: str,
    *,
    pool_root: Path,
    state_dir: Path,
    merged_files: Mapping[str, bytes],
    remote_sha: str,
    message: str,
    env: Mapping[str, str],
) -> str | None:
    """Run native git 3-way merge for non-v3 files, apply merged `v3/`, and commit."""
    merge_proc = _run_git(repo, ["merge", "--no-commit", "--no-ff", remote_sha], env)
    if (
        _run_git(repo, ["rev-parse", "--verify", "-q", "MERGE_HEAD"], env).returncode
        != 0
    ):
        return _git_detail(merge_proc)
    prefix = f"{rel_v3}/"
    unmerged = _run_git(repo, ["diff", "--name-only", "--diff-filter=U", "-z"], env)
    outside = [
        p
        for p in unmerged.stdout.split("\0")
        if p and p != rel_v3 and not p.startswith(prefix)
    ]
    if unmerged.returncode != 0 or outside:
        _run_git(repo, ["merge", "--abort"], env)
        return (
            f"non-{rel_v3} merge conflict: " + ", ".join(outside[:5])
            if outside
            else _git_detail(unmerged)
        )
    try:
        apply_v3_snapshot_via_journal_locked(pool_root, state_dir, merged_files)
        add_proc = _run_git(repo, ["add", "-A", "--", rel_v3], env)
        if add_proc.returncode != 0:
            raise AgentKitMemoryError(_git_detail(add_proc))
        commit_proc = _run_git(
            repo,
            [*_identity_args(repo, env), "commit", "--no-verify", "-m", message],
            env,
        )
        if commit_proc.returncode != 0:
            raise AgentKitMemoryError(_git_detail(commit_proc))
    except (OSError, AgentKitMemoryError, subprocess.TimeoutExpired) as exc:
        _run_git(repo, ["merge", "--abort"], env)
        return str(exc)
    return None


def ensure_local_v3_committed_locked(
    real_repo: str,
    rel_v3: str,
    pool_root: Path,
    env: Mapping[str, str],
    warnings: list[str],
) -> str | None:
    """Commit any uncommitted local `synced/v3/` writes before sync."""
    if _v3_tree_matches_head(real_repo, rel_v3, env):
        return None
    disk_files, fs_issues = snapshot_pool_v3_files(pool_root, Pool.SYNCED)
    if fs_issues:
        return "uncommitted synced v3 has filesystem hazard(s): " + "; ".join(
            f"{i.file}: {i.message}" for i in fs_issues[:3]
        )
    lint_err = validate_sync_snapshot(disk_files, label="uncommitted synced v3")
    if lint_err is not None:
        return lint_err
    committed, has_head = _commit_v3_snapshot_locked(
        real_repo,
        rel_v3,
        pool_root,
        Pool.SYNCED,
        message="agentkit-memory: snapshot synced v3 before sync",
        env=env,
        warnings=warnings,
    )
    if not has_head or (
        not committed and not _v3_tree_matches_head(real_repo, rel_v3, env)
    ):
        return "failed committing uncommitted local synced v3 changes before sync"
    return None
