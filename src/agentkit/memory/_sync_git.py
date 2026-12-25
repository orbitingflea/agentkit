"""Git fetch, deterministic 3-way lossless merge, and fail-loud push for `synced/v3/`."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.memory import V3_DIRNAME, AgentKitMemoryError, HostConfig, Pool
from agentkit.memory._git_commit import (
    _attempt_auto_push,
    _git_detail,
    _head_sha,
    _resolve_pool_repo,
    _resolve_rel_v3,
    _run_git,
    _sanitized_git_env,
)
from agentkit.memory._ids import mint_item_id
from agentkit.memory._journal import check_pool_owned, write_locked_pool
from agentkit.memory._locks import ensure_real_state_dir, file_lock, git_lock_path
from agentkit.memory._store import verify_v3_store
from agentkit.memory._sync_git_ops import (
    create_merge_commit,
    ensure_local_v3_committed_locked,
    read_git_v3_snapshot,
    validate_sync_snapshot,
)
from agentkit.memory._sync_merge import merge_v3_snapshots


@dataclass(frozen=True, slots=True)
class SyncMergeResult:
    """Outcome of syncing `synced/v3/` with its configured git upstream."""

    status: Literal[
        "no_repo",
        "no_remote",
        "up_to_date",
        "fast_forwarded",
        "merged",
        "pushed",
        "fetch_failed",
        "push_failed",
        "error",
    ]
    pushed: bool = False
    forked_items: tuple[tuple[str, str], ...] = ()
    warnings: tuple[str, ...] = ()
    error_message: str = ""


def _upstream_ref(real_repo: str, env: Mapping[str, str]) -> str | None:
    up = _run_git(
        real_repo,
        ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        env,
    )
    return up.stdout.strip() or None if up.returncode == 0 else None


def has_upstream_remote(pool_root: Path) -> bool:
    """Return True when `pool_root` sits in a git repo with a configured upstream branch."""
    real_repo = _resolve_pool_repo(pool_root)
    if real_repo is None:
        return False
    try:
        return _upstream_ref(real_repo, _sanitized_git_env()) is not None
    except (OSError, subprocess.TimeoutExpired):
        return False


def sync_synced_pool(
    pool_root: Path,
    *,
    state_dir: Path,
    config: HostConfig | None = None,
    auto_push: bool = False,
) -> SyncMergeResult:
    """Fetch remote, deterministically merge `synced/v3/`, and optionally push via host git."""
    check_pool_owned(pool_root)
    real_repo = _resolve_pool_repo(pool_root)
    if real_repo is None:
        return SyncMergeResult(status="no_repo")
    real_state = ensure_real_state_dir(state_dir)
    rel_v3 = _resolve_rel_v3(pool_root, real_repo)
    if rel_v3 is None:
        return SyncMergeResult(
            status="error",
            error_message=f"v3 dir {os.path.realpath(pool_root / V3_DIRNAME)} outside git repo {real_repo}",
        )

    env = _sanitized_git_env()
    warnings: list[str] = []

    try:
        upstream = _upstream_ref(real_repo, env)
        if upstream is None:
            return SyncMergeResult(status="no_remote")
        fetch = _run_git(
            real_repo, ["fetch", "--quiet", upstream.split("/", 1)[0]], env
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return SyncMergeResult(
            status="fetch_failed",
            error_message=f"git fetch failed: {exc}",
        )
    if fetch.returncode != 0:
        return SyncMergeResult(
            status="fetch_failed",
            error_message=f"git fetch failed: {_git_detail(fetch)}",
        )

    status: Literal[
        "up_to_date",
        "fast_forwarded",
        "merged",
        "pushed",
        "push_failed",
        "error",
    ] = "up_to_date"
    forked_items: tuple[tuple[str, str], ...] = ()
    need_push = False
    host_tag = config.host.tag if config is not None else "a0"

    def _mint_for_sync(existing: AbstractSet[str]) -> str:
        return mint_item_id(
            Pool.SYNCED,
            host_tag=host_tag,
            state_dir=real_state,
            existing_ids=existing,
        )

    try:
        with (
            write_locked_pool(real_state, Pool.SYNCED),
            file_lock(git_lock_path(real_state, real_repo)),
        ):
            verify_v3_store(pool_root, Pool.SYNCED)
            commit_err = ensure_local_v3_committed_locked(
                real_repo, rel_v3, pool_root, env, warnings
            )
            if commit_err is not None:
                return SyncMergeResult(
                    status="error",
                    warnings=tuple(warnings),
                    error_message=commit_err,
                )
            local_sha = _head_sha(real_repo, env)
            rem_proc = _run_git(real_repo, ["rev-parse", upstream], env)
            if not local_sha or rem_proc.returncode != 0 or not rem_proc.stdout.strip():
                return SyncMergeResult(
                    status="error",
                    warnings=tuple(warnings),
                    error_message=f"cannot resolve HEAD or {upstream}: {_git_detail(rem_proc)}",
                )
            remote_sha = rem_proc.stdout.strip()
            if local_sha != remote_sha:
                mb_proc = _run_git(
                    real_repo, ["merge-base", local_sha, remote_sha], env
                )
                if mb_proc.returncode != 0:
                    return SyncMergeResult(
                        status="error",
                        warnings=tuple(warnings),
                        error_message=f"cannot find merge-base: {_git_detail(mb_proc)}",
                    )
                base_sha = mb_proc.stdout.strip()
                if base_sha == remote_sha:
                    need_push = auto_push
                elif base_sha == local_sha:
                    rem_snap = read_git_v3_snapshot(real_repo, remote_sha, rel_v3, env)
                    snap_err = validate_sync_snapshot(rem_snap)
                    if snap_err is not None:
                        return SyncMergeResult(
                            status="error",
                            warnings=tuple(warnings),
                            error_message=snap_err,
                        )
                    ff = _run_git(real_repo, ["merge", "--ff-only", remote_sha], env)
                    if ff.returncode != 0:
                        return SyncMergeResult(
                            status="error",
                            warnings=tuple(warnings),
                            error_message=f"git ff merge failed: {_git_detail(ff)}",
                        )
                    status = "fast_forwarded"
                else:
                    base_snap = read_git_v3_snapshot(real_repo, base_sha, rel_v3, env)
                    ours_snap = read_git_v3_snapshot(real_repo, local_sha, rel_v3, env)
                    rem_snap = read_git_v3_snapshot(real_repo, remote_sha, rel_v3, env)
                    sm = merge_v3_snapshots(
                        base_snap,
                        ours_snap,
                        rem_snap,
                        pool=Pool.SYNCED,
                        mint_id=_mint_for_sync,
                    )
                    snap_err = validate_sync_snapshot(sm.merged_files)
                    if snap_err is not None:
                        return SyncMergeResult(
                            status="error",
                            warnings=tuple(warnings),
                            error_message=snap_err,
                        )
                    m_err = create_merge_commit(
                        real_repo,
                        rel_v3,
                        pool_root=pool_root,
                        state_dir=real_state,
                        merged_files=sm.merged_files,
                        remote_sha=remote_sha,
                        message="agentkit-memory: merge synced v3",
                        env=env,
                    )
                    if m_err is not None:
                        return SyncMergeResult(
                            status="error",
                            warnings=tuple(warnings),
                            error_message=f"git merge commit failed: {m_err}",
                        )
                    forked_items = sm.forked_items
                    status = "merged"
                    need_push = auto_push
    except (OSError, AgentKitMemoryError, subprocess.TimeoutExpired) as exc:
        return SyncMergeResult(
            status="error",
            warnings=tuple(warnings),
            error_message=str(exc),
        )

    pushed = False
    error_message = ""
    if need_push:
        pushed, push_err = _attempt_auto_push(real_repo, Pool.SYNCED, env, warnings)
        if push_err:
            status = "push_failed"
            error_message = push_err
        elif pushed and status == "up_to_date":
            status = "pushed"

    return SyncMergeResult(
        status=status,
        pushed=pushed,
        forked_items=forked_items,
        warnings=tuple(warnings),
        error_message=error_message,
    )
