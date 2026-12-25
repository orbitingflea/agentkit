"""Git fetch, deterministic 3-way lossless merge, and fail-loud push for `synced/v3/`."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.memory import V3_DIRNAME, AgentKitMemoryError, HostConfig, Pool
from agentkit.memory._git_commit import (
    GIT_ERRORS,
    _auto_push,
    _commit_v3_locked,
    _git,
    _git_detail,
    _git_lookup,
    _identity_args,
    _resolve_pool_repo,
    _rev,
    _run_git,
    _sanitized_git_env,
)
from agentkit.memory._ids import mint_item_id
from agentkit.memory._journal import (
    build_journal_op,
    check_pool_owned,
    commit_and_apply_journal_locked,
    write_locked_pool,
)
from agentkit.memory._lint import (
    LintIssue,
    lint_virtual_pool,
    snapshot_pool_v3_files,
)
from agentkit.memory._locks import (
    ensure_real_state_dir,
    file_lock,
    git_lock_path,
    sha256_bytes,
)
from agentkit.memory._store import verify_v3_store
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


def _upstream_ref(repo: str, env: Mapping[str, str]) -> str:
    return _git_lookup(
        repo, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], env
    )


def has_upstream_remote(pool_root: Path) -> bool:
    """Return True when `pool_root` sits in a git repo with a configured upstream branch."""
    repo = _resolve_pool_repo(pool_root)
    try:
        return repo is not None and bool(_upstream_ref(repo, _sanitized_git_env()))
    except (OSError, subprocess.TimeoutExpired):
        return False


def _raise_issues(what: str, issues: Sequence[LintIssue]) -> None:
    if issues:
        raise AgentKitMemoryError(
            f"{what}: " + "; ".join(f"{i.file}: {i.message}" for i in issues[:5])
        )


def _check_files(files: Mapping[str, bytes]) -> None:
    _, issues = lint_virtual_pool(Pool.SYNCED, files, allow_legacy_sources=True)
    _raise_issues("synced v3 snapshot failed H1-H5 lint", issues)


def _read_disk_files(pool_root: Path) -> dict[str, bytes]:
    files, issues = snapshot_pool_v3_files(pool_root, Pool.SYNCED)
    _raise_issues("synced v3 has filesystem hazard(s)", issues)
    return files


def _parse_cat_file_batch(
    data: bytes,
    oid_entries: list[tuple[str, str]],
    stderr: bytes,
) -> dict[str, bytes]:
    blobs: dict[str, bytes] = {}
    pos = 0
    total = len(data)
    stderr_detail = stderr.decode("utf-8", errors="replace").strip()
    for oid, rel in oid_entries:
        nl = data.find(b"\n", pos)
        if nl == -1:
            detail = stderr_detail or "truncated batch output"
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({oid}): {detail}"
            )
        header = data[pos:nl].decode("utf-8", errors="replace")
        parts = header.split()
        if len(parts) != 3 or parts[0] != oid or parts[1] != "blob":
            detail = (
                f"{header}; {stderr_detail}"
                if stderr_detail
                else (header or "empty header")
            )
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({oid}): {detail}"
            )
        try:
            size = int(parts[2])
        except ValueError as exc:
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({oid}): invalid size {parts[2]!r}"
            ) from exc
        if size < 0:
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({oid}): negative size {size}"
            )
        start = nl + 1
        end = start + size
        if end >= total or data[end : end + 1] != b"\n":
            detail = stderr_detail or "truncated blob content"
            raise AgentKitMemoryError(
                f"git cat-file failed for {rel} ({oid}): {detail}"
            )
        blobs[oid] = data[start:end]
        pos = end + 1
    if pos != total:
        raise AgentKitMemoryError(
            "git cat-file failed: unexpected trailing batch output"
        )
    return blobs


def read_git_v3_snapshot(
    repo: str, rev: str, env: Mapping[str, str]
) -> dict[str, bytes]:
    """Read all `v3/` blobs from git commit `rev`."""
    listing = _git(repo, ["ls-tree", "-r", "-z", rev, "--", f"{V3_DIRNAME}/"], env)
    rel_oids: list[tuple[str, str]] = []
    unique_oids: dict[str, str] = {}
    for entry in listing.split("\0")[:-1]:
        meta, _, rel = entry.partition("\t")
        _mode, kind, oid = meta.split()
        if kind != "blob":
            continue
        rel_oids.append((rel, oid))
        unique_oids.setdefault(oid, rel)
    if not unique_oids:
        return {}
    oid_entries = list(unique_oids.items())
    batch_input = ("\n".join(oid for oid, _ in oid_entries) + "\n").encode("utf-8")
    cat = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch", "--buffer"],
        input=batch_input,
        capture_output=True,
        timeout=max(30.0, 0.01 * len(oid_entries)),
        env=dict(env),
        check=False,
    )
    if cat.returncode != 0:
        detail = (cat.stderr or cat.stdout).decode(
            "utf-8", errors="replace"
        ).strip() or f"exit {cat.returncode}"
        raise AgentKitMemoryError(f"git cat-file failed for {rev}: {detail}")
    blobs = _parse_cat_file_batch(cat.stdout, oid_entries, cat.stderr)
    return {rel: blobs[oid] for rel, oid in rel_oids}


def _commit_local_changes(pool_root: Path, repo: str, env: Mapping[str, str]) -> None:
    """Commit `v3/` writes that no commit holds yet, so that the merge sees them."""
    status = ["status", "--porcelain", "--untracked-files=all", "--", V3_DIRNAME]
    if not _git(repo, status, env):
        return
    _check_files(_read_disk_files(pool_root))
    committed = _commit_v3_locked(
        pool_root,
        Pool.SYNCED,
        message="agentkit-memory: snapshot synced v3 before sync",
        env=env,
    )
    if not committed and _git(repo, status, env):
        raise AgentKitMemoryError("synced v3 has changes that git does not commit")


def _commit_merge(
    pool_root: Path,
    repo: str,
    *,
    state_dir: Path,
    merged_files: Mapping[str, bytes],
    remote_sha: str,
    env: Mapping[str, str],
) -> None:
    """Merge non-v3 files with git, write the merged `v3/` through the journal, commit."""
    merge = _run_git(repo, ["merge", "--no-commit", "--no-ff", remote_sha], env)
    if not _rev(repo, "MERGE_HEAD", env):
        raise AgentKitMemoryError(f"git merge failed for {repo}: {_git_detail(merge)}")
    try:
        unmerged = _git(repo, ["diff", "--name-only", "--diff-filter=U", "-z"], env)
        outside = [
            path
            for path in unmerged.split("\0")
            if path and not path.startswith(f"{V3_DIRNAME}/")
        ]
        if outside:
            raise AgentKitMemoryError(
                "merge conflict outside v3: " + ", ".join(outside[:5])
            )
        before = _read_disk_files(pool_root)
        ops = [
            build_journal_op(
                rel,
                old_sha256=sha256_bytes(before.get(rel)),
                content=merged_files.get(rel),
            )
            for rel in sorted(before.keys() | merged_files.keys())
            if before.get(rel) != merged_files.get(rel)
        ]
        if ops:
            commit_and_apply_journal_locked(
                state_dir=state_dir, pool=Pool.SYNCED, pool_root=pool_root, ops=ops
            )
        _git(repo, ["add", "-A", "--", V3_DIRNAME], env)
        _git(
            repo,
            ["commit", "--no-verify", "-m", "agentkit-memory: merge synced v3"],
            env,
            config=_identity_args(repo, env),
        )
    except GIT_ERRORS:
        _run_git(repo, ["merge", "--abort"], env)
        raise


def sync_synced_pool(
    pool_root: Path,
    *,
    state_dir: Path,
    config: HostConfig | None = None,
    auto_push: bool = False,
) -> SyncMergeResult:
    """Fetch remote, deterministically merge `synced/v3/`, and optionally push via host git."""
    check_pool_owned(pool_root)
    repo = _resolve_pool_repo(pool_root)
    if repo is None:
        return SyncMergeResult(status="no_repo")
    real_state = ensure_real_state_dir(state_dir)
    env = _sanitized_git_env()
    try:
        upstream = _upstream_ref(repo, env)
        if not upstream:
            return SyncMergeResult(status="no_remote")
        _git(repo, ["fetch", "--quiet", upstream.split("/", 1)[0]], env)
    except GIT_ERRORS as exc:
        return SyncMergeResult(status="fetch_failed", error_message=str(exc))

    def _mint_for_sync(existing: AbstractSet[str]) -> str:
        return mint_item_id(
            Pool.SYNCED,
            host_tag=config.host.tag if config is not None else "a0",
            state_dir=real_state,
            existing_ids=existing,
        )

    merged = None
    try:
        with (
            write_locked_pool(real_state, Pool.SYNCED),
            file_lock(git_lock_path(real_state, repo)),
        ):
            verify_v3_store(pool_root, Pool.SYNCED)
            _commit_local_changes(pool_root, repo, env)
            local_sha = _git(repo, ["rev-parse", "HEAD"], env).strip()
            remote_sha = _git(repo, ["rev-parse", upstream], env).strip()
            if local_sha == remote_sha:
                return SyncMergeResult(status="up_to_date")
            base_sha = _git(repo, ["merge-base", local_sha, remote_sha], env).strip()
            if base_sha == local_sha:
                _check_files(read_git_v3_snapshot(repo, remote_sha, env))
                _git(repo, ["merge", "--ff-only", remote_sha], env)
                return SyncMergeResult(status="fast_forwarded")
            if base_sha != remote_sha:
                merged = merge_v3_snapshots(
                    read_git_v3_snapshot(repo, base_sha, env),
                    read_git_v3_snapshot(repo, local_sha, env),
                    read_git_v3_snapshot(repo, remote_sha, env),
                    pool=Pool.SYNCED,
                    mint_id=_mint_for_sync,
                )
                _check_files(merged.merged_files)
                _commit_merge(
                    pool_root,
                    repo,
                    state_dir=real_state,
                    merged_files=merged.merged_files,
                    remote_sha=remote_sha,
                    env=env,
                )
    except GIT_ERRORS as exc:
        return SyncMergeResult(status="error", error_message=str(exc))

    # Only commits that the remote does not have reach this point.
    push_error = _auto_push(repo, Pool.SYNCED, env) if auto_push else ""
    pushed = auto_push and not push_error
    return SyncMergeResult(
        status=(
            "push_failed"
            if push_error
            else "merged" if merged else "pushed" if pushed else "up_to_date"
        ),
        pushed=pushed,
        forked_items=merged.forked_items if merged else (),
        warnings=(push_error,) if push_error else (),
        error_message=push_error,
    )
