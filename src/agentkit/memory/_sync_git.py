"""Git fetch, deterministic 3-way lossless merge, and fail-loud push for `synced/v3/`."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit._slots import fsync_dir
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
    atomic_write_json,
    ensure_real_state_dir,
    file_lock,
    git_lock_path,
    read_regular_bytes,
    sha256_bytes,
    state_subdir,
)
from agentkit.memory._store import verify_v3_store
from agentkit.memory._sync_merge import merge_v3_snapshots
from agentkit.memory._types import (
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    STORE_TOML_FILENAME,
)

# What `snapshot_pool_v3_files` reads. Git merges every other file on its own.
_CARD_DIRS = (f"{V3_DIRNAME}/{ITEMS_DIRNAME}/", f"{V3_DIRNAME}/{CHANNELS_DIRNAME}/")
_INDEX_FILES = tuple(
    f"{V3_DIRNAME}/{name}"
    for name in (STORE_TOML_FILENAME, CONFLICTS_FILENAME, REDIRECTS_FILENAME)
)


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


def read_git_v3_snapshot(
    repo: str, rev: str, env: Mapping[str, str]
) -> dict[str, bytes]:
    """Read the files of the pool from git commit `rev`."""
    listing = _git(
        repo, ["ls-tree", "-r", "-z", rev, "--", *_CARD_DIRS, *_INDEX_FILES], env
    )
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
    blobs: dict[str, bytes] = {}
    pos = 0
    for oid, rel in oid_entries:
        start = cat.stdout.find(b"\n", pos) + 1
        header = cat.stdout[pos:start].decode("utf-8", errors="replace").split()
        if len(header) != 3 or header[1] != "blob":
            raise AgentKitMemoryError(f"git cat-file failed for {rel}: {header}")
        pos = start + int(header[2]) + 1
        blobs[oid] = cat.stdout[start : pos - 1]
    return {rel: blobs[oid] for rel, oid in rel_oids}


def _commit_local_changes(pool_root: Path, repo: str, env: Mapping[str, str]) -> None:
    """Commit `v3/` writes that no commit holds yet, so that the merge sees them."""
    ignored = ["ls-files", "--others", "--ignored", "--exclude-standard", "--"]
    paths = _git(repo, [*ignored, *_CARD_DIRS], env).splitlines()
    if cards := [path for path in paths if path.endswith(".md")]:
        raise AgentKitMemoryError(
            "git ignores cards of the synced pool; remove the ignore rule: "
            + ", ".join(cards[:5])
        )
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


def _merge_commit(
    repo: str,
    *,
    merged_files: Mapping[str, bytes],
    remote_sha: str,
    env: Mapping[str, str],
) -> str:
    """Commit the merge in a scratch checkout: the pool never holds an unfinished merge."""
    with tempfile.TemporaryDirectory(prefix="agentkit-memory-merge-") as scratch:
        tree = os.path.join(scratch, "pool")
        _git(repo, ["worktree", "add", "--quiet", "--detach", tree, "HEAD"], env)
        try:
            merge = _run_git(tree, ["merge", "--no-commit", "--no-ff", remote_sha], env)
            if not _rev(tree, "MERGE_HEAD", env):
                raise AgentKitMemoryError(
                    f"git merge failed for {repo}: {_git_detail(merge)}"
                )
            for rel in _read_disk_files(Path(tree)):
                Path(tree, rel).unlink()
            for rel, content in merged_files.items():
                path = Path(tree, rel)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            unmerged = _git(tree, ["diff", "--name-only", "--diff-filter=U"], env)
            others = [
                path
                for path in unmerged.splitlines()
                if path not in _INDEX_FILES and not path.startswith(_CARD_DIRS)
            ]
            if others:
                raise AgentKitMemoryError(
                    "merge conflict outside the pool files: " + ", ".join(others[:5])
                )
            _git(tree, ["add", "-A", "-f", "--", V3_DIRNAME], env)
            _git(
                tree,
                ["commit", "--no-verify", "-m", "agentkit-memory: merge synced v3"],
                env,
                config=_identity_args(repo, env),
            )
            return _rev(tree, "HEAD", env)
        finally:
            _run_git(repo, ["worktree", "remove", "--force", tree], env)


def _pending_ff_path(state_dir: Path, repo: str) -> Path:
    digest = hashlib.sha256(repo.encode("utf-8")).hexdigest()
    return state_subdir(state_dir, "sync") / f"{digest}.ff.json"


def _clear_pending_ff(ff_path: Path) -> None:
    ff_path.unlink(missing_ok=True)
    fsync_dir(ff_path.parent)


def _finish_pending_ff(
    pool_root: Path,
    repo: str,
    *,
    state_dir: Path,
    env: Mapping[str, str],
) -> bool:
    """Advance `HEAD` after a fast-forward whose WAL already applied `v3/`."""
    ff_path = _pending_ff_path(state_dir, repo)
    if not ff_path.exists():
        return False
    raw = read_regular_bytes(ff_path)
    if raw is None:
        raise AgentKitMemoryError(
            f"pending fast-forward marker is not a regular file: {ff_path}"
        )
    marker = json.loads(raw.decode("utf-8"))
    base_sha = str(marker["base_sha"])
    target_sha = str(marker["target_sha"])
    if _rev(repo, "HEAD", env) != base_sha or not _rev(
        repo, f"{target_sha}^{{commit}}", env
    ):
        _clear_pending_ff(ff_path)
        return False
    base_files = read_git_v3_snapshot(repo, base_sha, env)
    target_files = read_git_v3_snapshot(repo, target_sha, env)
    before = _read_disk_files(pool_root)
    changed = [
        rel
        for rel in base_files.keys() | target_files.keys()
        if base_files.get(rel) != target_files.get(rel)
    ]
    if not changed or not all(
        before.get(rel) == target_files.get(rel) for rel in changed
    ):
        _clear_pending_ff(ff_path)
        return False
    _git(repo, ["add", "-A", "--", V3_DIRNAME], env)
    _git(repo, ["merge", "--ff-only", target_sha], env)
    _clear_pending_ff(ff_path)
    return True


def _fast_forward_to_commit(
    pool_root: Path,
    repo: str,
    *,
    state_dir: Path,
    local_sha: str,
    local_files: Mapping[str, bytes],
    target_files: Mapping[str, bytes],
    target_sha: str,
    env: Mapping[str, str],
    record_ff: bool = False,
) -> None:
    """Write target `v3/` through the journal, then fast-forward to `target_sha`."""
    _run_git(repo, ["update-index", "-q", "--refresh"], env)
    _git(repo, ["read-tree", "--dry-run", "-m", "-u", "HEAD", target_sha], env)
    before = _read_disk_files(pool_root)
    ops = [
        build_journal_op(
            rel,
            old_sha256=sha256_bytes(before.get(rel)),
            content=target_files.get(rel),
        )
        for rel in sorted(local_files.keys() | target_files.keys())
        if before.get(rel) != target_files.get(rel)
    ]
    ff_path = _pending_ff_path(state_dir, repo) if record_ff and ops else None
    if ff_path is not None:
        atomic_write_json(ff_path, {"base_sha": local_sha, "target_sha": target_sha})
    if ops:
        commit_and_apply_journal_locked(
            state_dir=state_dir, pool=Pool.SYNCED, pool_root=pool_root, ops=ops
        )
    _git(repo, ["add", "-A", "--", V3_DIRNAME], env)
    _git(repo, ["merge", "--ff-only", target_sha], env)
    if ff_path is not None:
        _clear_pending_ff(ff_path)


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
        _git(repo, ["fetch", "--quiet"], env)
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
            resumed_ff = _finish_pending_ff(
                pool_root, repo, state_dir=real_state, env=env
            )
            _commit_local_changes(pool_root, repo, env)
            local_sha = _git(repo, ["rev-parse", "HEAD"], env).strip()
            remote_sha = _git(repo, ["rev-parse", upstream], env).strip()
            if local_sha == remote_sha:
                return SyncMergeResult(
                    status="fast_forwarded" if resumed_ff else "up_to_date"
                )
            base_sha = _git(repo, ["merge-base", local_sha, remote_sha], env).strip()
            if base_sha == local_sha:
                local_files = read_git_v3_snapshot(repo, local_sha, env)
                remote_files = read_git_v3_snapshot(repo, remote_sha, env)
                _check_files(remote_files)
                _fast_forward_to_commit(
                    pool_root,
                    repo,
                    state_dir=real_state,
                    local_sha=local_sha,
                    local_files=local_files,
                    target_files=remote_files,
                    target_sha=remote_sha,
                    env=env,
                    record_ff=True,
                )
                return SyncMergeResult(status="fast_forwarded")
            if base_sha != remote_sha:
                local_files = read_git_v3_snapshot(repo, local_sha, env)
                merged = merge_v3_snapshots(
                    read_git_v3_snapshot(repo, base_sha, env),
                    local_files,
                    read_git_v3_snapshot(repo, remote_sha, env),
                    mint_id=_mint_for_sync,
                )
                _check_files(merged.merged_files)
                merge_sha = _merge_commit(
                    repo,
                    merged_files=merged.merged_files,
                    remote_sha=remote_sha,
                    env=env,
                )
                _fast_forward_to_commit(
                    pool_root,
                    repo,
                    state_dir=real_state,
                    local_sha=local_sha,
                    local_files=local_files,
                    target_files=merged.merged_files,
                    target_sha=merge_sha,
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
