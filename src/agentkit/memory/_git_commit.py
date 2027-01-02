"""Full-snapshot v3 git commit and fail-loud push."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory._journal import (
    check_pool_owned,
    is_pool_copy,
    read_locked_pools,
)
from agentkit.memory._locks import (
    ensure_safe_dir,
    file_lock,
    git_lock_path,
)
from agentkit.memory._store import verify_v3_store
from agentkit.memory._types import (
    V3_DIRNAME,
    AgentKitMemoryError,
    Pool,
    StoreLayout,
    ValidationError,
)

_GIT_ENV_STRIP = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_GLOB_PATHSPECS",
    "GIT_NOGLOB_PATHSPECS",
    "GIT_LITERAL_PATHSPECS",
    "GIT_ICASE_PATHSPECS",
)
_GIT_TIMEOUT_SECONDS = 30.0
GIT_ERRORS = (OSError, AgentKitMemoryError, subprocess.TimeoutExpired)


@dataclass(frozen=True, slots=True)
class GitCommitResult:
    """Outcome of a full-snapshot v3 git commit and optional push."""

    committed: bool = False
    pushed: bool = False
    warnings: tuple[str, ...] = ()


def _resolve_pool_repo(pool_root: Path) -> str | None:
    if pool_root.is_symlink():
        return None
    marker = pool_root / ".git"
    if marker.is_symlink() or not (marker.is_dir() or marker.is_file()):
        return None
    return os.path.realpath(pool_root)


def _sanitized_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(
    repo: str, args: Sequence[str], env: Mapping[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--literal-pathspecs", "-C", repo, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_SECONDS,
        env=dict(env),
        check=False,
    )


def _git_detail(proc: subprocess.CompletedProcess[str]) -> str:
    return (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()


def _git(
    repo: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    config: Sequence[str] = (),
) -> str:
    """Run git and return its output, or raise with what git said."""
    proc = _run_git(repo, [*config, *args], env)
    if proc.returncode != 0:
        raise AgentKitMemoryError(
            f"git {args[0]} failed for {repo}: {_git_detail(proc)}"
        )
    return proc.stdout


def _git_lookup(repo: str, args: Sequence[str], env: Mapping[str, str]) -> str:
    """Return what git found, or "" when it found nothing."""
    proc = _run_git(repo, args, env)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _rev(repo: str, ref: str, env: Mapping[str, str]) -> str:
    return _git_lookup(repo, ["rev-parse", "--verify", "--quiet", ref], env)


def _identity_args(repo: str, env: Mapping[str, str]) -> list[str]:
    args: list[str] = []
    for key, fallback in (
        ("user.name", "agentkit-memory"),
        ("user.email", "agentkit-memory@localhost"),
    ):
        if not _git_lookup(repo, ["config", "--get", key], env):
            args.extend(["-c", f"{key}={fallback}"])
    return args


def _push_args(repo: str, env: Mapping[str, str]) -> list[str]:
    """Push the checked-out branch, by commit id, to the upstream configured for it."""
    branch = _git_lookup(repo, ["symbolic-ref", "-q", "--short", "HEAD"], env)
    if not branch:
        raise AgentKitMemoryError("HEAD is detached; cannot auto-push")
    commit_sha = _rev(repo, f"refs/heads/{branch}^{{commit}}", env)
    if not commit_sha:
        raise AgentKitMemoryError(f"cannot resolve commit for branch {branch!r}")
    remote = _git_lookup(repo, ["config", "--get", f"branch.{branch}.remote"], env)
    if not remote:
        raise AgentKitMemoryError(f"no configured push remote for branch {branch!r}")
    merge = _git_lookup(repo, ["config", "--get", f"branch.{branch}.merge"], env)
    if merge not in {f"refs/heads/{branch}", branch}:
        raise AgentKitMemoryError(
            f"branch {branch!r} tracks {merge or '(none)'}; "
            "push manually to avoid mismatched upstream push"
        )
    return ["push", remote, f"{commit_sha}:refs/heads/{branch}"]


def _auto_push(repo: str, pool: Pool, env: Mapping[str, str]) -> str:
    """Push to the configured upstream; return why it did not happen, or ""."""
    try:
        _git(repo, _push_args(repo, env), env)
    except GIT_ERRORS as exc:
        return f"auto-push failed for {pool.value}; local commit preserved: {exc}"
    return ""


def _commit_v3_locked(
    pool_root: Path, pool: Pool, *, message: str, env: Mapping[str, str]
) -> bool:
    """Commit `v3/` as it is on disk, under the caller's locks; False when unchanged."""
    for path in (pool_root, pool_root / ".git", pool_root / V3_DIRNAME):
        if path.is_symlink():
            raise ValidationError(f"{pool.value} pool {path} cannot be a symlink")
    repo = os.path.realpath(pool_root)
    top = _git(repo, ["rev-parse", "--show-toplevel"], env).strip()
    if os.path.realpath(top) != repo:
        raise AgentKitMemoryError(f"{repo} is inside another git repository: {top}")
    _git(repo, ["add", "-A", "--", V3_DIRNAME], env)
    staged = ["diff", "--cached", "--no-renames", "--name-only", "--", V3_DIRNAME]
    if not _git(repo, staged, env):
        return False
    _git(
        repo,
        ["commit", "--only", "-m", message, "--", V3_DIRNAME],
        env,
        config=_identity_args(repo, env),
    )
    return True


def has_v3_git_changes(pool_root: Path) -> bool:
    """Return whether `pool_root` has a `.git` entry and uncommitted `v3/` state.

    Returns False when `pool_root` has no `.git` or `v3/` is clean in git.
    Returns True when `v3/` has pending changes or git state cannot be confirmed
    (such as a symlinked `.git` or a git error), so callers run the full path.
    """
    try:
        if not os.path.lexists(pool_root / ".git"):
            return False
        repo = _resolve_pool_repo(pool_root)
        if repo is None or (pool_root / V3_DIRNAME).is_symlink():
            return True
        env = _sanitized_git_env()
        env["GIT_CEILING_DIRECTORIES"] = os.path.dirname(repo)
        proc = _run_git(
            repo,
            [
                "--no-optional-locks",
                "status",
                "--porcelain",
                "--untracked-files=normal",
                "--ignored=matching",
                "--",
                V3_DIRNAME,
            ],
            env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True
    if proc.returncode != 0:
        return True
    ignored_v3 = (f"!! {V3_DIRNAME}/", f"!! {V3_DIRNAME}")
    return any(
        not line.startswith("!! ") or line in ignored_v3
        for line in proc.stdout.splitlines()
    )


def ensure_local_pool_git_repo(pool_root: Path) -> bool:
    """Initialize a local-only `.git` repository in `pool_root` if none exists."""
    if pool_root.is_symlink():
        raise ValidationError(f"local pool directory cannot be a symlink: {pool_root}")
    ensure_safe_dir(pool_root)
    marker = pool_root / ".git"
    if marker.is_symlink():
        raise ValidationError(f"local pool .git cannot be a symlink: {marker}")
    if marker.is_dir() or marker.is_file():
        return False
    try:
        _git(os.path.realpath(pool_root), ["init", "-q"], _sanitized_git_env())
    except GIT_ERRORS as exc:
        raise AgentKitMemoryError(
            f"failed to initialize local pool git repo at {pool_root}: {exc}"
        ) from exc
    return True


def commit_v3_snapshot(
    pool_root: Path,
    pool: Pool,
    *,
    state_dir: Path,
    message: str = "",
    auto_push: bool = False,
) -> GitCommitResult:
    """Stage complete `v3/` snapshot under `LOCK_SH(apply)` + `LOCK_EX(.git.lock)`."""
    check_pool_owned(pool_root)
    if not os.path.lexists(pool_root / ".git"):
        return GitCommitResult()
    repo = os.path.realpath(pool_root)
    env = _sanitized_git_env()
    committed = False
    try:
        with (
            read_locked_pools(
                state_dir,
                synced=(pool is Pool.SYNCED),
                local=(pool is Pool.LOCAL),
            ),
            file_lock(git_lock_path(state_dir, repo)),
        ):
            committed = _commit_v3_locked(
                pool_root,
                pool,
                message=message.strip()
                or f"agentkit-memory: update {pool.value} v3 snapshot",
                env=env,
            )
            if not (auto_push and pool is Pool.SYNCED and _rev(repo, "HEAD", env)):
                return GitCommitResult(committed=committed)
            push_error = _auto_push(repo, pool, env)
    except GIT_ERRORS as exc:
        return GitCommitResult(
            committed=committed, warnings=(f"git commit failed: {exc}",)
        )
    return GitCommitResult(
        committed=committed,
        pushed=not push_error,
        warnings=(push_error,) if push_error else (),
    )


def commit_pool_if_dirty(
    layout: StoreLayout,
    pool: Pool,
    *,
    state_dir: Path,
    warnings: list[str],
) -> None:
    """Verify a pool and replay its WAL, committing via `_extract_io` only if git has changes."""
    root = layout.pool_root(pool)
    if root is None or is_pool_copy(root):
        return
    try:
        with read_locked_pools(
            state_dir,
            synced=(pool is Pool.SYNCED),
            local=(pool is Pool.LOCAL),
        ):
            verify_v3_store(root, pool)
            if not has_v3_git_changes(root):
                return
    except (AgentKitMemoryError, OSError) as exc:
        warnings.append(
            f"skipped git snapshot commit for {pool.value}: store validation failed ({exc})"
        )
        return
    from agentkit.memory._extract_io import commit_validated_pool_snapshot

    commit_validated_pool_snapshot(layout, pool, state_dir=state_dir, warnings=warnings)
