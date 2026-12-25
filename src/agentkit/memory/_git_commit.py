"""Full-snapshot v3 git commit and fail-loud push."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory import V3_DIRNAME, AgentKitMemoryError, Pool, ValidationError
from agentkit.memory._journal import check_pool_owned, read_locked_pools
from agentkit.memory._locks import (
    ensure_safe_dir,
    file_lock,
    git_lock_path,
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


def _resolve_rel_v3(pool_root: Path, real_repo: str) -> str | None:
    real_v3 = Path(os.path.realpath(pool_root / V3_DIRNAME))
    try:
        return real_v3.relative_to(Path(real_repo)).as_posix()
    except ValueError:
        return None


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


def _identity_args(repo: str, env: Mapping[str, str]) -> list[str]:
    args: list[str] = []
    for key, fallback in (
        ("user.name", "agentkit-memory"),
        ("user.email", "agentkit-memory@localhost"),
    ):
        if not _git_config_get(repo, key, env):
            args.extend(["-c", f"{key}={fallback}"])
    return args


def _has_head(repo: str, env: Mapping[str, str]) -> bool:
    return _run_git(repo, ["rev-parse", "--verify", "HEAD"], env).returncode == 0


def _head_sha(repo: str, env: Mapping[str, str]) -> str:
    proc = _run_git(repo, ["rev-parse", "HEAD"], env)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _v3_tree_matches_head(repo: str, rel_v3: str, env: Mapping[str, str]) -> bool:
    diff = _run_git(repo, ["diff", "--quiet", "HEAD", "--", rel_v3], env)
    if diff.returncode != 0:
        return False
    status = _run_git(
        repo,
        ["status", "--porcelain", "--untracked-files=all", "--", rel_v3],
        env,
    )
    return status.returncode == 0 and not status.stdout.strip()


def _git_config_get(repo: str, key: str, env: Mapping[str, str]) -> str:
    proc = _run_git(repo, ["config", "--get", key], env)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _resolve_push_target(
    repo: str, env: Mapping[str, str]
) -> tuple[list[str] | None, str | None]:
    """Return `(push_args, error_reason)` for the checked-out branch's configured upstream."""
    branch_proc = _run_git(repo, ["symbolic-ref", "-q", "--short", "HEAD"], env)
    if branch_proc.returncode != 0 or not branch_proc.stdout.strip():
        return None, "HEAD is detached; cannot auto-push"
    branch = branch_proc.stdout.strip()
    sha_proc = _run_git(
        repo,
        ["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}^{{commit}}"],
        env,
    )
    if sha_proc.returncode != 0 or not sha_proc.stdout.strip():
        return None, f"cannot resolve commit for branch {branch!r}"
    commit_sha = sha_proc.stdout.strip()
    branch_remote = _git_config_get(repo, f"branch.{branch}.remote", env)
    if not branch_remote:
        return None, f"no configured push remote for branch {branch!r}"
    branch_merge = _git_config_get(repo, f"branch.{branch}.merge", env)
    if branch_merge not in {f"refs/heads/{branch}", branch}:
        return (
            None,
            (
                f"branch {branch!r} tracks {branch_merge or '(none)'}; "
                "push manually to avoid mismatched upstream push"
            ),
        )
    return ["push", branch_remote, f"{commit_sha}:refs/heads/{branch}"], None


def _attempt_auto_push(
    repo: str,
    pool: Pool,
    env: Mapping[str, str],
    warnings: list[str],
) -> tuple[bool, str]:
    try:
        push_args, reason = _resolve_push_target(repo, env)
        if push_args is None:
            msg = f"auto-push skipped for {pool.value}: {reason}"
            warnings.append(msg)
            return False, msg
        proc = _run_git(repo, push_args, env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        msg = f"git push failed for {pool.value}; local commit preserved: {exc}"
        warnings.append(msg)
        return False, msg
    if proc.returncode == 0:
        return True, ""
    detail = _git_detail(proc)
    msg = f"git push rejected for {pool.value}; local commit preserved: {detail}"
    warnings.append(msg)
    return False, msg


def _commit_v3_snapshot_locked(
    real_repo: str,
    rel_v3: str,
    pool_root: Path,
    pool: Pool,
    *,
    message: str,
    env: Mapping[str, str],
    warnings: list[str],
) -> tuple[bool, bool]:
    """Commit staged `rel_v3` snapshot while locks are already held."""
    git_marker = Path(real_repo) / ".git"
    if git_marker.is_symlink():
        warnings.append(
            f"git commit skipped: {pool.value} pool .git cannot be a symlink: {git_marker}"
        )
        return False, False
    top = _run_git(real_repo, ["rev-parse", "--show-toplevel"], env)
    if top.returncode != 0 or os.path.realpath(top.stdout.strip()) != real_repo:
        warnings.append(f"git commit skipped for {real_repo}: {_git_detail(top)}")
        return False, False

    add_proc = _run_git(real_repo, ["add", "-A", "--", rel_v3], env)
    if add_proc.returncode != 0:
        warnings.append(f"git add failed for {real_repo}: {_git_detail(add_proc)}")
        return False, False

    has_head = _has_head(real_repo, env)
    diff_args = (
        ["diff", "--cached", "--no-renames", "--name-only", "-z", "--", rel_v3]
        if has_head
        else ["ls-files", "--cached", "-z", "--", rel_v3]
    )
    diff_proc = _run_git(real_repo, diff_args, env)
    if diff_proc.returncode != 0:
        warnings.append(f"git diff failed for {real_repo}: {_git_detail(diff_proc)}")
        return False, False
    staged_files = [p for p in diff_proc.stdout.split("\0") if p]

    if staged_files:
        subject = message.strip() or f"agentkit-memory: update {pool.value} v3 snapshot"
        commit_proc = _run_git(
            real_repo,
            [
                *_identity_args(real_repo, env),
                "commit",
                "--only",
                "-m",
                subject,
                "--",
                rel_v3,
            ],
            env,
        )
        if commit_proc.returncode != 0:
            warnings.append(
                f"git commit failed for {real_repo}: {_git_detail(commit_proc)}"
            )
            return False, False
        return True, True
    return False, has_head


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
    env = _sanitized_git_env()
    try:
        proc = _run_git(os.path.realpath(pool_root), ["init", "-q"], env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AgentKitMemoryError(
            f"failed to initialize local pool git repo at {pool_root}: {exc}"
        ) from exc
    if proc.returncode != 0:
        raise AgentKitMemoryError(
            f"failed to initialize local pool git repo at {pool_root}: {_git_detail(proc)}"
        )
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
    real_repo = _resolve_pool_repo(pool_root)
    if real_repo is None:
        if pool_root.is_symlink():
            return GitCommitResult(
                warnings=(
                    f"git commit skipped: {pool.value} pool directory cannot be a symlink: {pool_root}",
                )
            )
        marker = pool_root / ".git"
        if marker.is_symlink():
            return GitCommitResult(
                warnings=(
                    f"git commit skipped: {pool.value} pool .git cannot be a symlink: {marker}",
                )
            )
        return GitCommitResult()

    rel_v3 = _resolve_rel_v3(pool_root, real_repo)
    if rel_v3 is None:
        return GitCommitResult(
            warnings=(
                f"v3 directory {os.path.realpath(pool_root / V3_DIRNAME)} is outside git repo {real_repo}",
            )
        )

    env = _sanitized_git_env()
    warnings: list[str] = []
    committed = False
    pushed = False

    try:
        with (
            read_locked_pools(
                state_dir,
                synced=(pool is Pool.SYNCED),
                local=(pool is Pool.LOCAL),
            ),
            file_lock(git_lock_path(state_dir, real_repo)),
        ):
            committed, has_head = _commit_v3_snapshot_locked(
                real_repo,
                rel_v3,
                pool_root,
                pool,
                message=message,
                env=env,
                warnings=warnings,
            )
            if auto_push and pool is Pool.SYNCED and has_head:
                pushed, _ = _attempt_auto_push(real_repo, pool, env, warnings)
    except (OSError, AgentKitMemoryError, subprocess.TimeoutExpired) as exc:
        warnings.append(f"git commit failed for {real_repo}: {exc}")

    return GitCommitResult(
        committed=committed,
        pushed=pushed,
        warnings=tuple(warnings),
    )


__all__ = [
    "GitCommitResult",
    "commit_v3_snapshot",
    "ensure_local_pool_git_repo",
]
