"""Git inspection, unconfirmed change detection, and folder selection."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from agentkit.doc._config import DocError, RepoConfig
from agentkit.doc._state import RepoState, normalize_folder, parse_iso_epoch

_MAX_COMMIT_LIST = 50
_GIT_ENV_STRIP = frozenset(
    {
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
    }
)


@dataclass(frozen=True, slots=True)
class CommitSummary:
    """One unconfirmed git commit above the recorded checkpoint."""

    sha: str
    subject: str


@dataclass(frozen=True, slots=True)
class RepoStatus:
    """Live git checkpoint, unconfirmed change, and folder-visit status."""

    repo: str
    path: Path
    head: str | None
    checkpoint: str | None
    unconfirmed_commits: tuple[CommitSummary, ...]
    unconfirmed_commit_count: int
    dirty_files: tuple[str, ...]
    has_unconfirmed: bool
    checkpoint_missing: bool
    checkpoint_diverged: bool
    folders: tuple[str, ...]
    oldest_unvisited_folder: str | None
    oldest_unvisited_at: str | None


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(
    repo_path: Path, args: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        stdin=subprocess.DEVNULL,
        env=_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise DocError(f"git {' '.join(args)} failed in {repo_path}: {detail}")
    return proc


def ensure_git_repo(repo_path: Path) -> Path:
    """Verify repo_path exists and is the root of a standalone git repository."""
    if not repo_path.is_dir():
        raise DocError(f"repository directory does not exist: {repo_path}")
    resolved = repo_path.resolve()
    proc = _run_git(resolved, ["rev-parse", "--show-toplevel"], check=False)
    if proc.returncode != 0:
        raise DocError(f"not a git repository: {resolved}")
    if Path(proc.stdout.strip()).resolve() != resolved:
        raise DocError(f"must be a standalone git repository root: {resolved}")
    return resolved


def head_sha(repo_path: Path) -> str | None:
    """Return the HEAD commit SHA, or None for an unborn repository."""
    proc = _run_git(repo_path, ["rev-parse", "--verify", "HEAD"], check=False)
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def resolve_commit(repo_path: Path, ref: str) -> str:
    """Resolve a git commit reference to its full commit SHA."""
    resolved = ensure_git_repo(repo_path)
    proc = _run_git(
        resolved, ["rev-parse", "--verify", f"{ref}^{{commit}}"], check=False
    )
    if proc.returncode != 0:
        raise DocError(f"unknown commit {ref!r} in {resolved}")
    return proc.stdout.strip()


def list_markdown_files(repo_path: Path) -> tuple[str, ...]:
    """Return sorted relative paths of existing, non-ignored, non-hidden Markdown files."""
    root = repo_path.resolve()
    proc = _run_git(
        root,
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md"],
    )
    paths: list[str] = []
    for rel in proc.stdout.split("\0"):
        if not rel:
            continue
        parts = PurePosixPath(rel).parts
        if any(part.startswith(".") for part in parts):
            continue
        if (root / rel).is_file():
            paths.append(rel)
    return tuple(sorted(paths))


def discover_folders(repo_path: Path) -> tuple[str, ...]:
    """Return sorted relative folder names containing non-ignored Markdown files."""
    folders: set[str] = set()
    for rel in list_markdown_files(repo_path):
        parent = PurePosixPath(rel).parent.as_posix()
        folders.add("." if parent in ("", ".") else parent)
    return tuple(sorted(folders))


def resolve_repo_folder(repo_path: Path, folder: str) -> str:
    """Normalize folder and verify it exists inside repo_path."""
    normalized = normalize_folder(folder)
    root = repo_path.resolve()
    target = root if normalized == "." else (root / normalized).resolve(strict=False)
    if not target.is_relative_to(root) or not target.is_dir():
        raise DocError(f"folder {normalized!r} does not exist in {root}")
    return normalized


def select_oldest_unvisited(
    folders: Sequence[str], folder_visits: Mapping[str, str]
) -> tuple[str | None, str | None]:
    """Pick the single oldest-unvisited folder (never visited first, then oldest UTC)."""
    if not folders:
        return None, None
    best = min(
        sorted(folders),
        key=lambda f: (
            (0, 0.0, f)
            if (ep := parse_iso_epoch(folder_visits.get(f))) is None
            else (1, ep, f)
        ),
    )
    stamp = folder_visits.get(best)
    return best, stamp if parse_iso_epoch(stamp) is not None else None


def _status_entries(repo_path: Path) -> list[str]:
    proc = _run_git(
        repo_path, ["status", "--porcelain=v1", "-z", "--untracked-files=all"]
    )
    tokens = proc.stdout.split("\0")
    dirty: list[str] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry:
            continue
        code, path = entry[:2], entry[3:]
        if ("R" in code or "C" in code) and idx < len(tokens):
            dirty.append(f"{code} {tokens[idx]} -> {path}")
            idx += 1
        else:
            dirty.append(f"{code} {path}")
    return dirty


def _read_commits(
    repo_path: Path, rev_range: str
) -> tuple[tuple[CommitSummary, ...], int]:
    total = int(_run_git(repo_path, ["rev-list", "--count", rev_range]).stdout.strip())
    proc = _run_git(
        repo_path,
        ["log", f"-n{_MAX_COMMIT_LIST}", "-z", "--format=%H%x1f%s", rev_range],
    )
    commits = tuple(
        CommitSummary(sha=item.partition("\x1f")[0], subject=item.partition("\x1f")[2])
        for item in proc.stdout.split("\0")
        if item
    )
    return commits, total


def inspect_repo_status(repo: RepoConfig, repo_state: RepoState | None) -> RepoStatus:
    """Inspect git checkpoint, unconfirmed commits, dirty state, and oldest folder."""
    resolved = ensure_git_repo(repo.path)
    head = head_sha(resolved)
    checkpoint = repo_state.checkpoint if repo_state is not None else None
    visits = repo_state.folder_visits if repo_state is not None else {}
    dirty_files = _status_entries(resolved)
    commits: tuple[CommitSummary, ...] = ()
    commit_count = 0
    missing = False
    diverged = False

    if head is not None:
        if checkpoint is None:
            commits, commit_count = _read_commits(resolved, head)
        elif head != checkpoint:
            exists = (
                _run_git(
                    resolved,
                    ["cat-file", "-e", f"{checkpoint}^{{commit}}"],
                    check=False,
                ).returncode
                == 0
            )
            if not exists:
                missing = True
                commits, commit_count = _read_commits(resolved, head)
            else:
                anc = (
                    _run_git(
                        resolved,
                        ["merge-base", "--is-ancestor", checkpoint, head],
                        check=False,
                    ).returncode
                    == 0
                )
                diverged = not anc
                commits, commit_count = _read_commits(resolved, f"{checkpoint}..{head}")

    has_unconfirmed = bool(
        dirty_files
        or commit_count
        or missing
        or diverged
        or (checkpoint is not None and head != checkpoint)
    )
    folders = discover_folders(resolved)
    oldest, oldest_at = select_oldest_unvisited(folders, visits)
    return RepoStatus(
        repo=repo.name,
        path=resolved,
        head=head,
        checkpoint=checkpoint,
        unconfirmed_commits=commits,
        unconfirmed_commit_count=commit_count,
        dirty_files=tuple(dirty_files),
        has_unconfirmed=has_unconfirmed,
        checkpoint_missing=missing,
        checkpoint_diverged=diverged,
        folders=folders,
        oldest_unvisited_folder=oldest,
        oldest_unvisited_at=oldest_at,
    )
