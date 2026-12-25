"""Git inspection, unconfirmed change detection, and folder selection."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from agentkit.doc._state import normalize_folder, parse_iso_epoch
from agentkit.doc._types import (
    DEFAULT_MAX_CONTEXT_CHARS,
    CommitSummary,
    DocState,
    GitError,
    RepoConfig,
    RepoState,
    RepoStatus,
    ValidationError,
)

_MAX_COMMIT_LIST = 50
_MAX_UNTRACKED_FILE_BYTES = 16_384


def _run_git(
    repo_path: Path, args: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise GitError(f"git {' '.join(args)} failed in {repo_path}: {detail}")
    return proc


def ensure_git_repo(repo_path: Path) -> Path:
    """Verify repo_path exists and is the root of a standalone git repository."""
    if not repo_path.is_dir():
        raise GitError(f"repository directory does not exist: {repo_path}")
    resolved = repo_path.resolve()
    proc = _run_git(resolved, ["rev-parse", "--show-toplevel"], check=False)
    if proc.returncode != 0:
        raise GitError(f"not a git repository: {resolved}")
    toplevel = Path(proc.stdout.strip()).resolve()
    if toplevel != resolved:
        raise GitError(
            f"documentation repository must be a standalone git repository root, not a subdirectory of {toplevel}: {resolved}"
        )
    return resolved


def head_sha(repo_path: Path) -> str | None:
    """Return the 40-char HEAD commit SHA, or None for an unborn repository."""
    proc = _run_git(repo_path, ["rev-parse", "--verify", "HEAD"], check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def resolve_commit(repo_path: Path, ref: str) -> str:
    """Resolve a git commit reference to its full commit SHA."""
    ensure_git_repo(repo_path)
    proc = _run_git(
        repo_path, ["rev-parse", "--verify", f"{ref}^{{commit}}"], check=False
    )
    if proc.returncode != 0:
        raise GitError(f"unknown commit {ref!r} in {repo_path}")
    return proc.stdout.strip()


def commit_exists(repo_path: Path, sha: str) -> bool:
    """Return True when sha resolves to a commit object in repo_path."""
    proc = _run_git(repo_path, ["cat-file", "-e", f"{sha}^{{commit}}"], check=False)
    return proc.returncode == 0


def is_ancestor(repo_path: Path, ancestor: str, descendant: str) -> bool:
    """Return True when ancestor is an ancestor of descendant."""
    proc = _run_git(
        repo_path, ["merge-base", "--is-ancestor", ancestor, descendant], check=False
    )
    return proc.returncode == 0


def empty_tree_sha(repo_path: Path) -> str:
    """Return the empty tree object hash for repo_path's hash algorithm."""
    proc = _run_git(repo_path, ["hash-object", "-t", "tree", os.devnull])
    return proc.stdout.strip()


def discover_folders(repo_path: Path) -> tuple[str, ...]:
    """Return sorted relative folder names containing at least one Markdown file."""
    root = repo_path.resolve()
    folders: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if any(not name.startswith(".") and name.endswith(".md") for name in filenames):
            rel = Path(dirpath).relative_to(root).as_posix()
            folders.add("." if rel in ("", ".") else rel)
    return tuple(sorted(folders))


def resolve_repo_folder(repo_path: Path, folder: str) -> str:
    """Normalize folder and verify it exists as a directory inside repo_path."""
    normalized = normalize_folder(folder)
    root = repo_path.resolve()
    target = root if normalized == "." else (root / normalized).resolve(strict=False)
    if not target.is_relative_to(root) or not target.is_dir():
        raise ValidationError(f"folder {normalized!r} does not exist in {root}")
    return normalized


def list_folder_markdown_files(repo_path: Path, folder: str) -> tuple[str, ...]:
    """Return sorted relative paths of Markdown files directly inside folder."""
    normalized = resolve_repo_folder(repo_path, folder)
    root = repo_path.resolve()
    target = root if normalized == "." else root / normalized
    files: list[str] = []
    for entry in sorted(target.iterdir(), key=lambda p: p.name):
        if (
            entry.is_file()
            and not entry.name.startswith(".")
            and entry.name.endswith(".md")
        ):
            files.append(entry.relative_to(root).as_posix())
    return tuple(files)


def select_oldest_unvisited(
    folders: Sequence[str], folder_visits: Mapping[str, str]
) -> tuple[str | None, str | None]:
    """Pick the single oldest-unvisited folder (never visited first, then oldest UTC)."""
    if not folders:
        return None, None
    best_folder: str | None = None
    best_stamp: str | None = None
    best_key: tuple[int, float, str] | None = None
    for folder in sorted(folders):
        stamp = folder_visits.get(folder)
        epoch = parse_iso_epoch(stamp) if stamp is not None else None
        key = (0, 0.0, folder) if epoch is None else (1, epoch, folder)
        if best_key is None or key < best_key:
            best_key = key
            best_folder = folder
            best_stamp = stamp if epoch is not None else None
    return best_folder, best_stamp


def select_global_oldest_unvisited(
    repos: Sequence[RepoConfig], state: DocState
) -> tuple[RepoConfig, str, str | None] | None:
    """Pick the single globally oldest-unvisited (repo, folder, last_visited) across repos."""
    best: tuple[RepoConfig, str, str | None] | None = None
    best_key: tuple[int, float, str, str] | None = None
    for repo in sorted(repos, key=lambda r: r.name):
        ensure_git_repo(repo.path)
        folders = discover_folders(repo.path)
        if not folders:
            continue
        visits = (
            state.repos[repo.name].folder_visits if repo.name in state.repos else {}
        )
        folder, stamp = select_oldest_unvisited(folders, visits)
        if folder is None:
            continue
        epoch = parse_iso_epoch(stamp) if stamp is not None else None
        key = (
            (0, 0.0, repo.name, folder)
            if epoch is None
            else (1, epoch, repo.name, folder)
        )
        if best_key is None or key < best_key:
            best_key = key
            best = (repo, folder, stamp)
    return best


def _git_status_entries(repo_path: Path) -> tuple[list[str], list[str]]:
    proc = _run_git(
        repo_path, ["status", "--porcelain=v1", "-z", "--untracked-files=all"]
    )
    tokens = proc.stdout.split("\0")
    dirty: list[str] = []
    untracked: list[str] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry:
            continue
        code = entry[:2]
        path = entry[3:]
        if code[0] in ("R", "C") or code[1] in ("R", "C"):
            if idx < len(tokens):
                orig = tokens[idx]
                idx += 1
                dirty.append(f"{code} {orig} -> {path}")
            else:
                dirty.append(f"{code} {path}")
        else:
            dirty.append(f"{code} {path}")
            if code == "??":
                untracked.append(path)
    return dirty, untracked


def _read_commits(repo_path: Path, rev_range: str) -> tuple[CommitSummary, ...]:
    proc = _run_git(
        repo_path,
        [
            "log",
            f"-n{_MAX_COMMIT_LIST}",
            "--format=%H%x00%s",
            rev_range,
        ],
    )
    commits: list[CommitSummary] = []
    for line in proc.stdout.splitlines():
        if not line:
            continue
        sha, _, subject = line.partition("\0")
        commits.append(CommitSummary(sha=sha, subject=subject))
    return tuple(commits)


def inspect_repo_status(repo: RepoConfig, repo_state: RepoState | None) -> RepoStatus:
    """Inspect git checkpoint, unconfirmed commits, dirty state, and folder visit status."""
    resolved = ensure_git_repo(repo.path)
    head = head_sha(resolved)
    checkpoint = repo_state.checkpoint if repo_state is not None else None
    visits = repo_state.folder_visits if repo_state is not None else {}

    dirty_files, _ = _git_status_entries(resolved)
    unconfirmed_commits: tuple[CommitSummary, ...] = ()
    checkpoint_missing = False
    checkpoint_diverged = False

    if head is not None:
        if checkpoint is None:
            unconfirmed_commits = _read_commits(resolved, head)
        elif head != checkpoint:
            if not commit_exists(resolved, checkpoint):
                checkpoint_missing = True
                unconfirmed_commits = _read_commits(resolved, head)
            else:
                if not is_ancestor(resolved, checkpoint, head):
                    checkpoint_diverged = True
                unconfirmed_commits = _read_commits(resolved, f"{checkpoint}..{head}")

    has_unconfirmed = bool(
        dirty_files
        or unconfirmed_commits
        or checkpoint_missing
        or checkpoint_diverged
        or (checkpoint is not None and head != checkpoint)
    )

    folders = discover_folders(resolved)
    oldest_folder, oldest_at = select_oldest_unvisited(folders, visits)
    return RepoStatus(
        repo=repo.name,
        path=resolved,
        head=head,
        checkpoint=checkpoint,
        unconfirmed_commits=unconfirmed_commits,
        dirty_files=tuple(dirty_files),
        has_unconfirmed=has_unconfirmed,
        checkpoint_missing=checkpoint_missing,
        checkpoint_diverged=checkpoint_diverged,
        folders=folders,
        oldest_unvisited_folder=oldest_folder,
        oldest_unvisited_at=oldest_at,
    )


def collect_unconfirmed_diff(
    repo: RepoConfig,
    status: RepoStatus,
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, list[tuple[str, str]], bool, int]:
    """Collect the combined diff since checkpoint plus untracked file contents."""
    resolved = ensure_git_repo(repo.path)
    if status.checkpoint is not None and not status.checkpoint_missing:
        diff_text = _run_git(resolved, ["diff", status.checkpoint]).stdout
    elif status.head is not None:
        diff_text = _run_git(resolved, ["diff", empty_tree_sha(resolved)]).stdout
    else:
        diff_text = _run_git(resolved, ["diff", "--cached"]).stdout

    _, untracked_paths = _git_status_entries(resolved)
    untracked_contents: list[tuple[str, str]] = []
    for rel in sorted(untracked_paths):
        full = (resolved / rel).resolve(strict=False)
        if not full.is_relative_to(resolved) or not full.is_file():
            continue
        try:
            raw = full.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            untracked_contents.append((rel, "<binary file>"))
            continue
        text = raw[:_MAX_UNTRACKED_FILE_BYTES].decode("utf-8", errors="replace")
        if len(raw) > _MAX_UNTRACKED_FILE_BYTES:
            text += "\n... (file truncated)"
        untracked_contents.append((rel, text))

    total_chars = len(diff_text) + sum(len(body) for _, body in untracked_contents)
    truncated = False
    remaining = max_chars
    if len(diff_text) > remaining:
        diff_text = diff_text[:remaining]
        truncated = True
        remaining = 0
    else:
        remaining -= len(diff_text)

    capped_untracked: list[tuple[str, str]] = []
    for rel, body in untracked_contents:
        if remaining <= 0:
            truncated = True
            break
        if len(body) > remaining:
            capped_untracked.append((rel, body[:remaining]))
            truncated = True
            remaining = 0
            break
        capped_untracked.append((rel, body))
        remaining -= len(body)

    return diff_text.rstrip("\n"), capped_untracked, truncated, total_chars
