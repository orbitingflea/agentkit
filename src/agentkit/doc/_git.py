"""Git inspection, unconfirmed change detection, and folder selection."""

from __future__ import annotations

import fnmatch
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from agentkit.doc._config import DocError, RepoConfig
from agentkit.doc._state import DocState, RepoState, normalize_folder, parse_iso_epoch

_MAX_COMMIT_LIST = 50
_MAX_UNTRACKED_BYTES = 131_072
_PROBE_MARKDOWN_NAMES = ("agentkitprobe.md", "0.md", "README.md", "index.md")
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


class _DocTree(NamedTuple):
    root: Path
    subdir: str
    pathspec: tuple[str, ...]


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(
    repo_path: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        stdin=subprocess.DEVNULL if stdin is None else None,
        input=stdin,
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


def _doc_tree(repo: RepoConfig) -> _DocTree:
    root = ensure_git_repo(repo.path)
    subdir = _resolve_folder(root, repo.subdir)
    if subdir == "." and not repo.ignore:
        return _DocTree(root, subdir, ())
    excludes = (f":(exclude,glob){pattern}" for pattern in repo.ignore)
    return _DocTree(root, subdir, ("--", f":(literal){subdir}", *excludes))


def _is_hidden(rel: str, subdir: str) -> bool:
    parts = PurePosixPath(rel).relative_to(subdir).parts
    return any(part.startswith(".") for part in parts)


def _is_in_tree_markdown(root: Path, path: Path) -> bool:
    if not path.is_symlink():
        return path.is_file()
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return (
        resolved.is_relative_to(root)
        and resolved.name.endswith(".md")
        and resolved.is_file()
    )


def list_markdown_files(repo: RepoConfig) -> tuple[str, ...]:
    """Return sorted repository-relative paths of the documentation tree's pages."""
    root, subdir, pathspec = _doc_tree(repo)
    proc = _run_git(
        root,
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard", *pathspec],
    )
    paths: set[str] = set()
    for rel in proc.stdout.split("\0"):
        if not rel.endswith(".md") or _is_hidden(rel, subdir):
            continue
        if _is_in_tree_markdown(root, root / rel):
            paths.add(rel)
    return tuple(sorted(paths))


def discover_folders(repo: RepoConfig) -> tuple[str, ...]:
    """Return sorted relative folder names containing non-ignored Markdown files."""
    folders: set[str] = set()
    for rel in list_markdown_files(repo):
        parent = PurePosixPath(rel).parent.as_posix()
        folders.add("." if parent in ("", ".") else parent)
    return tuple(sorted(folders))


def list_folder_markdown_files(repo: RepoConfig, folder: str) -> tuple[str, ...]:
    """Return sorted Markdown paths directly inside one normalized folder."""
    normalized = normalize_folder(folder)
    return tuple(
        rel
        for rel in list_markdown_files(repo)
        if PurePosixPath(rel).parent.as_posix() == normalized
    )


def select_global_oldest_unvisited(
    repos: Sequence[RepoConfig], state: DocState
) -> tuple[RepoConfig, str, str | None] | None:
    """Select the single oldest-unvisited (repo, folder, visited_at) across repos."""
    candidates: list[
        tuple[tuple[int, float, str, str], RepoConfig, str, str | None]
    ] = []
    for repo in repos:
        repo_state = state.repos.get(repo.name)
        visits = repo_state.folder_visits if repo_state is not None else {}
        for folder in discover_folders(repo):
            stamp = visits.get(folder)
            epoch = parse_iso_epoch(stamp)
            key = (
                (0, 0.0, repo.name, folder)
                if epoch is None
                else (1, epoch, repo.name, folder)
            )
            candidates.append((key, repo, folder, stamp if epoch is not None else None))
    if not candidates:
        return None
    _, best_repo, best_folder, best_stamp = min(candidates, key=lambda item: item[0])
    return best_repo, best_folder, best_stamp


def collect_unconfirmed_diff(
    repo: RepoConfig, status: RepoStatus, *, max_chars: int = 60_000
) -> str:
    """Build a bounded unified diff covering commits above checkpoint and dirty files."""
    root, subdir, pathspec = _doc_tree(repo)
    diff_base = ("-c", "core.quotepath=false", "diff", "--no-color", "--no-ext-diff")
    parts: list[str] = []

    if status.head is not None:
        if status.checkpoint is not None and not status.checkpoint_missing:
            if status.head != status.checkpoint:
                diff_out = _run_git(
                    root, [*diff_base, status.checkpoint, status.head, *pathspec]
                ).stdout.strip()
                if diff_out:
                    parts.append(diff_out)
        else:
            empty_tree = _run_git(
                root, ["hash-object", "-t", "tree", "/dev/null"]
            ).stdout.strip()
            diff_out = _run_git(
                root, [*diff_base, empty_tree, status.head, *pathspec]
            ).stdout.strip()
            if diff_out:
                parts.append(diff_out)
        dirty_diff = _run_git(root, [*diff_base, status.head, *pathspec]).stdout.strip()
        if dirty_diff:
            parts.append(dirty_diff)
    else:
        for args in ([*diff_base, "--cached"], [*diff_base]):
            out = _run_git(root, [*args, *pathspec]).stdout.strip()
            if out:
                parts.append(out)

    untracked_proc = _run_git(
        root, ["ls-files", "-z", "--others", "--exclude-standard", *pathspec]
    )
    for rel in sorted(p for p in untracked_proc.stdout.split("\0") if p):
        if _is_hidden(rel, subdir):
            continue
        file_path = root / rel
        if file_path.is_symlink():
            try:
                target = os.readlink(file_path)
            except OSError:
                continue
            parts.append(f"--- /dev/null\n+++ b/{rel}\n+(symlink -> {target})")
            continue
        if not file_path.is_file():
            continue
        try:
            with file_path.open("rb") as fh:
                raw = fh.read(_MAX_UNTRACKED_BYTES + 1)
        except OSError:
            continue
        head_bytes = raw[:_MAX_UNTRACKED_BYTES]
        if b"\0" in head_bytes:
            parts.append(f"--- /dev/null\n+++ b/{rel}\n(binary file)")
            continue
        snippet = head_bytes.decode("utf-8", errors="replace")
        body = "\n".join(f"+{line}" for line in snippet.splitlines())
        suffix = "\n+... [file truncated]" if len(raw) > _MAX_UNTRACKED_BYTES else ""
        parts.append(f"--- /dev/null\n+++ b/{rel}\n{body}{suffix}")

    combined = "\n\n".join(parts)
    if not combined:
        return "(no diff)"
    if len(combined) > max_chars:
        return (
            combined[:max_chars]
            + f"\n... [truncated after {max_chars} chars of {len(combined)} total]"
        )
    return combined


def _resolve_folder(root: Path, folder: str) -> str:
    normalized = normalize_folder(folder)
    target = (root / normalized).resolve(strict=False)
    if not target.is_relative_to(root) or not target.is_dir():
        raise DocError(f"folder {normalized!r} does not exist in {root}")
    return target.relative_to(root).as_posix()


def _to_fnmatch(token: str) -> str | None:
    out: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            nxt = token[i + 1]
            out.append(f"[{nxt}]" if nxt in "*?[" else nxt)
            i += 2
        elif ch == "[":
            i += 1
            neg = i < n and token[i] in ("^", "!")
            if neg:
                i += 1
            body: list[str] = []
            trailing_dash = False
            while i < n and (not (body or trailing_dash) or token[i] != "]"):
                if token[i] == "\\" and i + 1 < n:
                    nxt = token[i + 1]
                    if nxt == "-":
                        trailing_dash = True
                    else:
                        body.append(nxt)
                    i += 2
                else:
                    body.append(token[i])
                    i += 1
            if i >= n:
                return None
            i += 1
            if "]" in body[1:]:
                body = ["]", *(c for c in body if c != "]")]
            if not neg and body and body[0] == "!":
                if len(body) >= 3 and body[1] == "-":
                    body = [body[2], *body]
                elif len(body) > 1:
                    body = [*body[1:], "!"]
                elif trailing_dash:
                    body = ["-", "!"]
                    trailing_dash = False
            if trailing_dash:
                body.append("-")
            if not neg and body == ["!"]:
                out.append("!")
            else:
                prefix = "!" if neg else ""
                out.append(f"[{prefix}{''.join(body)}]")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _glob_parts_match(path: tuple[str, ...], pat: tuple[str, ...]) -> bool:
    states = {0}
    for token in pat:
        if token == "**":
            states = set(range(min(states), len(path) + 1))
        else:
            translated = _to_fnmatch(token)
            if translated is None:
                return False
            states = {
                i + 1
                for i in states
                if i < len(path) and fnmatch.fnmatchcase(path[i], translated)
            }
        if not states:
            return False
    return len(path) in states


def _matches_ignore(
    resolved: str, patterns: tuple[str, ...], probes: Sequence[str]
) -> bool:
    if not probes:
        return True
    parts = () if resolved == "." else PurePosixPath(resolved).parts
    remaining = {(*parts, name) for name in probes}
    for raw in patterns:
        if not any(ch in raw for ch in "*?["):
            base = () if raw.rstrip("/") in ("", ".") else PurePosixPath(raw).parts
            if parts[: len(base)] == base:
                return True
            continue
        if raw.endswith("/"):
            continue
        pat_parts = tuple(p for p in raw.split("/") if p not in ("", "."))
        if pat_parts:
            remaining = {p for p in remaining if not _glob_parts_match(p, pat_parts)}
            if not remaining:
                return True
    return False


def _gitignored_probes(root: Path, resolved: str) -> set[str]:
    prefix = "" if resolved == "." else f"{resolved}/"
    probes = tuple(f"{prefix}{name}" for name in _PROBE_MARKDOWN_NAMES)
    proc = _run_git(
        root,
        ["check-ignore", "-z", "--stdin"],
        check=False,
        stdin="\0".join(probes) + "\0",
    )
    if proc.returncode not in (0, 1):
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise DocError(f"git check-ignore failed in {root}: {detail}")
    if proc.returncode == 1:
        return set()
    ignored = {item for item in proc.stdout.split("\0") if item}
    return {
        name
        for name, path in zip(_PROBE_MARKDOWN_NAMES, probes, strict=True)
        if path in ignored
    }


def _in_same_git_repo(root: Path, resolved: str) -> bool:
    if resolved == ".":
        return True
    proc = _run_git(root / resolved, ["rev-parse", "--show-toplevel"], check=False)
    return proc.returncode == 0 and Path(proc.stdout.strip()).resolve() == root


def _is_folder_ignored(root: Path, resolved: str, ignore: tuple[str, ...]) -> bool:
    gitignored = _gitignored_probes(root, resolved)
    remaining = tuple(name for name in _PROBE_MARKDOWN_NAMES if name not in gitignored)
    return _matches_ignore(resolved, ignore, remaining)


def resolve_repo_folder(repo: RepoConfig, folder: str) -> str:
    """Normalize a repository-relative folder and verify it is in the documentation tree."""
    root, subdir, _ = _doc_tree(repo)
    resolved = _resolve_folder(root, folder)
    if not PurePosixPath(resolved).is_relative_to(subdir):
        raise DocError(f"folder {resolved!r} is outside subdir {subdir!r}")
    if _is_hidden(resolved, subdir):
        raise DocError(f"folder {resolved!r} is hidden")
    if resolved not in discover_folders(repo):
        if _is_folder_ignored(root, resolved, repo.ignore):
            raise DocError(f"folder {resolved!r} is ignored")
        if not _in_same_git_repo(root, resolved):
            raise DocError(f"folder {resolved!r} is in a nested git repository")
    return resolved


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


def _status_entries(repo_path: Path, pathspec: tuple[str, ...]) -> list[str]:
    proc = _run_git(
        repo_path,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all", *pathspec],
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
    repo_path: Path, rev_range: str, pathspec: tuple[str, ...]
) -> tuple[tuple[CommitSummary, ...], int]:
    total = int(
        _run_git(
            repo_path, ["rev-list", "--count", rev_range, *pathspec]
        ).stdout.strip()
    )
    proc = _run_git(
        repo_path,
        [
            "log",
            f"-n{_MAX_COMMIT_LIST}",
            "-z",
            "--format=%H%x1f%s",
            rev_range,
            *pathspec,
        ],
    )
    commits = tuple(
        CommitSummary(sha=item.partition("\x1f")[0], subject=item.partition("\x1f")[2])
        for item in proc.stdout.split("\0")
        if item
    )
    return commits, total


def inspect_repo_status(repo: RepoConfig, repo_state: RepoState | None) -> RepoStatus:
    """Inspect git checkpoint, unconfirmed commits, dirty state, and oldest folder."""
    resolved, _, pathspec = _doc_tree(repo)
    head = head_sha(resolved)
    checkpoint = repo_state.checkpoint if repo_state is not None else None
    visits = repo_state.folder_visits if repo_state is not None else {}
    dirty_files = _status_entries(resolved, pathspec)
    commits: tuple[CommitSummary, ...] = ()
    commit_count = 0
    changed = checkpoint is not None and head is None
    missing = False
    diverged = False

    if head is not None:
        if checkpoint is None:
            commits, commit_count = _read_commits(resolved, head, pathspec)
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
                commits, commit_count = _read_commits(resolved, head, pathspec)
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
                # A merge can change the tree without a listed commit in scope.
                changed = (
                    _run_git(
                        resolved,
                        ["diff-tree", "-r", "--quiet", checkpoint, head, *pathspec],
                        check=False,
                    ).returncode
                    != 0
                )
                commits, commit_count = _read_commits(
                    resolved, f"{checkpoint}..{head}", pathspec
                )

    has_unconfirmed = bool(dirty_files or commit_count or missing or changed)
    folders = discover_folders(repo)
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
