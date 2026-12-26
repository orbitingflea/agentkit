"""Create or adopt documentation repositories and the folder links that mount them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit._markdown import render
from agentkit.doc._config import DocError, RepoConfig
from agentkit.doc._git import (
    _resolve_folder,
    _run_git,
    ensure_git_repo,
    head_sha,
)
from agentkit.doc._state import normalize_folder
from agentkit.doc._sync import (
    commit_changes,
    ensure_private_remote,
    fetch_branch,
    sync_repo,
)


@dataclass(frozen=True, slots=True)
class InitResult:
    """Outcome of initializing one configured documentation repository."""

    repo: str
    path: Path
    status: Literal["created", "cloned", "existing"]


def _populate(repo: RepoConfig, root: Path) -> Literal["created", "cloned"]:
    _run_git(root, ["symbolic-ref", "HEAD", f"refs/heads/{repo.branch}"])
    if repo.remote is not None:
        ensure_private_remote(repo.remote)
        if remote_sha := fetch_branch(root, repo.remote, repo.branch):
            options = ["--quiet", "--no-overwrite-ignore", "-B", repo.branch]
            _run_git(root, ["checkout", *options, remote_sha])
            return "cloned"
    index = root / repo.subdir / "index.md"
    if not index.exists():
        index.parent.mkdir(parents=True, exist_ok=True)
        text = render("doc/init_index", name=repo.name)
        index.write_text(f"{text}\n", encoding="utf-8")
    if repo.remote is None:
        _run_git(root, ["add", "--", str(index)])
        message = "Initialize documentation"
        _run_git(root, ["commit", "--quiet", "-m", message, "--", str(index)])
    else:
        commit_changes(root)
    return "created"


def _link_folder(root: Path, link: Path, folder: str) -> None:
    normalized = normalize_folder(folder)
    candidate = (root / normalized).resolve(strict=False)
    if not candidate.is_relative_to(root):
        raise DocError(f"folder {normalized!r} escapes {root}")
    candidate.mkdir(parents=True, exist_ok=True)
    target = root / _resolve_folder(root, folder)
    if link.is_symlink() and link.resolve() == target:
        return
    link.symlink_to(target, target_is_directory=True)


def init_repo(repo: RepoConfig) -> InitResult:
    """Create or adopt the repository at its configured path and create missing links."""
    try:
        repo.path.mkdir(parents=True, exist_ok=True)
        inside = _run_git(repo.path, ["rev-parse", "--git-dir"], check=False)
        if inside.returncode != 0:
            _run_git(repo.path, ["init", "--quiet"])
        root = ensure_git_repo(repo.path)
        status = "existing" if head_sha(root) else _populate(repo, root)
        for link, folder in repo.links:
            _link_folder(root, link, folder)
        if (
            repo.remote
            and status != "cloned"
            and fetch_branch(root, repo.remote, repo.branch) is None
        ):
            sync_repo(repo)
    except OSError as exc:
        raise DocError(f"cannot initialize {repo.name!r}: {exc}") from exc
    return InitResult(repo.name, root, status)
