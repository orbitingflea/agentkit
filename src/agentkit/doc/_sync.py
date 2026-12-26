"""Secret-scanned Git sync between a documentation repository and its private remote."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.doc._config import DocError, RepoConfig
from agentkit.doc._git import _git_env, _run_git, ensure_git_repo, head_sha

_PROBE_TIMEOUT_SECONDS = 30
_ADVERTISEMENT_TYPE = "application/x-git-upload-pack-advertisement"


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Outcome of one successful repository sync."""

    repo: str
    status: Literal["local_only", "up_to_date", "pushed"]
    head: str | None = None


def _anonymous_url(remote: str) -> str | None:
    if remote.startswith(("/", "file://")):
        return None
    scheme, separator, _ = remote.partition("://")
    if not separator:
        host, colon, path = remote.partition(":")
        if not colon or "/" in host:
            raise DocError(f"remote must be a URL or an absolute path: {remote}")
        return f"https://{host.rpartition('@')[2]}/{path.strip('/')}"
    if scheme in ("http", "https"):
        return remote.rstrip("/")
    if scheme == "ssh":
        from urllib.parse import urlsplit

        parts = urlsplit(remote)
        if not parts.hostname:
            raise DocError(f"remote must include a host: {remote}")
        return f"https://{parts.hostname}{parts.path.rstrip('/')}"
    raise DocError(f"unsupported remote scheme {scheme!r}")


def ensure_private_remote(remote: str) -> None:
    """Raise unless the remote is a local path or its host denies anonymous reads."""
    url = _anonymous_url(remote)
    if url is None:
        return
    import urllib.error
    import urllib.request
    from http.client import HTTPException

    request = urllib.request.Request(
        f"{url}/info/refs?service=git-upload-pack", headers={"User-Agent": "git/2"}
    )
    try:
        with urllib.request.urlopen(
            request, timeout=_PROBE_TIMEOUT_SECONDS
        ) as response:
            if response.headers.get_content_type() == _ADVERTISEMENT_TYPE:
                raise DocError(f"remote is public; make it private first: {remote}")
            reason = "the host answered without a Git response"
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return
        reason = f"HTTP {exc.code}"
    except (OSError, HTTPException, ValueError) as exc:
        reason = str(exc)
    raise DocError(f"cannot verify that the remote is private: {remote}: {reason}")


def _list_remote_branch(root: Path, remote: str, branch: str) -> str | None:
    """Return the remote branch commit SHA, or None when the branch is absent."""
    ref = f"refs/heads/{branch}"
    listing = _run_git(root, ["ls-remote", remote, ref]).stdout.split()
    return listing[0] if listing else None


def _fetch_remote_branch(root: Path, remote: str, branch: str) -> str:
    """Fetch the remote branch without tags and return its fetched commit SHA."""
    ref = f"refs/heads/{branch}"
    _run_git(root, ["fetch", "--quiet", "--no-tags", remote, ref])
    return _run_git(
        root, ["rev-parse", "--verify", "FETCH_HEAD^{commit}"]
    ).stdout.strip()


def fetch_branch(root: Path, remote: str, branch: str) -> str | None:
    """Fetch the remote branch and return its commit SHA, or None when it is absent."""
    if _list_remote_branch(root, remote, branch) is None:
        return None
    return _fetch_remote_branch(root, remote, branch)


def _scan_secrets(root: Path, *args: str) -> None:
    command = ["gitleaks", "git", "--no-banner", "--no-color", "--redact", "--verbose"]
    try:
        proc = subprocess.run(
            [*command, *args, "."],
            cwd=root,
            stdin=subprocess.DEVNULL,
            env=_git_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise DocError(
            f"cannot run gitleaks (8.19.1 or later required): {exc}"
        ) from exc
    if proc.returncode != 0:
        detail = f"{proc.stdout}\n{proc.stderr}".strip()
        raise DocError(f"gitleaks blocked the sync of {root}:\n{detail}")


def _scan_commits(root: Path, revisions: str) -> None:
    """Scan commits after proving them readable, because gitleaks passes a failed git log."""
    _run_git(root, ["rev-list", "--objects", "--quiet", revisions])
    _scan_secrets(root, f"--log-opts=--diff-merges=remerge {revisions}")


def commit_changes(root: Path) -> None:
    """Stage all changes, scan with gitleaks, and commit if anything changed."""
    _run_git(root, ["add", "--all"])
    if _run_git(root, ["diff", "--cached", "--quiet"], check=False).returncode == 0:
        return
    _scan_secrets(root, "--staged")
    _run_git(root, ["commit", "--quiet", "-m", "Sync documentation changes"])


def _merge_remote(root: Path, head: str, remote_sha: str) -> str:
    """Merge a fetched commit into the checked-out branch and return the new head."""
    preview = _run_git(
        root,
        [
            "-c",
            "core.quotepath=false",
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            head,
            remote_sha,
        ],
        check=False,
    )
    tree, *conflicts = preview.stdout.splitlines() or [""]
    if preview.returncode == 1:
        files = ", ".join(conflicts)
        raise DocError(
            f"local and remote edits conflict in {files}; nothing was merged or pushed. "
            f"Run 'git merge {remote_sha}' in {root}, resolve, commit, and sync again"
        )
    if preview.returncode != 0:
        raise DocError(f"cannot merge remote into {root}: {preview.stderr.strip()}")
    # Git protects ignored files only in a fast-forward, so build the merge commit first.
    base = _run_git(root, ["merge-base", head, remote_sha]).stdout.strip()
    if base == remote_sha:
        return head
    if base != head:
        message = "Merge remote documentation changes"
        parents = ["-p", head, "-p", remote_sha]
        commit = _run_git(root, ["commit-tree", tree, *parents, "-m", message])
        remote_sha = commit.stdout.strip()
    options = ["--quiet", "--ff-only", "--no-autostash", "--no-overwrite-ignore"]
    _run_git(root, ["merge", *options, remote_sha])
    return remote_sha


def sync_repo(repo: RepoConfig) -> SyncResult:
    """Commit local edits, merge the remote branch, and push secret-scanned commits."""
    root = ensure_git_repo(repo.path)
    if repo.remote is None:
        return SyncResult(repo.name, "local_only")
    current = _run_git(root, ["symbolic-ref", "--short", "HEAD"], check=False)
    if current.stdout.strip() != repo.branch:
        raise DocError(f"{root} is not on branch {repo.branch!r}")
    if _run_git(root, ["ls-files", "--unmerged"]).stdout:
        raise DocError(f"{root} has unresolved merge conflicts")

    head = head_sha(root)
    if head is None:
        raise DocError(f"{root} has no commits; run 'agentkit doc init' first")
    commit_changes(root)
    head = head_sha(root) or head
    remote_sha = _list_remote_branch(root, repo.remote, repo.branch)
    if remote_sha == head:
        return SyncResult(repo.name, "up_to_date", head)
    if remote_sha is not None:
        remote_sha = _fetch_remote_branch(root, repo.remote, repo.branch)
        if remote_sha == head:
            return SyncResult(repo.name, "up_to_date", head)
        head = _merge_remote(root, head, remote_sha)
        if head == remote_sha:
            return SyncResult(repo.name, "up_to_date", head)

    outgoing = head if remote_sha is None else f"{remote_sha}..{head}"
    _scan_commits(root, outgoing)
    ensure_private_remote(repo.remote)
    _run_git(root, ["push", "--quiet", repo.remote, f"{head}:refs/heads/{repo.branch}"])
    return SyncResult(repo.name, "pushed", head)
