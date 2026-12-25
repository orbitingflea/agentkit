"""Secret-scanned Git sync between a documentation repository and its private remote."""

from __future__ import annotations

import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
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
        parts = urllib.parse.urlsplit(remote)
        return f"https://{parts.hostname}{parts.path.rstrip('/')}"
    raise DocError(f"unsupported remote scheme {scheme!r}")


def ensure_private_remote(remote: str) -> None:
    """Raise unless the remote is a local path or its host denies anonymous reads."""
    url = _anonymous_url(remote)
    if url is None:
        return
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


def fetch_branch(root: Path, remote: str, branch: str) -> str | None:
    """Fetch the remote branch and return its commit SHA, or None when it is absent."""
    ref = f"refs/heads/{branch}"
    listing = _run_git(root, ["ls-remote", remote, ref]).stdout.split()
    if not listing:
        return None
    _run_git(root, ["fetch", "--quiet", "--no-tags", remote, ref])
    return listing[0]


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
        raise DocError(f"cannot run gitleaks (8.19 or later required): {exc}") from exc
    if proc.returncode != 0:
        detail = f"{proc.stdout}\n{proc.stderr}".strip()
        raise DocError(f"gitleaks blocked the sync of {root}:\n{detail}")


def _scan_commits(root: Path, revisions: str) -> None:
    """Scan commits after proving them readable, because gitleaks passes a failed git log."""
    _run_git(root, ["rev-list", "--objects", "--quiet", revisions])
    _scan_secrets(root, f"--log-opts=--diff-merges=remerge {revisions}")


def _commit_changes(root: Path) -> None:
    _run_git(root, ["add", "--all"])
    if _run_git(root, ["diff", "--cached", "--quiet"], check=False).returncode == 0:
        return
    _scan_secrets(root, "--staged")
    _run_git(root, ["commit", "--quiet", "-m", "Sync documentation changes"])


def ensure_ignored_files_kept(root: Path, incoming: str) -> None:
    """Raise when an incoming tree would replace files that Git ignores locally."""
    ignored = _run_git(
        root, ["ls-files", "-z", "--others", "--ignored", "--exclude-standard"]
    ).stdout.split("\0")
    tracked = _run_git(
        root, ["ls-tree", "-r", "-z", "--name-only", incoming]
    ).stdout.split("\0")
    if clash := sorted((set(ignored) & set(tracked)) - {""}):
        raise DocError(
            f"remote pages would replace ignored local files in {root}: {', '.join(clash)}"
        )


def _merge_remote(root: Path, remote_sha: str) -> None:
    preview = _run_git(
        root,
        [
            "-c",
            "core.quotepath=false",
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            "HEAD",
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
    ensure_ignored_files_kept(root, tree)
    _run_git(
        root, ["merge", "--quiet", "--no-edit", "--ff", "--no-autostash", remote_sha]
    )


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

    _commit_changes(root)
    remote_sha = fetch_branch(root, repo.remote, repo.branch)
    if remote_sha is not None:
        _merge_remote(root, remote_sha)
    head = head_sha(root)
    if head is None:
        raise DocError(f"{root} has no commits; run 'agentkit doc init' first")
    if head == remote_sha:
        return SyncResult(repo.name, "up_to_date", head)

    outgoing = head if remote_sha is None else f"{remote_sha}..{head}"
    _scan_commits(root, outgoing)
    ensure_private_remote(repo.remote)
    _run_git(root, ["push", "--quiet", repo.remote, f"{head}:refs/heads/{repo.branch}"])
    return SyncResult(repo.name, "pushed", head)
