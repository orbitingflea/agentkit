"""Read which commits are already published and select the rest for git-push-gate."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit._markdown import render
from agentkit.review import GitTarget, InputError, PathTarget
from agentkit.review._egress.git_push_args import classify_git_remote
from agentkit.review._git import COMMIT_HEX, clean_env, discover_repo, run_git
from agentkit.review._workflow.privacy_regex import extract_added_diff

# Git for Windows stores this setting in 32 bits and refuses larger values.
_BIG_FILE_BYTES = 2**32 - 1 if sys.platform == "win32" else 2**40
_DIFF_TREE_ARGS = (
    "--root",
    "-r",
    "-p",
    "--cc",
    "--full-index",
    "--no-renames",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
)
_REMOTE_TIMEOUT_SECONDS = 60.0
_TEMP_REMOTE = "agentkit-published"
# Neither the user's refs nor their settings may take part in the fetch.
# Every advertised tip (tags included) is passed via --stdin, so --no-tags skips
# redundant tag auto-following.
_FETCH_OPTIONS = (
    "--no-write-fetch-head",
    "--no-tags",
    "--no-prune",
    "--no-prune-tags",
    "--no-recurse-submodules",
    "--no-auto-gc",
    "--stdin",
)


@dataclass(frozen=True, slots=True)
class PushRefUpdate:
    """One ref update reported by git's pre-push hook."""

    local_ref: str
    local_sha: str
    remote_ref: str
    remote_sha: str


@dataclass(frozen=True, slots=True)
class PublishedCommits:
    """Every ref tip that is published, and a repository that has the history of all of them."""

    repo: Path
    tips: frozenset[str]
    remote_is_empty: bool


def _remote_git(
    cmd: Sequence[str], *, cwd: Path | None, env: Mapping[str, str], stdin: str = ""
) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=stdin.encode(),
            capture_output=True,
            env=env,
            timeout=_REMOTE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if proc.returncode else proc.stdout.decode("utf-8", "replace")


def _fetch_tips(
    git: Sequence[str], url: str, *, cwd: Path | None, env: Mapping[str, str]
) -> frozenset[str] | None:
    """List all ref tips at url and fetch the commits that are not local, without their files."""
    # --filter would write to the repository's config, so the filter comes in through -c.
    cmd = [
        *git,
        *("-c", f"remote.{_TEMP_REMOTE}.url={url}"),
        *("-c", f"remote.{_TEMP_REMOTE}.promisor=true"),
        *("-c", f"remote.{_TEMP_REMOTE}.partialCloneFilter=tree:0"),
    ]
    refs = _remote_git([*cmd, "ls-remote", "--refs", _TEMP_REMOTE], cwd=cwd, env=env)
    if not refs:
        return None if refs is None else frozenset()
    tips = frozenset(line.split("\t")[0] for line in refs.splitlines())
    fetched = _remote_git(
        [*cmd, "fetch", *_FETCH_OPTIONS, _TEMP_REMOTE],
        cwd=cwd,
        env=env,
        stdin="\n".join(tips),
    )
    return None if fetched is None else tips


def _other_github_slugs(
    git: Sequence[str], cwd: Path | None, remote_url: str
) -> set[str]:
    """Return the owner/repo of each configured GitHub fetch remote other than remote_url."""

    def github_slug(url: str) -> str | None:
        return classify_git_remote(url, gated_hosts=("github.com",))[1]

    remotes = _remote_git([*git, "remote", "-v"], cwd=cwd, env=os.environ) or ""
    slugs = {
        github_slug(line.partition("\t")[2].partition(" (fetch)")[0])
        for line in remotes.splitlines()
        if " (fetch)" in line
    }
    return {slug for slug in slugs if slug} - {github_slug(remote_url)}


def read_published_commits(
    repo_path: Path,
    *,
    remote_url: str,
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    scratch_root: Path,
) -> PublishedCommits:
    """Read from the remotes which commits are public or already at remote_url."""
    repo = discover_repo(repo_path)
    scratch = scratch_root / "published.git"
    object_format = f"--object-format={repo.object_format}"
    run_git(scratch_root, "init", "--bare", object_format, str(scratch))
    alternates = scratch / "objects" / "info" / "alternates"
    alternates.write_text(
        f"{repo.common_dir / 'objects'}\n", encoding="utf-8", newline="\n"
    )
    if repo.shallow is not None:
        shutil.copyfile(repo.shallow, scratch / "shallow")

    git = [real_git, *global_opts]
    user_env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OBJECT_DIRECTORY": str(scratch / "objects"),
    }
    remote_tips = _fetch_tips(git, remote_url, cwd=cwd, env=user_env)
    if remote_tips is None:
        raise InputError("cannot read the published commits of the push remote")

    # Without the user's config and credentials, only a public repository answers.
    public_env = clean_env(
        {
            "HOME": str(scratch_root),
            "GIT_ASKPASS": "",
            "SSH_ASKPASS": "",
            "GIT_ALLOW_PROTOCOL": "https",
        }
    )
    tips = set(remote_tips)
    for slug in _other_github_slugs(git, cwd, remote_url):
        url = f"https://github.com/{slug}.git"
        public_git = [real_git, "-C", str(scratch)]
        tips |= _fetch_tips(public_git, url, cwd=None, env=public_env) or set()
    return PublishedCommits(scratch, frozenset(tips), not remote_tips)


def _unpublished_commits(
    published: PublishedCommits, head_commit: str
) -> tuple[list[str], list[str]]:
    """Return the unpublished commits of head_commit and the published parents they stand on."""
    revs = "\n".join([head_commit, *(f"^{tip}" for tip in published.tips)])
    options = ("--reverse", "--date-order", "--boundary", "--stdin")
    out = run_git(published.repo, "rev-list", *options, stdin=revs.encode()).stdout
    listed = out.decode("ascii").split()
    commits = [oid for oid in listed if not oid.startswith("-")]
    shallow = published.repo / "shallow"
    if shallow.exists() and not set(
        shallow.read_text(encoding="ascii").split()
    ).isdisjoint(commits):
        raise InputError(
            "this shallow clone hides which commits are already published;"
            " run `git fetch --unshallow` (with the remote's name if the clone"
            " has more than one), then push again"
        )
    return commits, [oid[1:] for oid in listed if oid.startswith("-")]


def _branch_target(
    repo_path: Path, head: str, boundary: Sequence[str], scratch: Path
) -> GitTarget:
    """Compare the push with the union of its published parents."""
    if not boundary:
        raise InputError("no common base for push gate checks")
    base, *others = (
        run_git(repo_path, "merge-base", "--independent", *boundary)
        .stdout.decode("ascii")
        .splitlines()
    )
    if not others:
        return GitTarget(repo=repo_path, base=base, head=head)

    def join(tree: str, left: str, right: str) -> str:
        identity = (
            "-c",
            "user.name=agentkit-review",
            "-c",
            "user.email=agentkit-review@localhost",
        )
        commit = run_git(
            scratch, *identity, "commit-tree", tree, "-p", left, "-p", right
        )
        return commit.stdout.decode("ascii").strip()

    for other in others:
        merge = run_git(
            scratch,
            "merge-tree",
            "--write-tree",
            "--allow-unrelated-histories",
            base,
            other,
            check=False,
        )
        if merge.returncode not in (0, 1):
            raise InputError("cannot merge published history for push gate checks")
        base = join(merge.stdout.splitlines()[0].decode("ascii"), base, other)
    return GitTarget(repo=scratch, base=base, head=join(f"{head}^{{tree}}", base, head))


def _full_commit_messages(repo_path: Path, commits: Sequence[str]) -> str:
    if not commits:
        return "(none)"
    stdin = ("\n".join(commits) + "\n").encode("ascii")
    out = run_git(
        repo_path,
        "log",
        "--no-walk=unsorted",
        "--encoding=UTF-8",
        "--format=commit %H%n%B---",
        "--stdin",
        stdin=stdin,
    ).stdout
    return out.decode("utf-8", "replace").strip()


def _format_push_meta(
    remote_ref: str,
    commit_messages: str,
    tags: Sequence[str],
) -> str:
    parts = [render("review/push#ref", remote_ref=remote_ref)]
    for tag_text in tags:
        parts.append(render("review/push#tag", tag=tag_text.strip()))
    parts.append(render("review/push#commits", body=commit_messages))
    return "\n\n".join(parts) + "\n"


def prepare_ref_update(
    repo_path: Path,
    update: PushRefUpdate,
    published: PublishedCommits,
    *,
    ref_dir: Path,
    check_branch: bool,
) -> tuple[PathTarget, GitTarget | None]:
    """Prepare the privacy-check directory and branch diff range for one pushed ref."""
    head_commit = update.local_sha
    tags: list[str] = []
    while True:
        obj_type = run_git(
            repo_path, "--no-replace-objects", "cat-file", "-t", head_commit
        ).stdout.strip()
        if obj_type == b"commit":
            break
        if obj_type != b"tag":
            raise InputError(
                f"unsupported pushed git object type {obj_type!r} for {update.remote_ref}"
            )
        tag = run_git(
            repo_path, "--no-replace-objects", "cat-file", "tag", head_commit
        ).stdout.decode("utf-8", "replace")
        tags.append(tag)
        header = tag.partition("\n")[0]
        head_commit = header.removeprefix("object ")
        if not header.startswith("object ") or not COMMIT_HEX.fullmatch(head_commit):
            raise InputError(f"invalid tag target for {update.remote_ref}")

    commits, boundary = _unpublished_commits(published, head_commit)
    target = None
    if (
        check_branch
        and commits
        and not published.remote_is_empty
        and not tags
        and update.remote_ref.startswith("refs/heads/")
    ):
        target = _branch_target(repo_path, head_commit, boundary, published.repo)
    meta = _format_push_meta(
        update.remote_ref, _full_commit_messages(repo_path, commits), tags
    )
    diff_patch: bytes | None = None
    if commits:
        stdin = ("\n".join(commits) + "\n").encode("ascii")
        # Pin core.bigFileThreshold so large text files (or repos configured
        # with a low threshold) are still diffed as text while real binary
        # blobs emit only a marker line instead of base85 patch bodies.
        raw_patch = run_git(
            repo_path,
            "-c",
            f"core.bigFileThreshold={_BIG_FILE_BYTES}",
            "diff-tree",
            *_DIFF_TREE_ARGS,
            "--stdin",
            stdin=stdin,
        ).stdout.decode("utf-8", "replace")
        added_patch = extract_added_diff(raw_patch)
        if added_patch:
            diff_patch = (added_patch + "\n").encode("utf-8")

    ref_dir.mkdir()
    (ref_dir / "push-meta.txt").write_text(meta, encoding="utf-8")
    if diff_patch:
        (ref_dir / "diff.patch").write_bytes(diff_patch)

    return PathTarget(path=ref_dir), target
