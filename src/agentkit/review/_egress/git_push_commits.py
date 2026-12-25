"""Commit selection and live remote negotiation for git-push-gate."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit._markdown import render
from agentkit.review import GitTarget, InputError, PathTarget
from agentkit.review._egress.git_push_args import classify_git_remote
from agentkit.review._git import (
    COMMIT_HEX,
    clean_env,
    discover_repo,
    parse_repo_slug,
    resolve_commit,
    run_git,
)
from agentkit.review._workflow.privacy_regex import extract_added_diff

_ZERO_SHA_RE = re.compile(r"^0+$")
_DIFF_TREE_ARGS = (
    "--root",
    "-r",
    "-p",
    "--cc",
    "--binary",
    "--full-index",
    "--no-renames",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
)
_GITHUB_PUBLIC_HOSTS: tuple[str, ...] = ("github.com", "ssh.github.com")
_PROBE_TIMEOUT_SECONDS = 15.0
_MAX_STALE_FRONTIER_PROBES = 8


@dataclass(frozen=True, slots=True)
class PushRefUpdate:
    """One ref update reported by git's pre-push hook."""

    local_ref: str
    local_sha: str
    remote_ref: str
    remote_sha: str


def _run_remote_git(
    cmd: Sequence[str],
    *,
    cwd: Path | None,
    env: dict[str, str] | None = None,
    timeout: float = _PROBE_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _negotiated_commits(
    proc: subprocess.CompletedProcess[bytes] | None,
) -> tuple[str, ...]:
    if proc is None or proc.returncode != 0:
        return ()
    return tuple(
        dict.fromkeys(
            oid
            for line in proc.stdout.decode("ascii", "replace").splitlines()
            if COMMIT_HEX.fullmatch(oid := line.strip())
        )
    )


def list_other_github_slugs(
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    *,
    remote_url: str,
) -> tuple[str, ...]:
    """Return sorted GitHub owner/repo slugs from configured remotes other than remote_url."""
    is_target_gh, target_slug = classify_git_remote(
        remote_url, gated_hosts=_GITHUB_PUBLIC_HOSTS, gate_all_remotes=False
    )
    exclude_slug = target_slug if is_target_gh else None
    proc = _run_remote_git([real_git, *global_opts, "remote"], cwd=cwd)
    if proc is None or proc.returncode != 0:
        return ()
    slugs: set[str] = set()
    for raw_name in proc.stdout.decode("utf-8", "replace").splitlines():
        name = raw_name.strip()
        if not name:
            continue
        urls_proc = _run_remote_git(
            [real_git, *global_opts, "remote", "get-url", "--all", "--", name], cwd=cwd
        )
        if urls_proc is None or urls_proc.returncode != 0:
            continue
        for raw_url in urls_proc.stdout.decode("utf-8", "replace").splitlines():
            url = raw_url.strip()
            if not url:
                continue
            is_gh, slug = classify_git_remote(
                url, gated_hosts=_GITHUB_PUBLIC_HOSTS, gate_all_remotes=False
            )
            if is_gh and slug is not None and slug != exclude_slug:
                slugs.add(slug)
    return tuple(sorted(slugs))


def negotiate_remote_commits(
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    remote_url: str,
    tip_commit: str,
    *,
    timeout: float = _PROBE_TIMEOUT_SECONDS,
) -> tuple[str, ...]:
    """Return ancestors of tip_commit confirmed live on remote_url via git fetch --negotiate-only."""
    if not remote_url.strip() or not COMMIT_HEX.fullmatch(tip_commit):
        return ()
    cmd = [
        real_git,
        *global_opts,
        "-c",
        "protocol.version=2",
        "-c",
        "core.hooksPath=/dev/null",
        "fetch",
        "--negotiate-only",
        f"--negotiation-tip={tip_commit}",
        "--",
        remote_url,
    ]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}
    return _negotiated_commits(_run_remote_git(cmd, cwd=cwd, env=env, timeout=timeout))


def _init_probe_repo(
    repo_path: Path, scratch_root: Path, real_git: str, timeout: float
) -> tuple[Path, Path] | None:
    probe_dir = scratch_root / "probe.git"
    empty_home = scratch_root / "probe-home"
    alt_file = probe_dir / "objects" / "info" / "alternates"
    if alt_file.is_file():
        return probe_dir, empty_home
    try:
        repo = discover_repo(repo_path)
    except InputError:
        return None
    empty_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    fmt = f"--object-format={repo.object_format}"
    init = _run_remote_git(
        [real_git, "init", "--bare", fmt, str(probe_dir)],
        cwd=None,
        env=clean_env({"HOME": str(empty_home)}),
        timeout=timeout,
    )
    if init is None or init.returncode:
        return None
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    alt_file.write_text(f"{repo.common_dir / 'objects'}\n", encoding="utf-8")
    return probe_dir, empty_home


def negotiate_public_github_commits(
    repo_path: Path,
    repo_slug: str,
    tip_commit: str,
    *,
    real_git: str = "git",
    scratch_root: Path | None = None,
    timeout: float = _PROBE_TIMEOUT_SECONDS,
) -> tuple[str, ...]:
    """Return ancestors of tip_commit confirmed live on public github.com/<repo_slug> without auth."""
    try:
        slug = parse_repo_slug(repo_slug)
    except ValueError:
        return ()
    if not COMMIT_HEX.fullmatch(tip_commit):
        return ()
    with contextlib.ExitStack() as stack:
        root = scratch_root
        if root is None:
            td = stack.enter_context(tempfile.TemporaryDirectory(prefix="ar-probe-"))
            root = Path(td)
            os.chmod(root, 0o700)
        probe = _init_probe_repo(repo_path, root, real_git, timeout)
        if probe is None:
            return ()
        probe_dir, empty_home = probe
        cmd = [
            real_git,
            "-C",
            str(probe_dir),
            "-c",
            "protocol.version=2",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "credential.helper=",
            "-c",
            "core.askPass=",
            "-c",
            "http.extraHeader=",
            "fetch",
            "--negotiate-only",
            f"--negotiation-tip={tip_commit}",
            "--",
            f"https://github.com/{slug}.git",
        ]
        env = clean_env(
            {
                "HOME": str(empty_home),
                "GIT_ASKPASS": "",
                "SSH_ASKPASS": "",
                "GIT_ALLOW_PROTOCOL": "https",
            }
        )
        return _negotiated_commits(
            _run_remote_git(cmd, cwd=None, env=env, timeout=timeout)
        )


def _list_commits(
    repo_path: Path, head_commit: str, excluded_commits: Sequence[str]
) -> tuple[list[str], list[str], dict[str, tuple[str, ...]]]:
    lines = [head_commit, *(f"^{sha}" for sha in dict.fromkeys(excluded_commits))]
    out = run_git(
        repo_path,
        "rev-list",
        "--reverse",
        "--date-order",
        "--boundary",
        "--parents",
        "--stdin",
        stdin=("\n".join(lines) + "\n").encode("ascii"),
    ).stdout
    commits: list[str] = []
    boundary: list[str] = []
    parents: dict[str, tuple[str, ...]] = {}
    for line in out.decode("ascii").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith("-"):
            boundary.append(parts[0][1:])
        else:
            commits.append(parts[0])
            parents[parts[0]] = tuple(parts[1:])
    return commits, boundary, parents


def _mark_ancestors(
    start: str, parents: Mapping[str, tuple[str, ...]], seen: set[str]
) -> None:
    stack = [start]
    while stack:
        sha = stack.pop()
        if sha in seen:
            continue
        seen.add(sha)
        stack.extend(p for p in parents.get(sha, ()) if p in parents and p not in seen)


_MULTI_ENTRY = ""


def _next_negotiation_frontier(
    commits: Sequence[str],
    parents: Mapping[str, tuple[str, ...]],
    tried: set[str],
) -> str | None:
    entry_of: dict[str, str | None] = {}
    for sha in commits:
        entry: str | None = None
        for parent in parents[sha]:
            incoming = entry_of.get(parent, sha)
            if incoming is None:
                continue
            if entry is None or entry == incoming:
                entry = incoming
            else:
                entry = _MULTI_ENTRY
                break
        entry_of[sha] = entry

    for sha in reversed(commits):
        sha_entry = entry_of[sha]
        if sha_entry is None:
            continue
        sha_parents = parents[sha]
        has_excluded_parent = any(p not in entry_of for p in sha_parents)
        for parent in sha_parents:
            if (
                parent in entry_of
                and parent not in tried
                and (has_excluded_parent or entry_of[parent] != sha_entry)
            ):
                return parent
    return None


def _branch_target(
    repo_path: Path, head: str, boundary: list[str], scratch_root: Path, real_git: str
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

    probe = _init_probe_repo(repo_path, scratch_root, real_git, _PROBE_TIMEOUT_SECONDS)
    if probe is None:
        raise InputError("cannot prepare published history for push gate checks")
    repo, _ = probe

    def join(tree: str, left: str, right: str) -> str:
        identity = (
            "-c",
            "user.name=agentkit-review",
            "-c",
            "user.email=agentkit-review@localhost",
        )
        commit = run_git(repo, *identity, "commit-tree", tree, "-p", left, "-p", right)
        return commit.stdout.decode("ascii").strip()

    for other in others:
        merge = run_git(
            repo,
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
    return GitTarget(repo=repo, base=base, head=join(f"{head}^{{tree}}", base, head))


def _select_unscanned_commits(
    repo_path: Path,
    head_commit: str,
    update: PushRefUpdate,
    *,
    remote_url: str,
    other_github_slugs: Sequence[str],
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    scratch_root: Path,
    negotiate_cache: dict[tuple[str, str], tuple[str, ...]],
    check_branch: bool,
) -> tuple[list[str], GitTarget | None]:
    excluded: list[str] = []
    if not _ZERO_SHA_RE.fullmatch(update.remote_sha):
        with contextlib.suppress(InputError):
            excluded.append(resolve_commit(repo_path, update.remote_sha))

    commits, boundary, parents = _list_commits(repo_path, head_commit, excluded)
    if not commits:
        return commits, None

    def _probe(slug: str | None, tip: str) -> tuple[str, ...]:
        key = (slug or "same", tip)
        if key not in negotiate_cache:
            negotiate_cache[key] = (
                negotiate_remote_commits(real_git, global_opts, cwd, remote_url, tip)
                if slug is None
                else negotiate_public_github_commits(
                    repo_path,
                    slug,
                    tip,
                    real_git=real_git,
                    scratch_root=scratch_root,
                )
            )
        return negotiate_cache[key]

    for slug in (None, *other_github_slugs):
        tried: set[str] = {head_commit}
        acks = _probe(slug, head_commit)
        if not acks:
            if slug is None and check_branch:
                refs = _run_remote_git(
                    [real_git, *global_opts, "ls-remote", "--", remote_url],
                    cwd=cwd,
                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                )
                if refs is None or refs.returncode or refs.stdout:
                    raise InputError(
                        "cannot negotiate a remote base for push gate checks"
                    )
                check_branch = False
            continue

        excluded.extend(acks)
        commits, boundary, parents = _list_commits(repo_path, head_commit, excluded)
        if not commits:
            return commits, None

        stale = 0
        while (
            stale < _MAX_STALE_FRONTIER_PROBES
            and (tip := _next_negotiation_frontier(commits, parents, tried)) is not None
        ):
            tip_acks = _probe(slug, tip)
            if not tip_acks:
                _mark_ancestors(tip, parents, tried)
                stale += 1
                continue
            tried.add(tip)
            prev_count = len(commits)
            excluded.extend(tip_acks)
            commits, boundary, parents = _list_commits(repo_path, head_commit, excluded)
            if not commits:
                return commits, None
            stale = 0 if len(commits) < prev_count else stale + 1
    if not check_branch:
        return commits, None
    return commits, _branch_target(
        repo_path, head_commit, boundary, scratch_root, real_git
    )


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
    tag_text: str | None,
) -> str:
    parts = [render("review/push#ref", remote_ref=remote_ref)]
    if tag_text is not None:
        parts.append(render("review/push#tag", tag=tag_text.strip()))
    parts.append(render("review/push#commits", body=commit_messages))
    return "\n\n".join(parts) + "\n"


def prepare_ref_update(
    repo_path: Path,
    update: PushRefUpdate,
    *,
    remote_url: str,
    other_github_slugs: Sequence[str],
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    scratch_root: Path,
    ref_index: int,
    negotiate_cache: dict[tuple[str, str], tuple[str, ...]],
    check_branch: bool,
) -> tuple[PathTarget, GitTarget | None]:
    """Prepare the privacy-check directory and branch diff range for one pushed ref."""
    obj_type = (
        run_git(repo_path, "cat-file", "-t", update.local_sha)
        .stdout.decode("ascii", "replace")
        .strip()
    )
    tag_text: str | None = None
    if obj_type == "tag":
        tag_text = run_git(repo_path, "cat-file", "-p", update.local_sha).stdout.decode(
            "utf-8", "replace"
        )
        head_commit = resolve_commit(repo_path, f"{update.local_sha}^{{commit}}")
    elif obj_type == "commit":
        head_commit = update.local_sha
    else:
        raise InputError(
            f"unsupported pushed git object type {obj_type!r} for {update.remote_ref}"
        )

    commits, target = _select_unscanned_commits(
        repo_path,
        head_commit,
        update,
        remote_url=remote_url,
        other_github_slugs=other_github_slugs,
        real_git=real_git,
        global_opts=global_opts,
        cwd=cwd,
        scratch_root=scratch_root,
        negotiate_cache=negotiate_cache,
        check_branch=check_branch
        and obj_type == "commit"
        and update.remote_ref.startswith("refs/heads/"),
    )
    meta = _format_push_meta(
        update.remote_ref, _full_commit_messages(repo_path, commits), tag_text
    )
    diff_patch: bytes | None = None
    if commits:
        stdin = ("\n".join(commits) + "\n").encode("ascii")
        raw_patch = run_git(
            repo_path,
            "diff-tree",
            *_DIFF_TREE_ARGS,
            "--stdin",
            stdin=stdin,
        ).stdout.decode("utf-8", "replace")
        added_patch = extract_added_diff(raw_patch)
        if added_patch:
            diff_patch = (added_patch + "\n").encode("utf-8")

    ref_dir = scratch_root / f"ref-{ref_index}"
    ref_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (ref_dir / "push-meta.txt").write_text(meta, encoding="utf-8")
    if diff_patch:
        (ref_dir / "diff.patch").write_bytes(diff_patch)

    return PathTarget(path=ref_dir), target
