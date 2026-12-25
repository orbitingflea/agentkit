"""GitHub PR reference parsing, API client protocol, and gh-CLI implementation."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Protocol

from agentkit.review import InputError
from agentkit.review._git import (
    _GIT_ENV_STRIP,
    _SAFE_CONFIG,
    COMMIT_HEX,
    RepoInfo,
    discover_repo,
    infer_github_repo_slug,
    merge_base,
    parse_repo_slug,
    resolve_commit,
    run_git,
)
from agentkit.review._pr.models import (
    InlineCommentUnsupportedError,
    PrivacyGateBlockedError,
    PrMetadata,
    PrRef,
    PrState,
)

_PR_URL_RE = re.compile(
    r"^https?://github\.com/([^/]+)/([^/]+)/pull/(\d+)(?:/(?:files|commits|checks)?)?/?(?:[?#].*)?$",
    re.IGNORECASE,
)
_PR_SLUG_RE = re.compile(r"^([^/\s#]+)/([^/\s#]+)#(\d+)$")
_PR_NUM_RE = re.compile(r"^#?(\d+)$")


def parse_pr_ref(raw: str, *, default_repo_slug: str | None = None) -> PrRef:
    """Parse a PR URL, 'owner/repo#N', or '#N'/'N' (with default_repo_slug)."""
    text = raw.strip()
    if not text or "\0" in text:
        raise InputError(f"invalid PR reference: {raw!r}")

    url_m = _PR_URL_RE.fullmatch(text)
    if url_m is not None:
        try:
            slug = parse_repo_slug(f"{url_m.group(1)}/{url_m.group(2)}")
        except ValueError as exc:
            raise InputError(f"invalid PR URL {raw!r}: {exc}") from exc
        number = int(url_m.group(3))
        if number < 1:
            raise InputError(f"invalid PR number in {raw!r}")
        return PrRef(repo_slug=slug, number=number)

    slug_m = _PR_SLUG_RE.fullmatch(text)
    if slug_m is not None:
        try:
            slug = parse_repo_slug(f"{slug_m.group(1)}/{slug_m.group(2)}")
        except ValueError as exc:
            raise InputError(f"invalid PR reference {raw!r}: {exc}") from exc
        number = int(slug_m.group(3))
        if number < 1:
            raise InputError(f"invalid PR number in {raw!r}")
        return PrRef(repo_slug=slug, number=number)

    num_m = _PR_NUM_RE.fullmatch(text)
    if num_m is not None:
        number = int(num_m.group(1))
        if number < 1:
            raise InputError(f"invalid PR number in {raw!r}")
        if default_repo_slug is None:
            raise InputError(
                f"bare PR number {raw!r} requires a GitHub repository (--repo or git cwd); "
                "pass a full PR URL or 'owner/repo#number'"
            )
        try:
            slug = parse_repo_slug(default_repo_slug)
        except ValueError as exc:
            raise InputError(
                f"invalid repository slug {default_repo_slug!r}: {exc}"
            ) from exc
        return PrRef(repo_slug=slug, number=number)

    raise InputError(
        f"expected GitHub PR URL, 'owner/repo#number', or '#number': {raw!r}"
    )


class GitHubClient(Protocol):
    """Minimal GitHub operations needed for PR review and deterministic publishing."""

    def viewer_login(self) -> str | None:
        """Return the authenticated GitHub username, or None if unavailable."""

    def get_pr(self, ref: PrRef) -> PrMetadata:
        """Fetch live pull request metadata."""

    def create_review_comment(
        self,
        ref: PrRef,
        *,
        commit_id: str,
        path: str,
        line: int,
        body: str,
        start_line: int | None = None,
    ) -> tuple[str, str]:
        """Post one inline PR review comment and return (remote_id, remote_url)."""

    def create_issue_comment(self, ref: PrRef, *, body: str) -> tuple[str, str]:
        """Post one regular PR comment and return (remote_id, remote_url)."""

    def create_issue(
        self,
        ref: PrRef,
        *,
        title: str,
        body: str,
        labels: tuple[str, ...] = (),
    ) -> tuple[str, str]:
        """Create one GitHub issue and return (remote_id, remote_url)."""

    def ensure_pr_repo(
        self,
        pr: PrMetadata,
        *,
        dest_dir: Path,
        local_repo: Path | None = None,
        extra_revs: tuple[str, ...] = (),
    ) -> Path:
        """Return a read-only git repo path containing PR base, head, and extra_revs."""


class _GhApiError(InputError):
    """InputError carrying the raw gh error detail without the endpoint prefix."""

    def __init__(self, method: str, endpoint: str, detail: str) -> None:
        super().__init__(f"gh api {method} {endpoint} failed: {detail}")
        self.detail = detail


def _is_privacy_block_message(detail: str) -> bool:
    low = detail.lower()
    if "(checker " in low or "upstream host " in low or "http 503" in low:
        return False
    return (
        "blocked by privacy" in low
        or "privacy policy" in low
        or "privacy-recheck" in low
        or "privacy gate" in low
    )


def _is_inline_unsupported_message(detail: str) -> bool:
    low = detail.lower()
    return (
        "422" in low
        or "unprocessable" in low
        or "validation failed" in low
        or "pull_request_review_thread" in low
        or "could not be resolved" in low
    )


def _run_gh_api(
    endpoint: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cmd = ["gh", "api", "--hostname", "github.com", "--method", method, endpoint]
    stdin_bytes = b""
    if payload is not None:
        cmd.extend(["--input", "-"])
        stdin_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise InputError(f"failed to run gh api {endpoint}: {exc}") from exc
    stdout = proc.stdout.decode("utf-8", "replace").strip()
    stderr = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode != 0:
        detail = (
            "\n".join(p for p in (stderr, stdout) if p) or f"exit {proc.returncode}"
        )
        if _is_privacy_block_message(detail):
            raise PrivacyGateBlockedError(detail)
        raise _GhApiError(method, endpoint, detail)
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise InputError(f"gh api {endpoint} returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise InputError(f"gh api {endpoint} returned non-object JSON")
    return parsed


def _parse_pr_state(data: dict[str, Any]) -> PrState:
    if bool(data.get("merged")) or bool(data.get("merged_at")):
        return "merged"
    raw_state = str(data.get("state") or "").lower()
    if raw_state == "open":
        return "open"
    if raw_state == "merged":
        return "merged"
    return "closed"


_REMOTE_GIT_ENV_STRIP: frozenset[str] = _GIT_ENV_STRIP - {
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_NOSYSTEM",
    "GIT_CONFIG_SYSTEM",
}


def _remote_git_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _REMOTE_GIT_ENV_STRIP
        and not k.startswith("GIT_CONFIG_KEY_")
        and not k.startswith("GIT_CONFIG_VALUE_")
    }
    env["LC_ALL"] = "C"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    return env


def _run_remote_git(where: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    cmd = ["git", "-C", str(where), *_SAFE_CONFIG, *args]
    try:
        return subprocess.run(
            cmd,
            input=b"",
            capture_output=True,
            env=_remote_git_env(),
            check=False,
        )
    except OSError as exc:
        raise InputError(f"failed to run git in {where}: {exc}") from exc


def _has_commits(repo_dir: Path, revs: tuple[str, ...]) -> bool:
    for rev in revs:
        try:
            resolve_commit(repo_dir, rev)
        except InputError:
            return False
    return True


def _has_pr_history(
    repo_dir: Path, pr: PrMetadata, extra_revs: tuple[str, ...]
) -> bool:
    if not _has_commits(repo_dir, (pr.base_sha, pr.head_sha, *extra_revs)):
        return False
    try:
        merge_base(repo_dir, pr.base_sha, pr.head_sha)
    except InputError:
        return False
    return True


def _validate_fetch_rev(rev: str, label: str) -> str:
    if not rev or "\0" in rev or rev.startswith("-") or ":" in rev:
        raise InputError(f"invalid git {label}: {rev!r}")
    return rev


def _validate_remote_url(url: str) -> str:
    if not url or "\0" in url or url.startswith("-"):
        raise InputError(f"invalid git remote URL: {url!r}")
    return url


def _resolve_remote_refspecs(
    bare: Path, remote_url: str, extra_revs: tuple[str, ...]
) -> list[str]:
    specs: list[str] = []
    for rev in extra_revs:
        if _has_commits(bare, (rev,)):
            continue
        if COMMIT_HEX.fullmatch(rev):
            specs.append(rev)
            continue
        if rev.startswith("refs/"):
            specs.append(f"+{rev}:{rev}")
            continue
        proc = _run_remote_git(
            bare,
            "ls-remote",
            "--",
            remote_url,
            f"refs/heads/{rev}",
            f"refs/tags/{rev}",
        )
        if proc.returncode != 0:
            continue
        found_refs = {
            parts[1]
            for line in proc.stdout.decode("utf-8", "replace").splitlines()
            if len(parts := line.split("\t", 1)) == 2
        }
        if f"refs/heads/{rev}" in found_refs:
            specs.append(f"+refs/heads/{rev}:refs/heads/{rev}")
        elif f"refs/tags/{rev}" in found_refs:
            specs.append(f"+refs/tags/{rev}:refs/tags/{rev}")
    return specs


def _origin_url(repo_dir: Path) -> str | None:
    proc = run_git(repo_dir, "config", "--get", "remote.origin.url", check=False)
    if proc.returncode != 0:
        return None
    url = proc.stdout.decode("utf-8", "replace").strip()
    return url or None


def _is_partial_clone(repo: RepoInfo) -> bool:
    pack_dir = repo.common_dir / "objects" / "pack"
    if pack_dir.is_dir() and any(pack_dir.glob("*.promisor")):
        return True
    proc = run_git(
        repo.git_dir,
        "config",
        "--get-regexp",
        r"^(remote\..*\.promisor|extensions\.partialclone)$",
        check=False,
    )
    return proc.returncode == 0


class GhCliGitHubClient:
    """GitHubClient implementation backed by the local `gh` CLI and `git`."""

    def viewer_login(self) -> str | None:
        try:
            data = _run_gh_api("user")
        except InputError:
            return None
        login = data.get("login")
        return login.strip() if isinstance(login, str) and login.strip() else None

    def get_pr(self, ref: PrRef) -> PrMetadata:
        data = _run_gh_api(f"repos/{ref.repo_slug}/pulls/{ref.number}")
        base = data.get("base")
        head = data.get("head")
        if not isinstance(base, dict) or not isinstance(head, dict):
            raise InputError(
                f"GitHub PR response for {ref.repo_slug}#{ref.number} missing base/head"
            )
        base_sha = str(base.get("sha") or "")
        head_sha = str(head.get("sha") or "")
        if not base_sha or not head_sha:
            raise InputError(
                f"GitHub PR response for {ref.repo_slug}#{ref.number} missing commit SHAs"
            )
        base_repo = base.get("repo")
        raw_slug = base_repo.get("full_name") if isinstance(base_repo, dict) else None
        if raw_slug is not None:
            if not isinstance(raw_slug, str):
                raise InputError(
                    f"GitHub PR response for {ref.repo_slug}#{ref.number} has invalid base.repo.full_name"
                )
            try:
                repo_slug = parse_repo_slug(raw_slug)
            except ValueError as exc:
                raise InputError(
                    f"GitHub PR response for {ref.repo_slug}#{ref.number} has invalid base.repo.full_name: {exc}"
                ) from exc
        else:
            repo_slug = ref.repo_slug
        user = data.get("user")
        author = str(user.get("login") or "") if isinstance(user, dict) else ""
        merge_sha = data.get("merge_commit_sha")
        return PrMetadata(
            repo_slug=repo_slug,
            number=ref.number,
            url=str(
                data.get("html_url")
                or f"https://github.com/{repo_slug}/pull/{ref.number}"
            ),
            title=str(data.get("title") or ""),
            body=str(data.get("body") or ""),
            state=_parse_pr_state(data),
            base_sha=base_sha,
            head_sha=head_sha,
            base_ref=str(base.get("ref") or ""),
            head_ref=str(head.get("ref") or ""),
            author=author,
            merge_commit_sha=merge_sha if isinstance(merge_sha, str) else None,
        )

    def create_review_comment(
        self,
        ref: PrRef,
        *,
        commit_id: str,
        path: str,
        line: int,
        body: str,
        start_line: int | None = None,
    ) -> tuple[str, str]:
        payload: dict[str, Any] = {
            "body": body,
            "commit_id": commit_id,
            "path": path,
            "line": line,
            "side": "RIGHT",
        }
        if start_line is not None and start_line < line:
            payload["start_line"] = start_line
            payload["start_side"] = "RIGHT"
        try:
            data = _run_gh_api(
                f"repos/{ref.repo_slug}/pulls/{ref.number}/comments",
                method="POST",
                payload=payload,
            )
        except _GhApiError as exc:
            if _is_inline_unsupported_message(exc.detail):
                raise InlineCommentUnsupportedError(str(exc)) from exc
            raise
        return str(data.get("id") or ""), str(data.get("html_url") or "")

    def create_issue_comment(self, ref: PrRef, *, body: str) -> tuple[str, str]:
        data = _run_gh_api(
            f"repos/{ref.repo_slug}/issues/{ref.number}/comments",
            method="POST",
            payload={"body": body},
        )
        return str(data.get("id") or ""), str(data.get("html_url") or "")

    def create_issue(
        self,
        ref: PrRef,
        *,
        title: str,
        body: str,
        labels: tuple[str, ...] = (),
    ) -> tuple[str, str]:
        payload: dict[str, Any] = {"title": title, "body": body}
        if labels:
            payload["labels"] = list(labels)
        try:
            data = _run_gh_api(
                f"repos/{ref.repo_slug}/issues",
                method="POST",
                payload=payload,
            )
        except _GhApiError as exc:
            if labels and "422" in exc.detail and "label" in exc.detail.lower():
                data = _run_gh_api(
                    f"repos/{ref.repo_slug}/issues",
                    method="POST",
                    payload={"title": title, "body": body},
                )
            else:
                raise
        return str(data.get("number") or data.get("id") or ""), str(
            data.get("html_url") or ""
        )

    def ensure_pr_repo(
        self,
        pr: PrMetadata,
        *,
        dest_dir: Path,
        local_repo: Path | None = None,
        extra_revs: tuple[str, ...] = (),
    ) -> Path:
        _validate_fetch_rev(pr.base_sha, "base commit")
        _validate_fetch_rev(pr.head_sha, "head commit")
        for rev in extra_revs:
            _validate_fetch_rev(rev, "revision")

        matching_local: RepoInfo | None = None
        if local_repo is not None:
            info = discover_repo(local_repo)
            if _has_pr_history(info.git_dir, pr, extra_revs):
                return local_repo
            if infer_github_repo_slug(info.git_dir) == pr.repo_slug:
                matching_local = info

        bare = dest_dir / "pr-repo.git"
        bare.mkdir(parents=True, exist_ok=True)
        init_args = ["init", "--bare", "-q"]
        if matching_local is not None:
            init_args.append(f"--object-format={matching_local.object_format}")
        run_git(bare, *init_args)

        remote_url = _validate_remote_url(
            (
                _origin_url(matching_local.git_dir)
                if matching_local is not None
                else None
            )
            or f"https://github.com/{pr.repo_slug}.git"
        )

        if matching_local is not None:
            local_alt = matching_local.common_dir / "objects" / "info" / "alternates"
            if (
                matching_local.shallow is None
                and not local_alt.is_file()
                and not _is_partial_clone(matching_local)
            ):
                alt_file = bare / "objects" / "info" / "alternates"
                alt_file.parent.mkdir(parents=True, exist_ok=True)
                alt_file.write_text(
                    f"{matching_local.common_dir / 'objects'}\n",
                    encoding="utf-8",
                )
            run_git(
                bare,
                "fetch",
                "--no-tags",
                "--",
                str(matching_local.git_dir),
                "+refs/heads/*:refs/heads/*",
                "+refs/tags/*:refs/tags/*",
                check=False,
            )
            if _has_pr_history(bare, pr, extra_revs):
                return bare

        extra_specs = _resolve_remote_refspecs(bare, remote_url, extra_revs)
        fetch_targets: list[str] = [pr.base_sha, pr.head_sha, *extra_specs]
        proc = _run_remote_git(
            bare, "fetch", "--no-tags", "--", remote_url, *fetch_targets
        )
        if proc.returncode != 0 or not _has_pr_history(bare, pr, extra_revs):
            fallback_refs = [f"refs/pull/{pr.number}/head"]
            if (
                pr.base_ref
                and "\0" not in pr.base_ref
                and not pr.base_ref.startswith("-")
                and ":" not in pr.base_ref
            ):
                fallback_refs.append(
                    f"+refs/heads/{pr.base_ref}:refs/heads/{pr.base_ref}"
                )
            fallback_refs.extend(s for s in extra_specs if s not in fallback_refs)
            proc2 = _run_remote_git(
                bare, "fetch", "--no-tags", "--", remote_url, *fallback_refs
            )
            if not _has_pr_history(bare, pr, extra_revs):
                detail = (
                    proc2.stderr.decode("utf-8", "replace").strip()
                    or proc.stderr.decode("utf-8", "replace").strip()
                    or "unable to fetch PR commits"
                )
                raise InputError(
                    f"failed to fetch commits for {pr.repo_slug}#{pr.number}: {detail}"
                )
        return bare
