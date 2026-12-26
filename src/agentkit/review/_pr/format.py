"""Diff hunk parsing, inline line targeting, clean public wording, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from agentkit._markdown import render
from agentkit.review import ATTACHMENTS_ROOT, CODE_MOUNT
from agentkit.review._pr.models import (
    PrMetadata,
    PrPublishSummary,
    PublishedItem,
    PublishSummaryStatus,
)
from agentkit.review._store import PublicationKind

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_LOCATION_LINE_RE = re.compile(r"^(.*?):(\d+)(?:-(\d+))?(?::\d+)?$")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_ISSUE_TITLE_CHARS = 100


def _unquote_git_path(raw: str) -> str:
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        inner = raw[1:-1]
        out = bytearray()
        idx = 0
        escapes = {
            "a": 7,
            "b": 8,
            "f": 12,
            "n": 10,
            "r": 13,
            "t": 9,
            "v": 11,
            "\\": 92,
            '"': 34,
        }
        while idx < len(inner):
            ch = inner[idx]
            if ch == "\\" and idx + 1 < len(inner):
                nxt = inner[idx + 1]
                if nxt in escapes:
                    out.append(escapes[nxt])
                    idx += 2
                    continue
                if idx + 3 < len(inner) and all(
                    c in "01234567" for c in inner[idx + 1 : idx + 4]
                ):
                    out.append(int(inner[idx + 1 : idx + 4], 8))
                    idx += 4
                    continue
            out.extend(ch.encode("utf-8"))
            idx += 1
        return out.decode("utf-8", "replace")
    return raw


def parse_diff_right_lines(diff_text: str) -> dict[str, tuple[frozenset[int], ...]]:
    """Return per-file tuples of RIGHT-side line-number sets for each unified diff hunk."""
    by_file: dict[str, list[set[int]]] = {}
    current_file: str | None = None
    current_hunk: set[int] = set()
    cur_new_line = 0
    rem_old = 0
    rem_new = 0

    for line in diff_text.split("\n"):
        raw_line = line.removesuffix("\r")
        if rem_old > 0 or rem_new > 0:
            if raw_line.startswith("+"):
                current_hunk.add(cur_new_line)
                cur_new_line += 1
                rem_new = max(0, rem_new - 1)
                continue
            if raw_line.startswith(" "):
                current_hunk.add(cur_new_line)
                cur_new_line += 1
                rem_old = max(0, rem_old - 1)
                rem_new = max(0, rem_new - 1)
                continue
            if raw_line.startswith("-"):
                rem_old = max(0, rem_old - 1)
                continue
            if raw_line.startswith("\\"):
                continue
            rem_old = rem_new = 0
        if raw_line.startswith("diff --git "):
            current_file = None
            rem_old = rem_new = 0
            continue
        if raw_line.startswith("+++ "):
            target = raw_line[4:].split("\t", 1)[0]
            if target == "/dev/null":
                current_file = None
                continue
            unquoted = _unquote_git_path(target).removeprefix("b/")
            current_file = PurePosixPath(unquoted).as_posix()
            continue
        if current_file is None:
            continue
        match = _HUNK_HEADER_RE.match(raw_line)
        if match is not None:
            rem_old = 1 if match.group(2) is None else int(match.group(2))
            cur_new_line = int(match.group(3))
            rem_new = 1 if match.group(4) is None else int(match.group(4))
            if rem_new > 0:
                current_hunk = set()
                by_file.setdefault(current_file, []).append(current_hunk)

    return {
        path: tuple(frozenset(h) for h in hunks if h)
        for path, hunks in by_file.items()
        if any(h for h in hunks)
    }


def normalize_repo_location(location: str) -> str:
    """Normalize a finding location string by stripping /code/ or ./ prefixes."""
    loc = location.strip()
    code_prefix = f"{CODE_MOUNT.as_posix()}/"
    if loc.startswith(code_prefix):
        loc = loc[len(code_prefix) :]
    elif loc.startswith("./"):
        loc = loc[2:]
    return loc


def parse_finding_location(location: str) -> tuple[str, int, int | None] | None:
    """Parse '<path>:<line>' or '<path>:<start>-<end>' into (path, line, start_line)."""
    raw = location.strip()
    att_prefix = f"{ATTACHMENTS_ROOT.as_posix()}/"
    if not raw or raw.startswith(att_prefix) or raw == ATTACHMENTS_ROOT.as_posix():
        return None
    norm = normalize_repo_location(raw).lstrip("/")
    match = _LOCATION_LINE_RE.match(norm)
    if match is None:
        return None
    raw_path = match.group(1).strip()
    if not raw_path:
        return None
    path_obj = PurePosixPath(raw_path)
    if path_obj.is_absolute() or ".." in path_obj.parts:
        return None
    posix_path = path_obj.as_posix()
    if posix_path in {"", "."}:
        return None
    first = int(match.group(2))
    second = int(match.group(3)) if match.group(3) is not None else first
    if first < 1 or second < 1:
        return None
    if second < first:
        first, second = second, first
    start_line = first if first < second else None
    return posix_path, second, start_line


def resolve_inline_target(
    location: str,
    diff_hunks: Mapping[str, Sequence[frozenset[int]]],
) -> tuple[str, int, int | None] | None:
    """Return (path, line, start_line) if location lands on a commentable RIGHT-side diff line."""
    parsed = parse_finding_location(location)
    if parsed is None:
        return None
    path, line, start_line = parsed
    hunks = diff_hunks.get(path)
    if not hunks:
        return None
    for hunk in hunks:
        if line in hunk:
            if start_line is not None and start_line in hunk:
                return path, line, start_line
            return path, line, None
    return None


def finding_fingerprint(location: str, problem: str) -> str:
    """Return a deterministic SHA-256 fingerprint for idempotent PR finding publishing."""
    norm_loc = normalize_repo_location(location)
    norm_prob = _WHITESPACE_RE.sub(" ", problem).strip()
    payload = json.dumps(
        {"location": norm_loc, "problem": norm_prob.casefold()},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    h = hashlib.sha256(b"agentkit-review-pr-finding/1\n")
    h.update(payload)
    return h.hexdigest()


def format_verdict_label(verdict: str) -> str:
    """Format a verdict identifier into clean public prose (e.g. 'Pre-existing')."""
    cleaned = verdict.strip().replace("_", "-").replace(" ", "-")
    if not cleaned:
        return "Issue"
    return cleaned[0].upper() + cleaned[1:]


def format_inline_comment(verdict: str, problem: str) -> str:
    """Format a clean public inline PR review comment with no internal tool metadata."""
    return render(
        "review/comment#inline",
        label=format_verdict_label(verdict),
        problem=problem.strip(),
    )


def format_pr_comment(verdict: str, location: str, problem: str) -> str:
    """Format a clean public fallback PR comment including the normalized location."""
    label = format_verdict_label(verdict)
    loc = normalize_repo_location(location)
    if loc:
        return render(
            "review/comment#located", label=label, location=loc, problem=problem.strip()
        )
    return render("review/comment#inline", label=label, problem=problem.strip())


def format_issue_title(location: str, problem: str) -> str:
    """Derive a concise, clean GitHub issue title from a finding."""
    first_line = problem.strip().splitlines()[0] if problem.strip() else ""
    collapsed = _WHITESPACE_RE.sub(" ", first_line).strip()
    sentence = re.split(r"(?<=[.!?])\s+", collapsed, maxsplit=1)[0].rstrip(".")
    base = sentence or collapsed or "Code issue"
    parsed = parse_finding_location(location)
    loc_label = PurePosixPath(parsed[0]).name if parsed is not None else ""
    if loc_label and loc_label.lower() not in base.lower():
        candidate = f"{loc_label}: {base}"
    else:
        candidate = base
    if len(candidate) <= _MAX_ISSUE_TITLE_CHARS:
        return candidate
    cut = candidate[: _MAX_ISSUE_TITLE_CHARS - 3].rstrip()
    return f"{cut}..."


def format_issue_body(verdict: str, location: str, problem: str, pr_number: int) -> str:
    """Format a clean public GitHub issue body linked to the source PR."""
    loc = normalize_repo_location(location)
    return render(
        "review/issue",
        severity=format_verdict_label(verdict),
        location=render("review/issue#location", location=loc) + "\n" if loc else "",
        number=pr_number,
        problem=problem.strip(),
    )


def format_pr_attachment(pr: PrMetadata) -> str:
    """Render pull request metadata as a reference attachment for code review."""
    body = pr.body.strip()
    return (
        render(
            "review/attachment",
            number=pr.number,
            title=pr.title,
            repo=pr.repo_slug,
            url=pr.url,
            base=pr.base_ref,
            base_sha=pr.base_sha,
            head=pr.head_ref,
            head_sha=pr.head_sha,
            author=(
                "\n" + render("review/attachment#author", author=pr.author)
                if pr.author
                else ""
            ),
            description=(
                "\n\n" + render("review/attachment#description", body=body)
                if body
                else ""
            ),
        )
        + "\n"
    )


@dataclass(frozen=True, slots=True)
class PublishCandidate:
    """Rendered PR comment or GitHub issue candidate ready for privacy checks and posting."""

    kind: PublicationKind
    title: str
    body: str
    inline_target: tuple[str, int, int | None] | None
    privacy_payload: str


def render_candidate(
    pr_state: str,
    pr_number: int,
    verdict: str,
    location: str,
    problem: str,
    diff_hunks: Mapping[str, Sequence[frozenset[int]]],
    *,
    force_fallback: bool = False,
) -> PublishCandidate:
    """Render one finding as an inline PR comment, PR fallback comment, or GitHub issue."""
    if pr_state == "open":
        inline = None if force_fallback else resolve_inline_target(location, diff_hunks)
        if inline is not None:
            body = format_inline_comment(verdict, problem)
            return PublishCandidate("review_comment", "", body, inline, body)
        body = format_pr_comment(verdict, location, problem)
        return PublishCandidate("issue_comment", "", body, None, body)
    title = format_issue_title(location, problem)
    body = format_issue_body(verdict, location, problem, pr_number)
    raw_verdict = verdict.strip()
    label_line = f"Labels: {raw_verdict}\n" if raw_verdict else ""
    return PublishCandidate(
        "issue", title, body, None, f"Title: {title}\n{label_line}\n{body}"
    )


def summarize_publish(
    live_pr: PrMetadata,
    policy_reason: str,
    items: Sequence[PublishedItem],
    *,
    recorded_locally: bool,
) -> PrPublishSummary:
    """Aggregate per-finding publication outcomes into one PR publish summary."""
    pub_n = sum(1 for i in items if i.status == "published")
    dup_n = sum(1 for i in items if i.status == "skipped_duplicate")
    blk_n = sum(1 for i in items if i.status == "blocked_privacy")
    fail_n = sum(1 for i in items if i.status == "failed")
    total = len(items)
    pr_tag = f"{live_pr.repo_slug}#{live_pr.number}"
    noun = "PR comments" if live_pr.state == "open" else "GitHub issues"
    local_note = " and recorded locally" if recorded_locally else ""

    if blk_n == 0 and fail_n == 0:
        if pub_n > 0:
            status: PublishSummaryStatus = "published"
            extra = f" ({dup_n} already published)" if dup_n else ""
            msg = f"Published {pub_n} finding(s) as {noun} on {pr_tag}{extra}."
        else:
            status = "nothing_to_publish"
            msg = f"All {dup_n} finding(s) were already published for {pr_tag}; nothing new posted."
    elif pub_n > 0 or dup_n > 0:
        status = "partial"
        parts = [f"Published {pub_n} of {total} finding(s) as {noun} on {pr_tag}"]
        if dup_n:
            parts.append(f"{dup_n} already published")
        if blk_n:
            parts.append(f"{blk_n} blocked by privacy policy{local_note}")
        if fail_n:
            parts.append(f"{fail_n} failed to post")
        msg = "; ".join(parts) + "."
    elif blk_n > 0 and fail_n == 0:
        status = "blocked"
        msg = f"Blocked {blk_n} finding(s) for {pr_tag} by privacy policy{local_note}."
    else:
        status = "failed"
        parts = []
        if fail_n:
            parts.append(f"{fail_n} failed to post")
        if blk_n:
            parts.append(f"{blk_n} blocked by privacy policy{local_note}")
        msg = f"Could not publish findings for {pr_tag}: " + "; ".join(parts) + "."

    return PrPublishSummary(
        eligible=True,
        policy_reason=policy_reason,
        pr_state=live_pr.state,
        status=status,
        published_count=pub_n,
        skipped_duplicate_count=dup_n,
        blocked_privacy_count=blk_n,
        failed_count=fail_n,
        message=msg,
    )
