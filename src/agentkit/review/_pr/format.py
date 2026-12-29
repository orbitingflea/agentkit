"""Text of the PR attachment and of the issues that hold PR findings."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from agentkit._markdown import render
from agentkit.review import CODE_MOUNT
from agentkit.review._pr.models import PrMetadata

_MAX_ISSUE_TITLE_CHARS = 100


def _repo_location(location: str) -> str:
    return location.strip().removeprefix(f"{CODE_MOUNT.as_posix()}/").removeprefix("./")


def format_issue_title(location: str, problem: str) -> str:
    """Return the first sentence of a finding, after the name of its file."""
    first_line = " ".join(problem.strip().split("\n", 1)[0].split())
    title = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0].rstrip(".")
    file = PurePosixPath(_repo_location(location).split(":", 1)[0]).name
    if file and file.lower() not in title.lower():
        title = f"{file}: {title}"
    if len(title) <= _MAX_ISSUE_TITLE_CHARS:
        return title
    return f"{title[: _MAX_ISSUE_TITLE_CHARS - 3].rstrip()}..."


def format_issue_body(verdict: str, location: str, problem: str, pr_url: str) -> str:
    """Return the text of a finding with its severity, location and source PR."""
    return render(
        "review/issue",
        severity=verdict,
        location=_repo_location(location),
        url=pr_url,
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
