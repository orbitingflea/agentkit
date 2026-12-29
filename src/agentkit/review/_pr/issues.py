"""File PR findings in the issue tracker."""

from __future__ import annotations

from collections.abc import Iterable

from agentkit._issue_tracker import IssueError, IssueTracker, open_tracker
from agentkit.agent import SecretScrubber
from agentkit.review import JudgedFinding
from agentkit.review._pr.format import format_issue_body, format_issue_title
from agentkit.review._pr.models import PrMetadata


def file_findings(
    pr: PrMetadata,
    findings: Iterable[JudgedFinding],
    scrubber: SecretScrubber,
    tracker: IssueTracker | None = None,
) -> tuple[dict[str, str], str | None]:
    """Return the issue ID for each filed finding, and the error that stopped filing."""
    issues: dict[str, str] = {}
    try:
        tracker = tracker or open_tracker()
        for judged in findings:
            location = scrubber.scrub_text(judged.finding.location)
            problem = scrubber.scrub_text(judged.finding.problem)
            issue = tracker.create(
                repo=pr.repo_slug,
                title=format_issue_title(location, problem),
                body=format_issue_body(judged.verdict, location, problem, pr.url),
                labels=(judged.verdict,),
            )
            issues[judged.finding.id] = issue.id
    except (IssueError, OSError) as exc:
        return issues, str(exc)
    return issues, None
