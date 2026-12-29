"""File PR findings in the issue tracker."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from agentkit._issue_tracker import (
    IssueError,
    IssueTracker,
    normalize_body,
    open_tracker,
)
from agentkit._markdown import render
from agentkit.agent import SecretScrubber
from agentkit.modules import enabled as enabled_modules
from agentkit.review import ConfigError, InputError, JudgedFinding, RefusalError
from agentkit.review._config import load_host_config
from agentkit.review._pr.format import format_issue_body, format_issue_title
from agentkit.review._pr.github import (
    GhCliGitHubClient,
    GitHubClient,
    parse_pr_ref,
)
from agentkit.review._pr.models import PrMetadata
from agentkit.review._runner import initial_scrubber
from agentkit.review._shell import shell_quote
from agentkit.review._workflow.run import read_pr_review


def file_findings(
    pr: PrMetadata,
    findings: Iterable[JudgedFinding],
    scrubber: SecretScrubber,
    tracker: IssueTracker | None = None,
) -> tuple[dict[str, str], str | None]:
    """Return the issue ID for each filed finding, and the error that stopped filing."""
    items = list(findings)
    if not items:
        return {}, None
    issues: dict[str, str] = {}
    try:
        active = open_tracker() if tracker is None else tracker
        by_body: dict[str, str] = {}
        for known in active.find(repo=pr.repo_slug, state=None):
            by_body.setdefault(known.body, known.id)
        for judged in items:
            location = scrubber.scrub_text(judged.finding.location)
            problem = scrubber.scrub_text(judged.finding.problem)
            body = normalize_body(
                format_issue_body(judged.verdict, location, problem, pr.url)
            )
            if (existing_id := by_body.get(body)) is not None:
                issues[judged.finding.id] = existing_id
                continue
            issue = active.create(
                repo=pr.repo_slug,
                title=format_issue_title(location, problem),
                body=body,
                labels=(judged.verdict,),
            )
            by_body[issue.body] = issue.id
            issues[judged.finding.id] = issue.id
    except (IssueError, OSError) as exc:
        return issues, str(exc)
    return issues, None


def file_saved_findings(
    run_id: str,
    finding_ids: Sequence[str],
    *,
    host_config: Path | None = None,
    github_client: GitHubClient | None = None,
) -> tuple[dict[str, str], str | None]:
    """File the chosen findings of a saved review of a pull request that is now merged."""
    try:
        active_modules = enabled_modules(Path.home())
    except (OSError, TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    if "issue" not in active_modules:
        raise RefusalError("issue module is disabled")
    host = load_host_config(host_config)
    saved = (
        None
        if host.runs_database is None
        else read_pr_review(host.runs_database, run_id)
    )
    if saved is None or saved.pull_request is None:
        raise InputError(
            f"no complete saved pull request review has the run ID {run_id!r}"
        )
    findings = {judged.finding.id: judged for judged in saved.findings}
    if unknown := [name for name in finding_ids if name not in findings]:
        raise InputError(
            f"review {run_id} has no finding {', '.join(unknown)}; "
            f"it has {', '.join(findings) or 'none'}"
        )
    github = GhCliGitHubClient() if github_client is None else github_client
    pr = github.get_pr(parse_pr_ref(saved.pull_request))
    if pr.state != "merged":
        raise InputError(
            f"{pr.url} is {pr.state}; findings are filed once it is merged"
        )
    return file_findings(
        pr,
        [findings[name] for name in dict.fromkeys(finding_ids)],
        initial_scrubber(host.harnesses),
    )


def format_issue_hint(run_id: str, *, host_config: Path | None = None) -> str:
    """Return how to file the findings of an open pull request once it is merged."""
    host = "" if host_config is None else f" --host {shell_quote(str(host_config))}"
    return render("review/cli#issue_hint", run_id=run_id, host=host)
