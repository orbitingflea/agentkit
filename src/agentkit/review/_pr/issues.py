"""File PR findings in the issue tracker."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from agentkit._issue_tracker import (
    IssueError,
    IssueNotFoundError,
    IssueTracker,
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
from agentkit.review._store import read_filed_issues, record_filed_issues
from agentkit.review._workflow.run import read_pr_review


def _existing_issue_id(
    tracker: IssueTracker, issue_id: str | None, pr: PrMetadata
) -> str | None:
    if issue_id is None:
        return None
    try:
        known = tracker.get(issue_id)
    except IssueNotFoundError:
        return None
    if known.repo == pr.repo_slug.lower() and pr.url in known.body:
        return known.id
    return None


def file_findings(
    pr: PrMetadata,
    findings: Iterable[JudgedFinding],
    scrubber: SecretScrubber,
    tracker: IssueTracker | None = None,
    *,
    known_issues: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], str | None]:
    """Return the issue ID for each filed finding, and the error that stopped filing."""
    items = list(findings)
    if not items:
        return {}, None
    issues: dict[str, str] = {}
    known = known_issues or {}
    try:
        active = open_tracker() if tracker is None else tracker
        for judged in items:
            if (
                existing_id := _existing_issue_id(
                    active, known.get(judged.finding.id), pr
                )
            ) is not None:
                issues[judged.finding.id] = existing_id
                continue
            location = scrubber.scrub_text(judged.finding.location)
            problem = scrubber.scrub_text(judged.finding.problem)
            issue = active.create(
                repo=pr.repo_slug,
                title=format_issue_title(location, problem),
                body=format_issue_body(judged.verdict, location, problem, pr.url),
                labels=(judged.verdict,),
            )
            issues[judged.finding.id] = issue.id
    except (IssueError, OSError) as exc:
        return issues, str(exc)
    return issues, None


def file_run_findings(
    pr: PrMetadata,
    findings: Iterable[JudgedFinding],
    scrubber: SecretScrubber,
    *,
    runs_database: Path | None,
    run_id: str,
    tracker: IssueTracker | None = None,
) -> tuple[dict[str, str], str | None]:
    """File findings and record their issue IDs on the saved review run."""
    known: dict[str, str] = {}
    if tracker is None and runs_database is not None:
        with contextlib.suppress(OSError, RuntimeError, ValueError, sqlite3.Error):
            known = read_filed_issues(runs_database, run_id)
    issues, error = file_findings(pr, findings, scrubber, tracker, known_issues=known)
    if tracker is None and runs_database is not None and issues:
        with contextlib.suppress(OSError, RuntimeError, ValueError, sqlite3.Error):
            record_filed_issues(runs_database, run_id, issues)
    return issues, error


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
    return file_run_findings(
        pr,
        [findings[name] for name in dict.fromkeys(finding_ids)],
        initial_scrubber(host.harnesses),
        runs_database=host.runs_database,
        run_id=run_id,
    )


def format_issue_hint(run_id: str, *, host_config: Path | None = None) -> str:
    """Return how to file the findings of an open pull request once it is merged."""
    host = "" if host_config is None else f" --host {shell_quote(str(host_config))}"
    return render("review/cli#issue_hint", run_id=run_id, host=host)
