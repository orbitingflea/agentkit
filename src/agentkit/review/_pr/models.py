"""Domain types, scrubbing, and JSON serialization for PR review."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Literal

from agentkit.agent import SecretScrubber
from agentkit.review import (
    Finding,
    JudgedFinding,
    StepFailure,
    Vote,
)

PrState = Literal["open", "merged", "closed"]


@dataclass(frozen=True, slots=True)
class PrRef:
    """Normalized GitHub pull request reference."""

    repo_slug: str
    number: int


@dataclass(frozen=True, slots=True)
class PrMetadata:
    """Pull request metadata fetched from GitHub."""

    repo_slug: str
    number: int
    url: str
    title: str
    body: str
    state: PrState
    base_sha: str
    head_sha: str
    base_ref: str
    head_ref: str
    author: str = ""


@dataclass(frozen=True, slots=True)
class PrReviewResult:
    """Outcome of a PR-first `agentkit review pr` run."""

    run_id: str
    command: str
    input_id: str
    status: Literal["ok", "partial", "failed"]
    pr: PrMetadata
    reviewed_base: str
    reviewed_head: str
    findings: tuple[JudgedFinding, ...]
    dropped: tuple[JudgedFinding, ...]
    issues: Mapping[str, str]
    issue_error: str | None = None
    issue_hint: str | None = None
    step_failures: tuple[StepFailure, ...] = ()
    call_ids: tuple[str, ...] = ()
    archive_error: str | None = None
    reminder: str | None = None


def scrub_pr_result(result: PrReviewResult, scrubber: SecretScrubber) -> PrReviewResult:
    """Apply SecretScrubber across every text field of a PrReviewResult."""
    scrub = scrubber.scrub_text

    def _scrub_finding(item: Finding) -> Finding:
        return replace(item, location=scrub(item.location), problem=scrub(item.problem))

    def _scrub_judged(jf: JudgedFinding) -> JudgedFinding:
        return replace(
            jf,
            finding=_scrub_finding(jf.finding),
            duplicates=tuple(_scrub_finding(d) for d in jf.duplicates),
            votes=tuple(Vote(v.seat, v.verdict, scrub(v.reason)) for v in jf.votes),
        )

    return replace(
        result,
        pr=replace(
            result.pr,
            title=scrub(result.pr.title),
            body=scrub(result.pr.body),
            url=scrub(result.pr.url),
            author=scrub(result.pr.author),
        ),
        findings=tuple(_scrub_judged(jf) for jf in result.findings),
        dropped=tuple(_scrub_judged(jf) for jf in result.dropped),
        issue_error=(None if result.issue_error is None else scrub(result.issue_error)),
        step_failures=tuple(
            StepFailure(f.stage, f.seat, scrub(f.error)) for f in result.step_failures
        ),
        archive_error=(
            None if result.archive_error is None else scrub(result.archive_error)
        ),
        reminder=None if result.reminder is None else scrub(result.reminder),
    )


def serialize_pr_outcome(result: PrReviewResult) -> dict[str, object]:
    """Serialize a PrReviewResult into the clean agent-facing JSON dictionary."""
    findings_out: list[dict[str, object]] = []
    for jf in result.findings:
        entry: dict[str, object] = {
            "id": jf.finding.id,
            "location": jf.finding.location,
            "problem": jf.finding.problem,
            "verdict": jf.verdict,
            "blocking": jf.blocking,
        }
        if jf.finding.id in result.issues:
            entry["issue"] = result.issues[jf.finding.id]
        findings_out.append(entry)

    out: dict[str, object] = {
        "run_id": result.run_id,
        "command": result.command,
        "input_id": result.input_id,
        "status": result.status,
        "pr": {
            "repo": result.pr.repo_slug,
            "number": result.pr.number,
            "url": result.pr.url,
            "state": result.pr.state,
            "base_sha": result.pr.base_sha,
            "head_sha": result.pr.head_sha,
            "reviewed_base": result.reviewed_base,
            "reviewed_head": result.reviewed_head,
        },
        "findings": findings_out,
        "dropped_count": len(result.dropped),
        "issue_error": result.issue_error,
        "step_failures": [asdict(s) for s in result.step_failures],
        "call_ids": list(result.call_ids),
        "archive_error": result.archive_error,
    }
    if result.issue_hint is not None:
        out["issue_hint"] = result.issue_hint
    if result.reminder is not None:
        out["reminder"] = result.reminder
    return out
