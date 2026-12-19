"""Domain types, errors, scrubbing, and JSON serialization for PR review and publishing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

from agentkit.agent import SecretScrubber

from agentkit.review import (
    AgentKitReviewError,
    Finding,
    JudgedFinding,
    StepFailure,
    Vote,
)
from agentkit.review._store import PublicationKind

PrState = Literal["open", "merged", "closed"]
PublishItemStatus = Literal[
    "published",
    "skipped_duplicate",
    "blocked_privacy",
    "failed",
    "not_published",
]
PublishSummaryStatus = Literal[
    "published",
    "partial",
    "blocked",
    "failed",
    "nothing_to_publish",
    "skipped_external",
    "skipped_denied",
    "skipped_closed",
    "skipped_stale",
    "skipped_review_incomplete",
]


class InlineCommentUnsupportedError(AgentKitReviewError):
    """Raised when GitHub rejects an inline PR comment target (e.g. HTTP 422)."""


class PrivacyGateBlockedError(AgentKitReviewError):
    """Raised when the privacy gate blocks a GitHub write."""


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
    merge_commit_sha: str | None = None


@dataclass(frozen=True, slots=True)
class PublishedItem:
    """Publication outcome for one kept finding."""

    finding_id: str
    status: PublishItemStatus
    kind: PublicationKind = "none"
    url: str | None = None
    redacted: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class PrPublishSummary:
    """Overall deterministic publishing outcome for a PR review run."""

    eligible: bool
    policy_reason: str
    pr_state: PrState
    status: PublishSummaryStatus
    published_count: int = 0
    skipped_duplicate_count: int = 0
    blocked_privacy_count: int = 0
    failed_count: int = 0
    message: str = ""


@dataclass(frozen=True, slots=True)
class PrReviewResult:
    """Outcome of a PR-first `agentkit review pr` run including publication status."""

    run_id: str
    command: str
    input_id: str
    status: Literal["ok", "partial", "failed"]
    pr: PrMetadata
    reviewed_base: str
    reviewed_head: str
    findings: tuple[JudgedFinding, ...]
    dropped: tuple[JudgedFinding, ...]
    publications: Mapping[str, PublishedItem] = field(
        default_factory=lambda: MappingProxyType({})
    )
    publish: PrPublishSummary = field(
        default_factory=lambda: PrPublishSummary(
            eligible=False,
            policy_reason="external_repo",
            pr_state="open",
            status="skipped_external",
        )
    )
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

    scrubbed_pubs = {
        fid: replace(
            pub,
            url=None if pub.url is None else scrub(pub.url),
            reason=scrub(pub.reason),
        )
        for fid, pub in result.publications.items()
    }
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
        publications=MappingProxyType(scrubbed_pubs),
        publish=replace(result.publish, message=scrub(result.publish.message)),
        step_failures=tuple(
            StepFailure(f.stage, f.seat, scrub(f.error)) for f in result.step_failures
        ),
        archive_error=(
            None if result.archive_error is None else scrub(result.archive_error)
        ),
        reminder=None if result.reminder is None else scrub(result.reminder),
    )


def _serialize_published_item(item: PublishedItem) -> dict[str, object]:
    out: dict[str, object] = {
        "status": item.status,
        "kind": item.kind,
        "url": item.url,
        "redacted": item.redacted,
    }
    if item.reason:
        out["reason"] = item.reason
    return out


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
        pub = result.publications.get(jf.finding.id)
        if pub is not None:
            entry["publish"] = _serialize_published_item(pub)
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
        "publish": {
            "eligible": result.publish.eligible,
            "policy_reason": result.publish.policy_reason,
            "pr_state": result.publish.pr_state,
            "status": result.publish.status,
            "published_count": result.publish.published_count,
            "skipped_duplicate_count": result.publish.skipped_duplicate_count,
            "blocked_privacy_count": result.publish.blocked_privacy_count,
            "failed_count": result.publish.failed_count,
            "message": result.publish.message,
        },
        "step_failures": [
            {"stage": s.stage, "seat": s.seat, "error": s.error}
            for s in result.step_failures
        ],
        "call_ids": list(result.call_ids),
        "archive_error": result.archive_error,
    }
    if result.reminder is not None:
        out["reminder"] = result.reminder
    return out
