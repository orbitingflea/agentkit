"""PR-first review entry and deterministic GitHub auto-publisher."""

from __future__ import annotations

from agentkit.review._pr.format import (
    finding_fingerprint,
    format_inline_comment,
    format_issue_body,
    format_issue_title,
    format_pr_attachment,
    format_pr_comment,
    parse_diff_right_lines,
    parse_finding_location,
    resolve_inline_target,
)
from agentkit.review._pr.github import GhCliGitHubClient, GitHubClient, parse_pr_ref
from agentkit.review._pr.models import (
    InlineCommentUnsupportedError,
    PrivacyGateBlockedError,
    PrMetadata,
    PrPublishSummary,
    PrRef,
    PrReviewResult,
    PrState,
    PublishedItem,
    PublishItemStatus,
    PublishSummaryStatus,
    scrub_pr_result,
    serialize_pr_outcome,
)
from agentkit.review._pr.redact import PRIVACY_REDACTION_PROMPT, redact_finding
from agentkit.review._pr.run import execute_pr_review

__all__ = [
    "PRIVACY_REDACTION_PROMPT",
    "GhCliGitHubClient",
    "GitHubClient",
    "InlineCommentUnsupportedError",
    "PrMetadata",
    "PrPublishSummary",
    "PrRef",
    "PrReviewResult",
    "PrState",
    "PrivacyGateBlockedError",
    "PublishItemStatus",
    "PublishSummaryStatus",
    "PublishedItem",
    "execute_pr_review",
    "finding_fingerprint",
    "format_inline_comment",
    "format_issue_body",
    "format_issue_title",
    "format_pr_attachment",
    "format_pr_comment",
    "parse_diff_right_lines",
    "parse_finding_location",
    "parse_pr_ref",
    "redact_finding",
    "resolve_inline_target",
    "scrub_pr_result",
    "serialize_pr_outcome",
]
