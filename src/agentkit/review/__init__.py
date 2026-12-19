"""Public API and shared domain types for agentkit-review."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from agentkit.review._pr.github import GitHubClient
    from agentkit.review._pr.models import PrRef, PrReviewResult

CODE_MOUNT: PurePosixPath = PurePosixPath("/code")
ATTACHMENTS_ROOT: PurePosixPath = PurePosixPath("/attachments")
MAX_PROMPT_BYTES: int = 102_400
DEFAULT_PROJECT_FILE: str = "agentkit.review.toml"
BUILT_IN_RUNNERS: frozenset[str] = frozenset({"claude", "codex", "agy"})

ErrorKind: TypeAlias = Literal[
    "setup_failed",
    "sandbox_failed",
    "timed_out",
    "memory_limit",
    "input_too_large",
    "quota_exhausted",
    "model_busy",
    "cli_exit_nonzero",
    "cli_reported_error",
    "invalid_output",
    "empty_reply",
    "runner_error",
]
WorkflowKind: TypeAlias = Literal["find-dedupe-vote", "classify"]
LoaderKind: TypeAlias = Literal["git", "files"]


@dataclass(frozen=True, slots=True)
class Attachment:
    """One attachment (host path or inline UTF-8 text) and whether Rules inspect it."""

    content: Path | str
    inspect: bool = False


AttachmentInput: TypeAlias = Path | str | Attachment


class AgentKitReviewError(Exception):
    """Base error raised for refusals, bad inputs, or configuration problems."""


class ConfigError(AgentKitReviewError):
    """Raised when host.toml or agentkit.review.toml is missing or invalid."""


class InputError(AgentKitReviewError):
    """Raised when git history, target path, or attachment loading fails."""


class RefusalError(AgentKitReviewError):
    """Raised when a safety boundary check or missing/reserved workflow rejects a run."""


@dataclass(frozen=True, slots=True)
class GitTarget:
    """Git repository review target for the commit range base..head."""

    repo: Path
    base: str
    head: str
    project_file: PurePosixPath = field(
        default_factory=lambda: PurePosixPath(DEFAULT_PROJECT_FILE)
    )
    config_ref: str | None = None


@dataclass(frozen=True, slots=True)
class PathTarget:
    """Plain file or directory target outside git."""

    path: Path
    project_file: Path | None = None


ReviewTarget: TypeAlias = GitTarget | PathTarget


@dataclass(frozen=True, slots=True)
class RunnerSpec:
    """Trusted custom Python runner declared in host.toml."""

    file: Path
    func: str


@dataclass(frozen=True, slots=True)
class SeatProfile:
    """One model seat mapped in host.toml."""

    name: str
    runner: str
    model: str
    effort: str = "high"


@dataclass(frozen=True, slots=True)
class SeatRequest:
    """Single-attempt input passed to built-in and custom runners."""

    call_id: str
    attempt: int
    seat: SeatProfile
    mounts: Mapping[PurePosixPath, Path]
    cwd: PurePosixPath
    prompt: str
    timeout_seconds: float
    memory_limit_mb: int
    scratch_dir: Path


@dataclass(frozen=True, slots=True)
class SeatResult:
    """Single-attempt result returned by a runner."""

    reply: str | None = None
    error_kind: ErrorKind | None = None
    error_message: str = ""
    transcript: bytes = b""
    secrets: tuple[str, ...] = ()
    duration_ms: int = 0


RunnerFn: TypeAlias = Callable[[SeatRequest], SeatResult]


@dataclass(frozen=True, slots=True)
class ConfigFileDigest:
    """One config or rule file recorded in the run archive."""

    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class Finding:
    """One candidate issue produced by a finder seat."""

    id: str
    location: str
    problem: str


@dataclass(frozen=True, slots=True)
class Vote:
    """One voter's verdict on a single kept finding."""

    seat: str
    verdict: str
    reason: str


@dataclass(frozen=True, slots=True)
class JudgedFinding:
    """Deduplicated finding with every voter's ballot and final verdict."""

    finding: Finding
    duplicates: tuple[Finding, ...]
    votes: tuple[Vote, ...]
    verdict: str
    blocking: bool


@dataclass(frozen=True, slots=True)
class StepFailure:
    """Recorded failure of a single seat step."""

    stage: str
    seat: str
    error: str


@dataclass(frozen=True, slots=True)
class ReviewResult:
    """Outcome of a code-review (find-dedupe-vote) run."""

    run_id: str
    command: str
    input_id: str
    status: Literal["ok", "partial", "failed"]
    findings: tuple[JudgedFinding, ...]
    dropped: tuple[JudgedFinding, ...]
    step_failures: tuple[StepFailure, ...]
    call_ids: tuple[str, ...]
    archive_error: str | None = None
    reminder: str | None = None


@dataclass(frozen=True, slots=True)
class ClassifyResult:
    """Outcome of a classify, privacy-check, or privacy-recheck run."""

    run_id: str
    command: str
    input_id: str
    status: Literal["ok", "partial", "failed"]
    choice: str | None
    reason: str
    ballots: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    step_failures: tuple[StepFailure, ...] = ()
    call_ids: tuple[str, ...] = ()
    archive_error: str | None = None
    verdict_id: str | None = None
    verdict_stage: Literal["fast", "recheck"] | None = None
    recheck_hint: str | None = None
    reminder: str | None = None


RunResult: TypeAlias = ReviewResult | ClassifyResult


def review(
    target: ReviewTarget,
    *,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
) -> ReviewResult:
    """Run the configured [code_review] find-dedupe-vote workflow."""
    from agentkit.review._workflow import execute_review

    return execute_review(
        target,
        host_config=host_config,
        attachments=attachments or {},
        runner_override=runner_override,
        config_file=config_file,
    )


def classify(
    name: str,
    target: ReviewTarget,
    *,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
) -> ClassifyResult:
    """Run a named [classifiers.<name>] workflow from agentkit.review.toml or host.toml."""
    from agentkit.review._workflow import execute_classify

    return execute_classify(
        name,
        target,
        host_config=host_config,
        attachments=attachments or {},
        runner_override=runner_override,
        config_file=config_file,
    )


def privacy_check(
    target: ReviewTarget,
    *,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    repo_slug: str | None = None,
) -> ClassifyResult:
    """Run the host-owned privacy-check classifier (never overridden by repos)."""
    from agentkit.review._workflow import execute_privacy_check

    return execute_privacy_check(
        target,
        host_config=host_config,
        attachments=attachments or {},
        runner_override=runner_override,
        repo_slug=repo_slug,
    )


def privacy_recheck(
    target: ReviewTarget | None = None,
    *,
    verdict_id: str | None = None,
    repo_slug: str | None = None,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
) -> ClassifyResult:
    """Re-judge a fast-blocked privacy-check payload once using stronger recheck seats."""
    from agentkit.review._workflow import execute_privacy_recheck

    return execute_privacy_recheck(
        target,
        verdict_id=verdict_id,
        repo_slug=repo_slug,
        host_config=host_config,
        attachments=attachments or {},
        runner_override=runner_override,
    )


def pr_review(
    pr: str | PrRef,
    *,
    since: str | None = None,
    repo: Path | None = None,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
    project_file: PurePosixPath | None = None,
    config_ref: str | None = None,
    github_client: GitHubClient | None = None,
) -> PrReviewResult:
    """Review a GitHub pull request and deterministically publish findings when eligible."""
    from agentkit.review._pr import execute_pr_review

    return execute_pr_review(
        pr,
        since=since,
        repo=repo,
        host_config=host_config,
        attachments=attachments or {},
        runner_override=runner_override,
        config_file=config_file,
        project_file=project_file,
        config_ref=config_ref,
        github_client=github_client,
    )


def attachment_mount(name: str) -> PurePosixPath:
    """Validate an attachment name and return its virtual /attachments/<name> path."""
    from agentkit.review._workspace import validate_attachment_name

    return validate_attachment_name(name)


def build_mounts_map(
    entries: Sequence[tuple[PurePosixPath, Path]],
) -> Mapping[PurePosixPath, Path]:
    """Build and validate a non-overlapping absolute mount mapping."""
    from agentkit.review._runner import build_mounts_map as _build_mounts_map

    return _build_mounts_map(entries)


__all__ = [
    "ATTACHMENTS_ROOT",
    "BUILT_IN_RUNNERS",
    "CODE_MOUNT",
    "DEFAULT_PROJECT_FILE",
    "MAX_PROMPT_BYTES",
    "AgentKitReviewError",
    "Attachment",
    "AttachmentInput",
    "ClassifyResult",
    "ConfigError",
    "ConfigFileDigest",
    "ErrorKind",
    "Finding",
    "GitTarget",
    "InputError",
    "JudgedFinding",
    "LoaderKind",
    "PathTarget",
    "RefusalError",
    "ReviewResult",
    "ReviewTarget",
    "RunResult",
    "RunnerFn",
    "RunnerSpec",
    "SeatProfile",
    "SeatRequest",
    "SeatResult",
    "StepFailure",
    "Vote",
    "WorkflowKind",
    "attachment_mount",
    "build_mounts_map",
    "classify",
    "pr_review",
    "privacy_check",
    "privacy_recheck",
    "review",
]
