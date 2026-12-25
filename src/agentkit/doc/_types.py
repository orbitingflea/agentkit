"""Core types and exceptions for agentkit doc."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from agentkit.agent import RunnerKind

ENV_CONFIG = "AGENTKIT_DOC_CONFIG"
ENV_STATE_DIR = "AGENTKIT_DOC_STATE_DIR"
ORGANIZER_ENV_VAR = "AGENTKIT_MEMORY_ORGANIZER"

DEFAULT_PATROL_EFFORT = "high"
DEFAULT_PATROL_TIMEOUT_SECONDS = 1800.0
DEFAULT_MAX_CONTEXT_CHARS = 60_000

RESERVED_FILENAMES = frozenset({"index.md", "log.md"})


class DocError(Exception):
    """Base error for agentkit doc operations."""


class ConfigError(DocError):
    """Raised when agentkit doc configuration is missing or invalid."""


class StateError(DocError):
    """Raised when agentkit doc state cannot be read or written."""


class ValidationError(DocError):
    """Raised when an OKF document, folder path, or CLI argument is invalid."""


class GitError(DocError):
    """Raised when git repository inspection fails."""


@dataclass(frozen=True, slots=True)
class RepoConfig:
    """Configuration for one managed standalone OKF documentation repository."""

    name: str
    path: Path
    code_roots: tuple[Path, ...] = ()
    transcript_roots: tuple[Path, ...] = ()
    transcript_archives: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class PatrolConfig:
    """Runner configuration used by incremental and refresh patrols."""

    runner: RunnerKind
    model: str
    effort: str = DEFAULT_PATROL_EFFORT
    timeout_seconds: float = DEFAULT_PATROL_TIMEOUT_SECONDS


@dataclass(frozen=True, slots=True)
class DocConfig:
    """Parsed configuration loaded from config.toml."""

    repos: Mapping[str, RepoConfig]
    patrol: PatrolConfig | None = None
    config_path: Path | None = None


@dataclass(frozen=True, slots=True)
class RepoState:
    """Persisted checkpoint and folder visit timestamps for one repository."""

    checkpoint: str | None = None
    folder_visits: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class DocState:
    """Persisted state across all managed documentation repositories."""

    repos: Mapping[str, RepoState] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class CheckIssue:
    """One deterministic OKF v0.2 check failure."""

    file: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class RepoCheckResult:
    """OKF v0.2 check summary for one repository."""

    repo: str
    path: Path
    checked_files: int
    issues: tuple[CheckIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True, slots=True)
class CommitSummary:
    """One unconfirmed git commit above the recorded checkpoint."""

    sha: str
    subject: str


@dataclass(frozen=True, slots=True)
class RepoStatus:
    """Live git and patrol status for one managed repository."""

    repo: str
    path: Path
    head: str | None
    checkpoint: str | None
    unconfirmed_commits: tuple[CommitSummary, ...]
    dirty_files: tuple[str, ...]
    has_unconfirmed: bool
    checkpoint_missing: bool
    checkpoint_diverged: bool
    folders: tuple[str, ...]
    oldest_unvisited_folder: str | None
    oldest_unvisited_at: str | None


@dataclass(frozen=True, slots=True)
class PatrolRunResult:
    """Result of one incremental or refresh patrol execution or dry run."""

    repo: str
    mode: Literal["incremental", "refresh"]
    folder: str | None
    prompt: str
    invoked: bool
    ok: bool
    error_kind: str | None = None
    error_message: str = ""
    reply: str | None = None
