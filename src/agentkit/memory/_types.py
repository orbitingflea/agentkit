"""Shared v3 constants, enums, exceptions, and immutable data types."""

from __future__ import annotations

import enum
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, get_args

from agentkit.agent import SessionTarget

STORE_VERSION: int = 3
V3_DIRNAME: str = "v3"
STORE_TOML_FILENAME: str = "store.toml"
ITEMS_DIRNAME: str = "items"
CHANNELS_DIRNAME: str = "channels"
CONFLICTS_FILENAME: str = "conflicts.json"
REDIRECTS_FILENAME: str = "redirects.tsv"
TMP_DIRNAME: str = ".tmp"

MAX_KEYWORDS_CHARS: int = 150
MAX_SUMMARY_CHARS: int = 150
MAX_BODY_CHARS: int = 800
MAX_CHANNEL_LABEL_CHARS: int = 300

DEFAULT_DELTA_TOKENS_THRESHOLD: int = 30_000
DEFAULT_IDLE_FALLBACK_SECONDS: float = 600.0
DEFAULT_CHUNK_STEP_TOKENS: int = 30_000
DEFAULT_CHUNK_OVERLAP_TOKENS: int = 10_000
DEFAULT_EXTRACTOR_TIMEOUT_SECONDS: float = 300.0
DEFAULT_MAX_CONCURRENCY: int = 4
DEFAULT_WRITE_LINT_TIMEOUT_SECONDS: float = 15.0
DEFAULT_COMPACTOR_TIMEOUT_SECONDS: float = 1200.0
DEFAULT_BUFFER_HIGH: int = 20
DEFAULT_BUFFER_MAX_AGE_HOURS: float = 6.0
DEFAULT_BUFFER_BATCH_SIZE: int = 30
DEFAULT_DRAWER_SOFT_MIN: int = 10
DEFAULT_DRAWER_SOFT_MAX: int = 100
DEFAULT_PATROL_INTERVAL_HOURS: float = 4.0
DEFAULT_MIN_GAP_MINUTES: float = 10.0
DEFAULT_NUDGE_LAUNCHES: tuple[str, ...] = ("interactive-cli", "acp", "t3-thread")
DEFAULT_TRANSCRIPT_ROOTS: tuple[str, ...] = (
    "~/.claude/projects",
    "~/.codex/sessions",
    "~/.gemini/antigravity/brain/*/.system_generated/logs/transcript_full.jsonl",
    "~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
    "~/.agent-containers/*/claude/projects",
    "~/.agent-containers/*/codex/sessions",
    "~/.agent-containers/*/gemini/antigravity/brain/*/.system_generated/logs/transcript_full.jsonl",
    "~/.agent-containers/*/gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
)

ORGANIZER_ENV_VAR: str = "AGENTKIT_MEMORY_ORGANIZER"
_BuiltInRunner: TypeAlias = Literal["claude", "codex", "agy"]
BUILT_IN_RUNNERS: frozenset[str] = frozenset(get_args(_BuiltInRunner))

_CROCKFORD_ID_BODY: str = (
    r"(?=[0-9a-hjkmnp-tv-z]*[a-hjkmnp-tv-z])[0-9a-hjkmnp-tv-z]{11}"
)
HOST_TAG_RE: re.Pattern[str] = re.compile(
    r"^(?=[0-9a-hjkmnp-tv-z]*[a-hjkmnp-tv-z])[0-9a-hjkmnp-tv-z]{2}\Z"
)
SYNCED_ITEM_ID_RE: re.Pattern[str] = re.compile(rf"^s-{_CROCKFORD_ID_BODY}\Z")
LOCAL_ITEM_ID_RE: re.Pattern[str] = re.compile(rf"^l-{_CROCKFORD_ID_BODY}\Z")
ITEM_ID_RE: re.Pattern[str] = re.compile(rf"^[sl]-{_CROCKFORD_ID_BODY}\Z")
CHANNEL_SLUG_RE: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9-]{0,31}\Z")


class Pool(enum.StrEnum):
    """Storage pool for memory items (`synced` across hosts, `local` host-only)."""

    SYNCED = "synced"
    LOCAL = "local"


class AgentKitMemoryError(Exception):
    """Base error for invalid inputs, paths, or repository state."""


class ValidationError(AgentKitMemoryError):
    """Raised when an item file, identifier, routing index, or store violates schema rules."""


class ConfigError(AgentKitMemoryError):
    """Raised when host.toml is missing, unreadable, or invalid."""


class ConflictError(AgentKitMemoryError):
    """Raised when a transactional CAS precondition fails on read or write dependencies."""


class GateError(ValidationError):
    """Raised when post-op H1–H5 lint or the H7 state-diff conflict gate rejects a publish."""


class ExternalMutationError(AgentKitMemoryError):
    """Raised when a file changed externally to an unexpected third hash during tx apply."""


@dataclass(frozen=True, slots=True)
class StoreLayout:
    """Configured root directories for the synced and local v3 memory pools."""

    synced: Path | None = None
    local: Path | None = None

    @property
    def is_configured(self) -> bool:
        return self.synced is not None or self.local is not None

    def pool_root(self, pool: Pool) -> Path | None:
        return self.synced if pool is Pool.SYNCED else self.local

    def has_duplicate_roots(self) -> bool:
        return (
            self.synced is not None
            and self.local is not None
            and os.path.realpath(self.synced) == os.path.realpath(self.local)
        )

    def key(self) -> str:
        parts = [
            f"synced={os.path.realpath(self.synced) if self.synced is not None else ''}",
            f"local={os.path.realpath(self.local) if self.local is not None else ''}",
        ]
        return "\0".join(parts)


@dataclass(frozen=True, slots=True)
class RevisionMarker:
    """Hidden file-level freshness marker owned by tooling, never frontmatter."""

    mtime_ns: int
    size: int
    sha256: str


class _CatalogLineMixin:
    __slots__ = ()
    if TYPE_CHECKING:

        @property
        def keywords(self) -> str: ...

        @property
        def summary(self) -> str: ...

    @property
    def catalog_line(self) -> str:
        return f"{self.keywords} | {self.summary}"


@dataclass(frozen=True, slots=True)
class Item(_CatalogLineMixin):
    """One atomic non-code knowledge item parsed from `<pool>/v3/items/<id>.md`."""

    id: str
    pool: Pool
    keywords: str
    summary: str
    as_of: str
    recorded_at: str
    sources: tuple[str, ...]
    body: str
    path: Path
    revision: RevisionMarker


@dataclass(frozen=True, slots=True)
class CatalogEntry(_CatalogLineMixin):
    """Catalog summary entry for one live v3 item."""

    id: str
    pool: Pool
    keywords: str
    summary: str
    revision: RevisionMarker
    as_of: str = "unknown"


@dataclass(frozen=True, slots=True)
class CatalogSnapshot:
    """Flat catalog entries across pools plus non-fatal parse warnings."""

    entries: tuple[CatalogEntry, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReadFreshness:
    """One-shot stale, redirected, or deleted read notices for one agent session."""

    session: str
    updated_read: tuple[CatalogEntry, ...]
    deleted_read: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    redirected_read: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.updated_read or self.deleted_read or self.redirected_read)


@dataclass(frozen=True, slots=True)
class LintIssue:
    """One deterministic validation failure reported by `lint_store`."""

    file: str
    message: str


@dataclass(frozen=True, slots=True)
class LintReport:
    """Aggregate result of linting one or both v3 memory pools."""

    pools: tuple[Pool, ...]
    items_checked: int
    issues: tuple[LintIssue, ...]

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


@dataclass(frozen=True, slots=True)
class RunnerSpec:
    """Trusted custom Python runner declared in `host.toml`."""

    file: Path
    func: str


@dataclass(frozen=True, slots=True)
class SeatProfile:
    """One model seat mapped in `host.toml`."""

    name: str
    runner: str
    model: str
    effort: str = "high"


@dataclass(frozen=True, slots=True)
class HostIdentity:
    """Host identifier and 2-char Crockford base32 ID namespace tag."""

    id: str
    tag: str


@dataclass(frozen=True, slots=True)
class ExtractorConfig:
    """Sliding-window extractor policy loaded from `[extractor]` in `host.toml`."""

    profile: SeatProfile
    delta_tokens_threshold: int = DEFAULT_DELTA_TOKENS_THRESHOLD
    idle_fallback_seconds: float = DEFAULT_IDLE_FALLBACK_SECONDS
    chunk_step_tokens: int = DEFAULT_CHUNK_STEP_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    timeout_seconds: float = DEFAULT_EXTRACTOR_TIMEOUT_SECONDS
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY


@dataclass(frozen=True, slots=True)
class WriteLintConfig:
    """Single-card soft write-lint settings loaded from `[write_lint]`."""

    enabled: bool = True
    model_enabled: bool = False
    profile: SeatProfile | None = None
    timeout_seconds: float = DEFAULT_WRITE_LINT_TIMEOUT_SECONDS


@dataclass(frozen=True, slots=True)
class CompactorConfig:
    """Offline compactor scheduling settings loaded from `[compactor]`."""

    enabled: bool = False
    profile: SeatProfile | None = None
    timeout_seconds: float = DEFAULT_COMPACTOR_TIMEOUT_SECONDS
    buffer_high: int = DEFAULT_BUFFER_HIGH
    buffer_max_age_hours: float = DEFAULT_BUFFER_MAX_AGE_HOURS
    buffer_batch_size: int = DEFAULT_BUFFER_BATCH_SIZE
    drawer_soft_min: int = DEFAULT_DRAWER_SOFT_MIN
    drawer_soft_max: int = DEFAULT_DRAWER_SOFT_MAX
    patrol_interval_hours: float = DEFAULT_PATROL_INTERVAL_HOURS
    min_gap_minutes: float = DEFAULT_MIN_GAP_MINUTES


@dataclass(frozen=True, slots=True)
class SourcesConfig:
    """Anchored source resolution roots loaded from `[sources]`."""

    transcript_roots: tuple[Path, ...] = ()
    repo_root: Path | None = None


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Ephemeral session metadata saved for freshness checks, replay, and nudges."""

    injected: tuple[str, ...] = ()
    target: SessionTarget | None = None
    read: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HostPaths:
    """Pool paths, source roots, and hook settings from `host.toml`."""

    layout: StoreLayout
    state_dir: Path
    nudge_on_stop: bool = True
    launches: tuple[str, ...] = DEFAULT_NUDGE_LAUNCHES
    sources: SourcesConfig = SourcesConfig()


@dataclass(frozen=True, slots=True)
class HostConfig:
    """Machine-level v3 configuration loaded from `~/.config/agentkit-memory/host.toml`."""

    host: HostIdentity
    paths: HostPaths
    extractor: ExtractorConfig
    write_lint: WriteLintConfig
    compactor: CompactorConfig
    custom_runners: Mapping[str, RunnerSpec]


@dataclass(frozen=True, slots=True)
class OrganizerMcpServer:
    """Stdio MCP server configuration exposed to one organizer run."""

    name: str
    command: tuple[str, ...]
    tool_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OrganizerRequest:
    """Single-attempt runner input passed to built-in or custom runners."""

    seat: SeatProfile
    stage_dir: Path
    prompt: str
    timeout_seconds: float
    session: str | None = None
    mcp_server: OrganizerMcpServer | None = None
    prompt_caching: bool = True


@dataclass(frozen=True, slots=True)
class OrganizerResult:
    """Single-attempt result returned by a built-in or custom runner."""

    reply: str | None = None
    error_kind: str | None = None
    error_message: str = ""
    secrets: tuple[str, ...] = ()
    retry_after_s: float | None = None


RunnerFn: TypeAlias = Callable[[OrganizerRequest], OrganizerResult]


@dataclass(frozen=True, slots=True)
class NudgeOutcome:
    """Outcome of a non-blocking `nudge_organizer` wake-up request."""

    status: Literal["spawned", "queued"]
    session: str | None = None
    pid: int | None = None
