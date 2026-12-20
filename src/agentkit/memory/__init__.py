"""agentkit-memory: two-object v3 Markdown memory system for coding agents."""

from __future__ import annotations

import agentkit
from agentkit.memory._types import (
    BUILT_IN_RUNNERS,
    CHANNEL_SLUG_RE,
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_NUDGE_LAUNCHES,
    HOST_TAG_RE,
    ITEM_ID_RE,
    ITEMS_DIRNAME,
    LOCAL_ITEM_ID_RE,
    MAX_BODY_CHARS,
    MAX_CHANNEL_LABEL_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    ORGANIZER_ENV_VAR,
    REDIRECTS_FILENAME,
    STORE_TOML_FILENAME,
    STORE_VERSION,
    SYNCED_ITEM_ID_RE,
    TMP_DIRNAME,
    V3_DIRNAME,
    AgentKitMemoryError,
    CatalogEntry,
    CatalogSnapshot,
    CompactorConfig,
    ConfigError,
    ConflictError,
    ExternalMutationError,
    ExtractorConfig,
    GateError,
    HostConfig,
    HostIdentity,
    HostPaths,
    Item,
    LintIssue,
    LintReport,
    NudgeOutcome,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    ReadFreshness,
    RevisionMarker,
    RunnerFn,
    RunnerSpec,
    SeatProfile,
    SessionContext,
    SourcesConfig,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
)
from agentkit.memory._types import (
    DEFAULT_DELTA_TOKENS_THRESHOLD as DEFAULT_DELTA_TOKENS_THRESHOLD,
)
from agentkit.memory._types import (
    DEFAULT_DRAWER_SOFT_MAX as DEFAULT_DRAWER_SOFT_MAX,
)
from agentkit.memory._types import (
    DEFAULT_DRAWER_SOFT_MIN as DEFAULT_DRAWER_SOFT_MIN,
)
from agentkit.memory._types import (
    DEFAULT_IDLE_FALLBACK_SECONDS as DEFAULT_IDLE_FALLBACK_SECONDS,
)
from agentkit.memory._types import (
    DEFAULT_TRANSCRIPT_ROOTS as DEFAULT_TRANSCRIPT_ROOTS,
)
from agentkit.memory._types import (
    _BuiltInRunner as _BuiltInRunner,
)

__version__ = agentkit.__version__

from agentkit._source_hash import (
    excerpt_digest,
    file_header_hash8,
    full_excerpt_sha256,
    normalize_excerpt,
)
from agentkit.memory._compactor import (
    CompactorMode,
    CompactorOutcome,
    run_compactor,
)
from agentkit.memory._compactor_due import spawn_due_compactors
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    next_unit,
)
from agentkit.memory._config import (
    default_host_config_path,
    load_host_config,
    load_host_paths,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    PartnerSnapshot,
    RedirectEntry,
    canonical_conflict_pair,
    format_conflicts_json,
    format_redirects,
    parse_conflicts_json,
    parse_redirects_text,
    resolve_redirect,
)
from agentkit.memory._delivery import (
    DEFAULT_RESURFACE_AFTER_ROUNDS,
    CandidatePick,
    DeliveredItemMeta,
    DeliveryPlan,
    plan_delivery,
)
from agentkit.memory._drain import drain_all
from agentkit.memory._extract import ExtractOutcome, extract_session
from agentkit.memory._git_commit import (
    GitCommitResult,
    commit_v3_snapshot,
    ensure_local_pool_git_repo,
)
from agentkit.memory._hook_policy import git_worktree_main_root, is_organizer_payload
from agentkit.memory._hooks import (
    handle_agentkit_hook_payload,
    run_agentkit_hook_stdio,
)
from agentkit.memory._ids import (
    decode_base32,
    encode_base32,
    item_sort_key,
    mint_item_id,
    pool_for_item_id,
    validate_channel_slug,
    validate_host_tag,
    validate_item_id,
)
from agentkit.memory._lint import lint_store
from agentkit.memory._ops import RepairOutcome, append_item, repair_routing
from agentkit.memory._overflow import (
    OverflowBatch,
    format_overflow_batch,
    load_overflow_batch,
    save_overflow_batch,
)
from agentkit.memory._prompts import ORGANIZER_PROMPT_PREFIX
from agentkit.memory._publish import (
    FileOp,
    PublishRequest,
    PublishResult,
    publish,
)
from agentkit.memory._replay import ReplayPlan, plan_replay
from agentkit.memory._routing import (
    Channel,
    MergedChannel,
    PoolRouting,
    RoutingSnapshot,
    format_channel,
    load_routing,
    parse_channel_text,
)
from agentkit.memory._runners import load_custom_runner
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    SnapshotItem,
    load_selector_snapshot,
)
from agentkit.memory._session import (
    ReadResult,
    list_catalog,
    read_item,
    read_item_detail,
    show_source,
)
from agentkit.memory._session_lifecycle import (
    check_read_freshness,
    format_read_freshness,
    replay_session,
)
from agentkit.memory._session_state import (
    append_event,
    default_state_dir,
    format_read_cmd,
    load_session_context,
)
from agentkit.memory._source import (
    RECEIPT_LOG_ENV_VAR,
    ResolvedSource,
    SourceReceipt,
    SourceRef,
    load_receipts,
    mint_repo_source,
    parse_source_ref,
    resolve_source,
)
from agentkit.memory._spawn import nudge_organizer
from agentkit.memory._stats import compute_stats, format_stats_text
from agentkit.memory._stats_signals import ChannelSignal
from agentkit.memory._store import (
    format_item,
    init_v3_pool,
    load_item,
    load_pool_items,
    parse_item_text,
    pool_items_dir,
    verify_v3_store,
)
from agentkit.memory._sync_git import SyncMergeResult, sync_synced_pool
from agentkit.memory._sync_merge import (
    StructuralMergeResult,
    merge_v3_snapshots,
)

__all__ = [
    "BUILT_IN_RUNNERS",
    "CHANNELS_DIRNAME",
    "CHANNEL_SLUG_RE",
    "CONFLICTS_FILENAME",
    "DEFAULT_MAX_CONCURRENCY",
    "DEFAULT_NUDGE_LAUNCHES",
    "DEFAULT_RESURFACE_AFTER_ROUNDS",
    "HOST_TAG_RE",
    "ITEMS_DIRNAME",
    "ITEM_ID_RE",
    "LOCAL_ITEM_ID_RE",
    "MAX_BODY_CHARS",
    "MAX_CHANNEL_LABEL_CHARS",
    "MAX_KEYWORDS_CHARS",
    "MAX_SUMMARY_CHARS",
    "ORGANIZER_ENV_VAR",
    "ORGANIZER_PROMPT_PREFIX",
    "RECEIPT_LOG_ENV_VAR",
    "REDIRECTS_FILENAME",
    "STORE_TOML_FILENAME",
    "STORE_VERSION",
    "SYNCED_ITEM_ID_RE",
    "TMP_DIRNAME",
    "V3_DIRNAME",
    "AgentKitMemoryError",
    "CandidatePick",
    "CatalogEntry",
    "CatalogSnapshot",
    "Channel",
    "ChannelSignal",
    "CompactorConfig",
    "CompactorMode",
    "CompactorOutcome",
    "CompactorState",
    "CompactorUnit",
    "ConfigError",
    "ConflictError",
    "ConflictGroupSpec",
    "ConflictRecord",
    "DeliveredItemMeta",
    "DeliveryPlan",
    "ExternalMutationError",
    "ExtractOutcome",
    "ExtractorConfig",
    "FileOp",
    "GateError",
    "GitCommitResult",
    "HostConfig",
    "HostIdentity",
    "HostPaths",
    "Item",
    "LintIssue",
    "LintReport",
    "MergedChannel",
    "NudgeOutcome",
    "OrganizerRequest",
    "OrganizerResult",
    "OverflowBatch",
    "PartnerSnapshot",
    "Pool",
    "PoolRouting",
    "PublishRequest",
    "PublishResult",
    "ReadFreshness",
    "ReadResult",
    "RedirectEntry",
    "RepairOutcome",
    "ReplayPlan",
    "ResolvedSource",
    "RevisionMarker",
    "RoutingSnapshot",
    "RunnerFn",
    "RunnerSpec",
    "SeatProfile",
    "SelectorSnapshot",
    "SessionContext",
    "SnapshotItem",
    "SourceReceipt",
    "SourceRef",
    "SourcesConfig",
    "StoreLayout",
    "StructuralMergeResult",
    "SyncMergeResult",
    "ValidationError",
    "WriteLintConfig",
    "__version__",
    "append_event",
    "append_item",
    "canonical_conflict_pair",
    "check_read_freshness",
    "commit_v3_snapshot",
    "compute_stats",
    "decode_base32",
    "default_host_config_path",
    "default_state_dir",
    "drain_all",
    "encode_base32",
    "ensure_local_pool_git_repo",
    "excerpt_digest",
    "extract_session",
    "file_header_hash8",
    "format_channel",
    "format_conflicts_json",
    "format_item",
    "format_overflow_batch",
    "format_read_cmd",
    "format_read_freshness",
    "format_redirects",
    "format_stats_text",
    "full_excerpt_sha256",
    "git_worktree_main_root",
    "handle_agentkit_hook_payload",
    "init_v3_pool",
    "is_organizer_payload",
    "item_sort_key",
    "lint_store",
    "list_catalog",
    "load_custom_runner",
    "load_host_config",
    "load_host_paths",
    "load_item",
    "load_overflow_batch",
    "load_pool_items",
    "load_receipts",
    "load_routing",
    "load_selector_snapshot",
    "load_session_context",
    "merge_v3_snapshots",
    "mint_item_id",
    "mint_repo_source",
    "next_unit",
    "normalize_excerpt",
    "nudge_organizer",
    "parse_channel_text",
    "parse_conflicts_json",
    "parse_item_text",
    "parse_redirects_text",
    "parse_source_ref",
    "plan_delivery",
    "plan_replay",
    "pool_for_item_id",
    "pool_items_dir",
    "publish",
    "read_item",
    "read_item_detail",
    "repair_routing",
    "replay_session",
    "resolve_redirect",
    "resolve_source",
    "run_agentkit_hook_stdio",
    "run_compactor",
    "save_overflow_batch",
    "show_source",
    "spawn_due_compactors",
    "sync_synced_pool",
    "validate_channel_slug",
    "validate_host_tag",
    "validate_item_id",
    "verify_v3_store",
]
