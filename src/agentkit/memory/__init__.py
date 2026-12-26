"""agentkit-memory: two-object v3 Markdown memory system for coding agents."""

import typing as _typing
from importlib import import_module as _import_module

from agentkit import __version__

if _typing.TYPE_CHECKING:
    from agentkit._source_hash import file_header_hash8
    from agentkit.agent import DEFAULT_TRANSCRIPT_ROOTS as DEFAULT_TRANSCRIPT_ROOTS
    from agentkit.memory._compactor import run_compactor
    from agentkit.memory._compactor_due import spawn_due_compactors
    from agentkit.memory._compactor_scheduler import next_unit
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
        MIN_DELIVERY_GRADE,
        CandidatePick,
        plan_delivery,
    )
    from agentkit.memory._drain import drain_all
    from agentkit.memory._extract import extract_session
    from agentkit.memory._git_commit import commit_v3_snapshot
    from agentkit.memory._hook_policy import (
        git_worktree_main_root,
        is_organizer_payload,
    )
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
    from agentkit.memory._ops import append_item, repair_routing
    from agentkit.memory._prompts import ORGANIZER_PROMPT_PREFIX
    from agentkit.memory._publish import FileOp, PublishRequest, publish
    from agentkit.memory._replay import plan_replay
    from agentkit.memory._routing import format_channel, load_routing
    from agentkit.memory._selector_snapshot import load_selector_snapshot
    from agentkit.memory._session import (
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
        load_receipts,
        mint_repo_source,
        parse_source_ref,
        resolve_source,
    )
    from agentkit.memory._spawn import nudge_organizer
    from agentkit.memory._stats import compute_stats, format_stats_text
    from agentkit.memory._store import (
        format_item,
        init_v3_pool,
        load_item,
        load_pool_items,
        parse_item_text,
        verify_v3_store,
    )
    from agentkit.memory._sync_git import sync_synced_pool
    from agentkit.memory._sync_merge import merge_v3_snapshots
    from agentkit.memory._types import (
        BUILT_IN_RUNNERS,
        CHANNEL_SLUG_RE,
        CHANNELS_DIRNAME,
        CONFLICTS_FILENAME,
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

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("agentkit._source_hash", ("file_header_hash8",)),
        ("agentkit.agent", ("DEFAULT_TRANSCRIPT_ROOTS",)),
        ("._compactor", ("run_compactor",)),
        ("._compactor_due", ("spawn_due_compactors",)),
        ("._compactor_scheduler", ("next_unit",)),
        (
            "._config",
            ("default_host_config_path", "load_host_config", "load_host_paths"),
        ),
        (
            "._conflicts",
            (
                "ConflictRecord",
                "PartnerSnapshot",
                "RedirectEntry",
                "canonical_conflict_pair",
                "format_conflicts_json",
                "format_redirects",
                "parse_conflicts_json",
                "parse_redirects_text",
                "resolve_redirect",
            ),
        ),
        ("._delivery", ("MIN_DELIVERY_GRADE", "CandidatePick", "plan_delivery")),
        ("._drain", ("drain_all",)),
        ("._extract", ("extract_session",)),
        ("._git_commit", ("commit_v3_snapshot",)),
        ("._hook_policy", ("git_worktree_main_root", "is_organizer_payload")),
        ("._hooks", ("handle_agentkit_hook_payload", "run_agentkit_hook_stdio")),
        (
            "._ids",
            (
                "decode_base32",
                "encode_base32",
                "item_sort_key",
                "mint_item_id",
                "pool_for_item_id",
                "validate_channel_slug",
                "validate_host_tag",
                "validate_item_id",
            ),
        ),
        ("._lint", ("lint_store",)),
        ("._ops", ("append_item", "repair_routing")),
        ("._prompts", ("ORGANIZER_PROMPT_PREFIX",)),
        ("._publish", ("FileOp", "PublishRequest", "publish")),
        ("._replay", ("plan_replay",)),
        ("._routing", ("format_channel", "load_routing")),
        ("._selector_snapshot", ("load_selector_snapshot",)),
        (
            "._session",
            ("list_catalog", "read_item", "read_item_detail", "show_source"),
        ),
        (
            "._session_lifecycle",
            ("check_read_freshness", "format_read_freshness", "replay_session"),
        ),
        (
            "._session_state",
            (
                "append_event",
                "default_state_dir",
                "format_read_cmd",
                "load_session_context",
            ),
        ),
        (
            "._source",
            (
                "RECEIPT_LOG_ENV_VAR",
                "load_receipts",
                "mint_repo_source",
                "parse_source_ref",
                "resolve_source",
            ),
        ),
        ("._spawn", ("nudge_organizer",)),
        ("._stats", ("compute_stats", "format_stats_text")),
        (
            "._store",
            (
                "format_item",
                "init_v3_pool",
                "load_item",
                "load_pool_items",
                "parse_item_text",
                "verify_v3_store",
            ),
        ),
        ("._sync_git", ("sync_synced_pool",)),
        ("._sync_merge", ("merge_v3_snapshots",)),
        (
            "._types",
            (
                "BUILT_IN_RUNNERS",
                "CHANNEL_SLUG_RE",
                "CHANNELS_DIRNAME",
                "CONFLICTS_FILENAME",
                "DEFAULT_NUDGE_LAUNCHES",
                "HOST_TAG_RE",
                "ITEM_ID_RE",
                "ITEMS_DIRNAME",
                "LOCAL_ITEM_ID_RE",
                "MAX_BODY_CHARS",
                "MAX_CHANNEL_LABEL_CHARS",
                "MAX_KEYWORDS_CHARS",
                "MAX_SUMMARY_CHARS",
                "ORGANIZER_ENV_VAR",
                "REDIRECTS_FILENAME",
                "STORE_TOML_FILENAME",
                "STORE_VERSION",
                "SYNCED_ITEM_ID_RE",
                "TMP_DIRNAME",
                "V3_DIRNAME",
                "AgentKitMemoryError",
                "CatalogEntry",
                "CatalogSnapshot",
                "CompactorConfig",
                "ConfigError",
                "ConflictError",
                "ExternalMutationError",
                "ExtractorConfig",
                "GateError",
                "HostConfig",
                "HostIdentity",
                "HostPaths",
                "Item",
                "LintIssue",
                "LintReport",
                "NudgeOutcome",
                "OrganizerRequest",
                "OrganizerResult",
                "Pool",
                "ReadFreshness",
                "RevisionMarker",
                "RunnerFn",
                "RunnerSpec",
                "SeatProfile",
                "SessionContext",
                "SourcesConfig",
                "StoreLayout",
                "ValidationError",
                "WriteLintConfig",
            ),
        ),
    )
    for name in names
}

__all__ = [
    "BUILT_IN_RUNNERS",
    "CHANNELS_DIRNAME",
    "CHANNEL_SLUG_RE",
    "CONFLICTS_FILENAME",
    "DEFAULT_NUDGE_LAUNCHES",
    "HOST_TAG_RE",
    "ITEMS_DIRNAME",
    "ITEM_ID_RE",
    "LOCAL_ITEM_ID_RE",
    "MAX_BODY_CHARS",
    "MAX_CHANNEL_LABEL_CHARS",
    "MAX_KEYWORDS_CHARS",
    "MAX_SUMMARY_CHARS",
    "MIN_DELIVERY_GRADE",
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
    "CompactorConfig",
    "ConfigError",
    "ConflictError",
    "ConflictRecord",
    "ExternalMutationError",
    "ExtractorConfig",
    "FileOp",
    "GateError",
    "HostConfig",
    "HostIdentity",
    "HostPaths",
    "Item",
    "LintIssue",
    "LintReport",
    "NudgeOutcome",
    "OrganizerRequest",
    "OrganizerResult",
    "PartnerSnapshot",
    "Pool",
    "PublishRequest",
    "ReadFreshness",
    "RedirectEntry",
    "RevisionMarker",
    "RunnerFn",
    "RunnerSpec",
    "SeatProfile",
    "SessionContext",
    "SourcesConfig",
    "StoreLayout",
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
    "extract_session",
    "file_header_hash8",
    "format_channel",
    "format_conflicts_json",
    "format_item",
    "format_read_cmd",
    "format_read_freshness",
    "format_redirects",
    "format_stats_text",
    "git_worktree_main_root",
    "handle_agentkit_hook_payload",
    "init_v3_pool",
    "is_organizer_payload",
    "item_sort_key",
    "lint_store",
    "list_catalog",
    "load_host_config",
    "load_host_paths",
    "load_item",
    "load_pool_items",
    "load_receipts",
    "load_routing",
    "load_selector_snapshot",
    "load_session_context",
    "merge_v3_snapshots",
    "mint_item_id",
    "mint_repo_source",
    "next_unit",
    "nudge_organizer",
    "parse_conflicts_json",
    "parse_item_text",
    "parse_redirects_text",
    "parse_source_ref",
    "plan_delivery",
    "plan_replay",
    "pool_for_item_id",
    "publish",
    "read_item",
    "read_item_detail",
    "repair_routing",
    "replay_session",
    "resolve_redirect",
    "resolve_source",
    "run_agentkit_hook_stdio",
    "run_compactor",
    "show_source",
    "spawn_due_compactors",
    "sync_synced_pool",
    "validate_channel_slug",
    "validate_host_tag",
    "validate_item_id",
    "verify_v3_store",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__, *_EXPORTS})
