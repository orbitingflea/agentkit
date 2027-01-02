"""Headless launcher (sandbox and host sessions), shared SQLite call ledger, and core types for agentkit."""

import typing as _typing
from importlib import import_module as _import_module

from agentkit import __version__

if _typing.TYPE_CHECKING:
    from agentkit.agent._errors import (
        AgentKitAgentError,
        ConfigError,
        LedgerError,
        SessionViewError,
        SubscriptionError,
    )
    from agentkit.agent._file_lock import remove_lock_file, try_lock_file
    from agentkit.agent._launch import run
    from agentkit.agent._limits import (
        check_input_limit,
        estimate_input_tokens,
        resolve_max_input_tokens,
    )
    from agentkit.agent._mounts import (
        DEFAULT_SANDBOX_CWD,
        build_mounts_map,
        validate_mounts,
    )
    from agentkit.agent._platform import find_program
    from agentkit.agent._rounds import (
        RoundBatch,
        RoundOutcome,
        round_covers,
        settle_round,
    )
    from agentkit.agent._sandbox import auth_file_secrets
    from agentkit.agent._scrub import SecretScrubber
    from agentkit.agent._session import Session
    from agentkit.agent._session_export import (
        excerpt_exported_session,
        export_t3_trace,
    )
    from agentkit.agent._session_stream import (
        SessionTarget,
        parse_session_target,
        prepare_hook_batch,
        resolve_hook_batch_target,
        resolve_session_source_excerpt,
    )
    from agentkit.agent._session_stream_file import (
        FileSessionTarget,
        open_transcript_file,
    )
    from agentkit.agent._session_stream_t3 import T3SessionTarget
    from agentkit.agent._session_stream_types import (
        DEFAULT_TAIL_MAX_ITEMS,
        FileSessionCursor,
        ResolvedSessionExcerpt,
        SessionCursor,
        SessionStreamBatch,
        SessionStreamEvent,
        SessionStreamTail,
        SessionTargetStatus,
        T3SessionCursor,
        parse_session_cursor,
    )
    from agentkit.agent._store import (
        DEFAULT_LEDGER,
        default_ledger_path,
        list_calls,
        prune_transcripts,
        read_call,
        save_call,
    )
    from agentkit.agent._sub_restore import run_restoration
    from agentkit.agent._sub_scope import (
        SubscriptionScope,
        SubscriptionScopeKind,
        resolve_subscription_scope,
    )
    from agentkit.agent._sub_store import (
        SubscriptionState,
        read_subscriptions,
        subscribe,
        unsubscribe,
    )
    from agentkit.agent._transcripts import (
        DEFAULT_TRANSCRIPT_ROOTS,
        default_transcript_roots,
        iter_native_transcripts,
    )
    from agentkit.agent._types import (
        BUILT_IN_RUNNERS,
        FULL_TOOLS,
        LAUNCH_LANES,
        AllowlistTools,
        CallRecord,
        CallResult,
        CallStatus,
        CustomRunner,
        ErrorKind,
        FullTools,
        HostWorkspace,
        LaunchConfig,
        LaunchLane,
        McpServer,
        OneShotRequest,
        RunnerFn,
        RunnerKind,
        RunnerResult,
        SandboxWorkspace,
        TokenUsage,
        Tools,
        ToolsKind,
        Workspace,
        WorkspaceKind,
    )
    from agentkit.agent._view import read_session_view
    from agentkit.agent._view_archive_dir import KNOWN_PROVIDERS
    from agentkit.agent._view_archive_t3 import decode_t3_archive_view, read_t3_archive
    from agentkit.agent._view_decode import (
        decode_transcript_bytes,
        estimate_event_work_tokens,
        filter_session_events,
    )
    from agentkit.agent._view_logical import (
        LogicalRunnerInfo,
        LogicalSessionInfo,
        PhysicalSessionRef,
    )
    from agentkit.agent._view_logical_sources import list_session_runners
    from agentkit.agent._view_render import (
        render_logical_session_info,
        render_session_view,
    )
    from agentkit.agent._view_snapshot import (
        decode_jsonl_session_view,
        decode_t3_session_view,
    )
    from agentkit.agent._view_types import (
        SESSION_VIEWS,
        SessionEvent,
        SessionEventKind,
        SessionSourceKind,
        SessionView,
        SessionViewKind,
    )

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        (
            "._errors",
            (
                "AgentKitAgentError",
                "ConfigError",
                "LedgerError",
                "SessionViewError",
                "SubscriptionError",
            ),
        ),
        ("._file_lock", ("remove_lock_file", "try_lock_file")),
        ("._launch", ("run",)),
        (
            "._limits",
            (
                "check_input_limit",
                "estimate_input_tokens",
                "resolve_max_input_tokens",
            ),
        ),
        (
            "._mounts",
            ("DEFAULT_SANDBOX_CWD", "build_mounts_map", "validate_mounts"),
        ),
        ("._platform", ("find_program",)),
        (
            "._rounds",
            ("RoundBatch", "RoundOutcome", "round_covers", "settle_round"),
        ),
        ("._sandbox", ("auth_file_secrets",)),
        ("._scrub", ("SecretScrubber",)),
        ("._session", ("Session",)),
        (
            "._session_export",
            ("excerpt_exported_session", "export_t3_trace"),
        ),
        (
            "._session_stream",
            (
                "SessionTarget",
                "parse_session_target",
                "prepare_hook_batch",
                "resolve_hook_batch_target",
                "resolve_session_source_excerpt",
            ),
        ),
        (
            "._session_stream_file",
            ("FileSessionTarget", "open_transcript_file"),
        ),
        ("._session_stream_t3", ("T3SessionTarget",)),
        (
            "._session_stream_types",
            (
                "DEFAULT_TAIL_MAX_ITEMS",
                "FileSessionCursor",
                "ResolvedSessionExcerpt",
                "SessionCursor",
                "SessionStreamBatch",
                "SessionStreamEvent",
                "SessionStreamTail",
                "SessionTargetStatus",
                "T3SessionCursor",
                "parse_session_cursor",
            ),
        ),
        (
            "._store",
            (
                "DEFAULT_LEDGER",
                "default_ledger_path",
                "list_calls",
                "prune_transcripts",
                "read_call",
                "save_call",
            ),
        ),
        ("._sub_restore", ("run_restoration",)),
        (
            "._sub_scope",
            (
                "SubscriptionScope",
                "SubscriptionScopeKind",
                "resolve_subscription_scope",
            ),
        ),
        (
            "._sub_store",
            ("SubscriptionState", "read_subscriptions", "subscribe", "unsubscribe"),
        ),
        (
            "._transcripts",
            (
                "DEFAULT_TRANSCRIPT_ROOTS",
                "default_transcript_roots",
                "iter_native_transcripts",
            ),
        ),
        (
            "._types",
            (
                "BUILT_IN_RUNNERS",
                "FULL_TOOLS",
                "LAUNCH_LANES",
                "AllowlistTools",
                "CallRecord",
                "CallResult",
                "CallStatus",
                "CustomRunner",
                "ErrorKind",
                "FullTools",
                "HostWorkspace",
                "LaunchConfig",
                "LaunchLane",
                "McpServer",
                "OneShotRequest",
                "RunnerFn",
                "RunnerKind",
                "RunnerResult",
                "SandboxWorkspace",
                "TokenUsage",
                "Tools",
                "ToolsKind",
                "Workspace",
                "WorkspaceKind",
            ),
        ),
        ("._view", ("read_session_view",)),
        ("._view_archive_dir", ("KNOWN_PROVIDERS",)),
        ("._view_archive_t3", ("decode_t3_archive_view", "read_t3_archive")),
        (
            "._view_decode",
            (
                "decode_transcript_bytes",
                "estimate_event_work_tokens",
                "filter_session_events",
            ),
        ),
        (
            "._view_logical",
            (
                "LogicalRunnerInfo",
                "LogicalSessionInfo",
                "PhysicalSessionRef",
            ),
        ),
        ("._view_logical_sources", ("list_session_runners",)),
        ("._view_render", ("render_logical_session_info", "render_session_view")),
        (
            "._view_snapshot",
            ("decode_jsonl_session_view", "decode_t3_session_view"),
        ),
        (
            "._view_types",
            (
                "SESSION_VIEWS",
                "SessionEvent",
                "SessionEventKind",
                "SessionSourceKind",
                "SessionView",
                "SessionViewKind",
            ),
        ),
    )
    for name in names
}

__all__ = [
    "BUILT_IN_RUNNERS",
    "DEFAULT_LEDGER",
    "DEFAULT_SANDBOX_CWD",
    "DEFAULT_TAIL_MAX_ITEMS",
    "DEFAULT_TRANSCRIPT_ROOTS",
    "FULL_TOOLS",
    "KNOWN_PROVIDERS",
    "LAUNCH_LANES",
    "SESSION_VIEWS",
    "AgentKitAgentError",
    "AllowlistTools",
    "CallRecord",
    "CallResult",
    "CallStatus",
    "ConfigError",
    "CustomRunner",
    "ErrorKind",
    "FileSessionCursor",
    "FileSessionTarget",
    "FullTools",
    "HostWorkspace",
    "LaunchConfig",
    "LaunchLane",
    "LedgerError",
    "LogicalRunnerInfo",
    "LogicalSessionInfo",
    "McpServer",
    "OneShotRequest",
    "PhysicalSessionRef",
    "ResolvedSessionExcerpt",
    "RoundBatch",
    "RoundOutcome",
    "RunnerFn",
    "RunnerKind",
    "RunnerResult",
    "SandboxWorkspace",
    "SecretScrubber",
    "Session",
    "SessionCursor",
    "SessionEvent",
    "SessionEventKind",
    "SessionSourceKind",
    "SessionStreamBatch",
    "SessionStreamEvent",
    "SessionStreamTail",
    "SessionTarget",
    "SessionTargetStatus",
    "SessionView",
    "SessionViewError",
    "SessionViewKind",
    "SubscriptionError",
    "SubscriptionScope",
    "SubscriptionScopeKind",
    "SubscriptionState",
    "T3SessionCursor",
    "T3SessionTarget",
    "TokenUsage",
    "Tools",
    "ToolsKind",
    "Workspace",
    "WorkspaceKind",
    "__version__",
    "auth_file_secrets",
    "build_mounts_map",
    "check_input_limit",
    "decode_jsonl_session_view",
    "decode_t3_archive_view",
    "decode_t3_session_view",
    "decode_transcript_bytes",
    "default_ledger_path",
    "default_transcript_roots",
    "estimate_event_work_tokens",
    "estimate_input_tokens",
    "excerpt_exported_session",
    "export_t3_trace",
    "filter_session_events",
    "find_program",
    "iter_native_transcripts",
    "list_calls",
    "list_session_runners",
    "open_transcript_file",
    "parse_session_cursor",
    "parse_session_target",
    "prepare_hook_batch",
    "prune_transcripts",
    "read_call",
    "read_session_view",
    "read_subscriptions",
    "read_t3_archive",
    "remove_lock_file",
    "render_logical_session_info",
    "render_session_view",
    "resolve_hook_batch_target",
    "resolve_max_input_tokens",
    "resolve_session_source_excerpt",
    "resolve_subscription_scope",
    "round_covers",
    "run",
    "run_restoration",
    "save_call",
    "settle_round",
    "subscribe",
    "try_lock_file",
    "unsubscribe",
    "validate_mounts",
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
        return sorted({*globals(), *__all__})
