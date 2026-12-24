"""Headless launcher (sandbox and host sessions), shared SQLite call ledger, and core types for agentkit."""

from agentkit import __version__
from agentkit._stream_limits import DEFAULT_TAIL_MAX_ITEMS
from agentkit.agent._errors import (
    AgentKitAgentError,
    ConfigError,
    LedgerError,
    SessionViewError,
    SubscriptionError,
)
from agentkit.agent._launch import Session, run
from agentkit.agent._limits import (
    check_input_limit,
    estimate_input_tokens,
    resolve_max_input_tokens,
)
from agentkit.agent._mounts import (
    DEFAULT_SANDBOX_CWD,
    RESERVED_MOUNT_ROOTS,
    build_mounts_map,
    validate_mounts,
)
from agentkit.agent._rounds import (
    RoundBatch,
    RoundOutcome,
    round_covers,
    settle_round,
)
from agentkit.agent._sandbox import auth_file_secrets
from agentkit.agent._scrub import SecretScrubber
from agentkit.agent._session_export import (
    excerpt_exported_session,
    export_t3_trace,
)
from agentkit.agent._session_stream import (
    SessionTarget,
    parse_session_target,
    prepare_hook_batch,
    resolve_hook_batch_target,
    resolve_hook_session_target,
    resolve_session_source_excerpt,
)
from agentkit.agent._session_stream_file import FileSessionTarget, open_transcript_file
from agentkit.agent._session_stream_t3 import T3SessionTarget
from agentkit.agent._session_stream_types import (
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
from agentkit.agent._view import read_session_view, render_session_view
from agentkit.agent._view_archive_dir import KNOWN_PROVIDERS
from agentkit.agent._view_archive_t3 import (
    check_t3_thread,
    read_t3_archive,
    unique_json_object,
)
from agentkit.agent._view_decode import (
    decode_transcript_bytes,
    estimate_event_work_tokens,
    filter_session_events,
)
from agentkit.agent._view_snapshot import (
    decode_jsonl_session_view,
    decode_t3_session_view,
)
from agentkit.agent._view_types import (
    SESSION_EVENT_KINDS,
    SESSION_VIEWS,
    SessionEvent,
    SessionEventKind,
    SessionSourceKind,
    SessionView,
    SessionViewKind,
)

__all__ = [
    "BUILT_IN_RUNNERS",
    "DEFAULT_LEDGER",
    "DEFAULT_SANDBOX_CWD",
    "DEFAULT_TAIL_MAX_ITEMS",
    "DEFAULT_TRANSCRIPT_ROOTS",
    "FULL_TOOLS",
    "KNOWN_PROVIDERS",
    "LAUNCH_LANES",
    "RESERVED_MOUNT_ROOTS",
    "SESSION_EVENT_KINDS",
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
    "McpServer",
    "OneShotRequest",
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
    "check_t3_thread",
    "decode_jsonl_session_view",
    "decode_t3_session_view",
    "decode_transcript_bytes",
    "default_ledger_path",
    "default_transcript_roots",
    "estimate_event_work_tokens",
    "estimate_input_tokens",
    "excerpt_exported_session",
    "export_t3_trace",
    "filter_session_events",
    "iter_native_transcripts",
    "list_calls",
    "open_transcript_file",
    "parse_session_cursor",
    "parse_session_target",
    "prepare_hook_batch",
    "prune_transcripts",
    "read_call",
    "read_session_view",
    "read_subscriptions",
    "read_t3_archive",
    "render_session_view",
    "resolve_hook_batch_target",
    "resolve_hook_session_target",
    "resolve_max_input_tokens",
    "resolve_session_source_excerpt",
    "resolve_subscription_scope",
    "round_covers",
    "run",
    "run_restoration",
    "save_call",
    "settle_round",
    "subscribe",
    "unique_json_object",
    "unsubscribe",
    "validate_mounts",
]
