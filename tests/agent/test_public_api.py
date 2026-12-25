from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import FrozenInstanceError, fields, is_dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, get_args, get_origin

import pytest

import agentkit.agent

_POS = inspect.Parameter.POSITIONAL_OR_KEYWORD
_KW = inspect.Parameter.KEYWORD_ONLY
_EMPTY = inspect.Parameter.empty

EXPECTED_ALL = (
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
)

EXPECTED_RESERVED_ROOTS = tuple(
    PurePosixPath(p)
    for p in (
        "/bin",
        "/dev",
        "/etc",
        "/home",
        "/lib",
        "/lib32",
        "/lib64",
        "/libx32",
        "/nix",
        "/proc",
        "/run",
        "/sbin",
        "/sys",
        "/tmp",
        "/usr",
        "/var",
        "/work",
    )
)

EXPECTED_ERROR_KINDS = (
    "setup_failed",
    "sandbox_failed",
    "timed_out",
    "memory_limit",
    "input_too_large",
    "quota_exhausted",
    "model_busy",
    "session_invalid",
    "cli_exit_nonzero",
    "cli_reported_error",
    "invalid_output",
    "runner_error",
)


def _pos(name: str, default: Any = _EMPTY) -> tuple[str, inspect._ParameterKind, Any]:
    return (name, _POS, default)


def _kw(name: str, default: Any = _EMPTY) -> tuple[str, inspect._ParameterKind, Any]:
    return (name, _KW, default)


def _sig(obj: Any) -> tuple[tuple[str, inspect._ParameterKind, Any], ...]:
    return tuple(
        (param.name, param.kind, param.default)
        for param in inspect.signature(obj).parameters.values()
    )


def test_all_exports_pinned() -> None:
    assert tuple(agentkit.agent.__all__) == EXPECTED_ALL
    assert len(set(agentkit.agent.__all__)) == len(EXPECTED_ALL)
    for name in EXPECTED_ALL:
        assert hasattr(agentkit.agent, name)
    assert isinstance(agentkit.agent.__version__, str) and agentkit.agent.__version__


def test_constants_and_default_ledger_path() -> None:
    assert isinstance(agentkit.agent.BUILT_IN_RUNNERS, frozenset)
    assert agentkit.agent.BUILT_IN_RUNNERS == frozenset({"claude", "codex", "agy"})
    assert isinstance(agentkit.agent.LAUNCH_LANES, frozenset)
    assert agentkit.agent.LAUNCH_LANES == frozenset({"call", "short", "long"})
    assert isinstance(agentkit.agent.SESSION_VIEWS, frozenset)
    assert agentkit.agent.SESSION_VIEWS == frozenset({"messages", "trace", "activity"})
    assert isinstance(agentkit.agent.SESSION_EVENT_KINDS, frozenset)
    assert agentkit.agent.SESSION_EVENT_KINDS == frozenset(
        {
            "user",
            "agent_message",
            "notice",
            "control",
            "assistant",
            "tool_call",
            "tool_result",
            "thinking",
        }
    )
    assert isinstance(agentkit.agent.DEFAULT_SANDBOX_CWD, PurePosixPath)
    assert agentkit.agent.DEFAULT_SANDBOX_CWD == PurePosixPath("/work")
    assert agentkit.agent.RESERVED_MOUNT_ROOTS == EXPECTED_RESERVED_ROOTS
    assert isinstance(agentkit.agent.FULL_TOOLS, agentkit.agent.FullTools)
    assert agentkit.agent.FULL_TOOLS == agentkit.agent.FullTools()
    sentinel: object = agentkit.agent.DEFAULT_LEDGER
    assert sentinel is not None and not isinstance(sentinel, Path)
    expected = Path.home() / ".agentkit" / "state" / "calls.sqlite"
    assert agentkit.agent.default_ledger_path() == expected


def test_type_aliases_and_literals() -> None:
    assert get_args(agentkit.agent.CallStatus) == ("ok", "error")
    assert get_args(agentkit.agent.WorkspaceKind) == ("sandbox", "host")
    assert get_args(agentkit.agent.ToolsKind) == ("full", "allowlist")
    assert get_args(agentkit.agent.RunnerKind) == ("claude", "codex", "agy")
    assert get_args(agentkit.agent.LaunchLane) == ("call", "short", "long")
    assert get_args(agentkit.agent.SessionViewKind) == ("messages", "trace", "activity")
    assert get_args(agentkit.agent.SessionSourceKind) == ("local", "t3", "archive")
    assert get_args(agentkit.agent.SubscriptionScopeKind) == ("t3", "session")
    assert get_args(agentkit.agent.SessionEventKind) == (
        "user",
        "agent_message",
        "notice",
        "control",
        "assistant",
        "tool_call",
        "tool_result",
        "thinking",
    )
    assert get_args(agentkit.agent.ErrorKind) == EXPECTED_ERROR_KINDS
    assert set(get_args(agentkit.agent.Tools)) == {
        agentkit.agent.FullTools,
        agentkit.agent.AllowlistTools,
    }
    assert set(get_args(agentkit.agent.Workspace)) == {
        agentkit.agent.SandboxWorkspace,
        agentkit.agent.HostWorkspace,
    }
    assert get_origin(agentkit.agent.RunnerFn) is Callable
    assert get_args(agentkit.agent.RunnerFn) == (
        [agentkit.agent.OneShotRequest],
        agentkit.agent.RunnerResult,
    )


def test_error_hierarchy() -> None:
    assert issubclass(agentkit.agent.AgentKitAgentError, Exception)
    assert issubclass(agentkit.agent.ConfigError, agentkit.agent.AgentKitAgentError)
    assert issubclass(agentkit.agent.LedgerError, agentkit.agent.AgentKitAgentError)
    assert issubclass(
        agentkit.agent.SessionViewError, agentkit.agent.AgentKitAgentError
    )
    assert issubclass(
        agentkit.agent.SubscriptionError, agentkit.agent.AgentKitAgentError
    )
    assert not issubclass(agentkit.agent.ConfigError, agentkit.agent.LedgerError)
    assert not issubclass(agentkit.agent.LedgerError, agentkit.agent.ConfigError)
    assert not issubclass(agentkit.agent.SessionViewError, agentkit.agent.ConfigError)
    assert not issubclass(agentkit.agent.SessionViewError, agentkit.agent.LedgerError)
    assert not issubclass(agentkit.agent.SubscriptionError, agentkit.agent.ConfigError)
    assert not issubclass(agentkit.agent.SubscriptionError, agentkit.agent.LedgerError)


def test_dataclass_fields_defaults_and_immutability(
    tmp_path: Path, make_record: Callable[..., agentkit.agent.CallRecord]
) -> None:
    expected_fields: dict[type[Any], str] = {
        agentkit.agent.TokenUsage: (
            "input_tokens cache_read_tokens cache_write_tokens"
            " output_tokens context_tokens"
        ),
        agentkit.agent.CallRecord: (
            "call_id written duration_ms source tags runner model effort"
            " workspace_kind tools_kind status error_kind error_message usage"
            " home_isolated native_session_id prompt reply transcript peak_memory_mb"
        ),
        agentkit.agent.FullTools: "",
        agentkit.agent.McpServer: "command env",
        agentkit.agent.AllowlistTools: (
            "mcp_servers allowed_mcp_tools allow_readonly_builtins"
        ),
        agentkit.agent.SandboxWorkspace: (
            "mounts cwd scratch_dir auth_files pass_env memory_limit_mb"
        ),
        agentkit.agent.HostWorkspace: "cwd writable memory_limit_mb",
        agentkit.agent.OneShotRequest: (
            "call_id config workspace tools prompt timeout_seconds"
            " persist_session resume_id system_prompt expire_idle"
        ),
        agentkit.agent.RunnerResult: (
            "reply error_kind error_message usage native_session_id"
            " home_isolated transcript secrets duration_ms peak_memory_mb"
        ),
        agentkit.agent.CustomRunner: "name fn",
        agentkit.agent.LaunchConfig: (
            "runner model effort timeout_seconds binary_path"
            " secret_env extra_env max_input_tokens lane prompt_caching"
        ),
        agentkit.agent.CallResult: "record ledger_error",
        agentkit.agent.SessionEvent: (
            "kind text line ts tool_name proxy_name args call_id"
            " is_error status exit_code output item_id run_id from_voice"
        ),
        agentkit.agent.SessionView: "source view events provider thread error total_lines",
        agentkit.agent.SubscriptionScope: "kind scope_id token base_dir thread_id session_id",
        agentkit.agent.SubscriptionState: (
            "version entries last_session_id updated_at allowlist read_tracker"
        ),
    }
    for cls, names in expected_fields.items():
        assert is_dataclass(cls)
        assert [f.name for f in fields(cls)] == names.split()

    usage = agentkit.agent.TokenUsage()
    assert (
        usage.input_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.output_tokens,
        usage.context_tokens,
    ) == (None, None, None, None, None)

    record = make_record()
    assert record.peak_memory_mb is None and record.ok is True
    assert isinstance(record.tags, MappingProxyType)

    server = agentkit.agent.McpServer(["python3", "-m", "demo"])
    assert server.command == ("python3", "-m", "demo")
    assert isinstance(server.env, MappingProxyType) and not server.env

    allow = agentkit.agent.AllowlistTools()
    assert isinstance(allow.mcp_servers, MappingProxyType) and not allow.mcp_servers
    assert allow.allowed_mcp_tools == () and allow.allow_readonly_builtins is True

    sandbox = agentkit.agent.SandboxWorkspace({})
    assert isinstance(sandbox.mounts, MappingProxyType)
    assert (
        sandbox.cwd == agentkit.agent.DEFAULT_SANDBOX_CWD
        and sandbox.scratch_dir is None
    )
    assert (sandbox.auth_files, sandbox.pass_env, sandbox.memory_limit_mb) == (
        (),
        (),
        0,
    )

    host = agentkit.agent.HostWorkspace(tmp_path)
    assert host.writable is True and host.memory_limit_mb == 0

    cfg = agentkit.agent.LaunchConfig("claude", "m")
    assert (cfg.effort, cfg.timeout_seconds, cfg.binary_path) == ("high", 300.0, None)
    assert (
        cfg.secret_env == ()
        and cfg.max_input_tokens is None
        and cfg.lane is None
        and cfg.prompt_caching is True
    )
    assert isinstance(cfg.extra_env, MappingProxyType) and not cfg.extra_env

    req = agentkit.agent.OneShotRequest(
        "id", cfg, host, agentkit.agent.FULL_TOOLS, "hi", 30.0
    )
    assert (req.persist_session, req.resume_id, req.system_prompt) == (
        False,
        None,
        None,
    )

    runner_res = agentkit.agent.RunnerResult(reply="ok")
    assert (
        runner_res.error_kind,
        runner_res.error_message,
        runner_res.usage,
        runner_res.native_session_id,
        runner_res.home_isolated,
        runner_res.transcript,
        runner_res.secrets,
        runner_res.duration_ms,
        runner_res.peak_memory_mb,
    ) == (None, "", agentkit.agent.TokenUsage(), None, False, b"", (), 0, None)

    custom = agentkit.agent.CustomRunner("demo", lambda _req: runner_res)
    call_res = agentkit.agent.CallResult(record)
    assert call_res.ledger_error is None and call_res.peak_memory_mb is None

    frozen_checks: list[tuple[Any, str, Any]] = [
        (usage, "input_tokens", 1),
        (record, "status", "error"),
        (server, "command", ("x",)),
        (allow, "allow_readonly_builtins", False),
        (sandbox, "memory_limit_mb", 32),
        (host, "writable", False),
        (req, "prompt", "other"),
        (runner_res, "reply", "no"),
        (custom, "name", "other"),
        (cfg, "model", "other"),
        (call_res, "ledger_error", "err"),
    ]
    for instance, attr, value in frozen_checks:
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(instance, attr, value)
    # Python 3.12 raises TypeError for attribute assignment on an empty frozen slotted dataclass.
    for instance, attr, value in ((agentkit.agent.FULL_TOOLS, "extra", 1),):
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            setattr(instance, attr, value)


def test_public_callable_signatures() -> None:
    dl = agentkit.agent.DEFAULT_LEDGER
    ft = agentkit.agent.FULL_TOOLS
    assert _sig(agentkit.agent.run) == (
        _pos("prompt"),
        _kw("config"),
        _kw("workspace"),
        _kw("tools", ft),
        _kw("source", "agentkit"),
        _kw("tags", None),
        _kw("ledger_path", dl),
        _kw("scrubber", None),
        _kw("store_prompt", True),
        _kw("system_prompt", None),
        _kw("lane", None),
    )
    assert _sig(agentkit.agent.Session) == (
        _pos("config"),
        _pos("workspace"),
        _pos("tools", ft),
        _kw("resume_id", None),
        _kw("source", "agentkit"),
        _kw("tags", None),
        _kw("ledger_path", dl),
        _kw("scrubber", None),
        _kw("store_prompt", True),
        _kw("system_prompt", None),
        _kw("prior_context_tokens", 0),
        _kw("lane", None),
        _kw("expire_idle", False),
    )
    assert _sig(agentkit.agent.Session.turn) == (
        _pos("self"),
        _pos("prompt"),
        _kw("tags", None),
    )
    assert not hasattr(agentkit.agent.Session, "close")
    assert not hasattr(agentkit.agent.Session, "__enter__")
    assert not hasattr(agentkit.agent.Session, "__exit__")
    assert _sig(agentkit.agent.save_call) == (
        _pos("record"),
        _kw("ledger_path", dl),
        _kw("scrubber", None),
    )
    assert _sig(agentkit.agent.read_call) == (_pos("call_id"), _kw("ledger_path", dl))
    assert _sig(agentkit.agent.list_calls) == (
        _kw("ledger_path", dl),
        _kw("source", None),
        _kw("runner", None),
        _kw("since", None),
        _kw("until", None),
        _kw("limit", None),
        _kw("include_payload", False),
    )
    assert _sig(agentkit.agent.prune_transcripts) == (
        _kw("before"),
        _kw("ledger_path", dl),
        _kw("vacuum", False),
    )
    assert _sig(agentkit.agent.validate_mounts) == (_pos("mounts"),)
    assert _sig(agentkit.agent.build_mounts_map) == (_pos("entries"),)
    assert _sig(agentkit.agent.auth_file_secrets) == (_pos("data"),)
    assert _sig(agentkit.agent.default_ledger_path) == ()
    assert _sig(agentkit.agent.SecretScrubber) == (_pos("initial", ()),)
    assert _sig(agentkit.agent.SecretScrubber.add) == (_pos("self"), _pos("values"))
    assert _sig(agentkit.agent.SecretScrubber.scrub_text) == (
        _pos("self"),
        _pos("text"),
    )
    assert _sig(agentkit.agent.SecretScrubber.scrub_bytes) == (
        _pos("self"),
        _pos("data"),
    )
    assert _sig(agentkit.agent.decode_jsonl_session_view) == (
        _pos("data"),
        _kw("view", "trace"),
        _kw("start_line", 1),
        _kw("end_line", None),
        _kw("limit", None),
        _kw("path", None),
        _kw("source", "archive"),
    )
    assert _sig(agentkit.agent.decode_t3_session_view) == (
        _pos("data"),
        _kw("view", "trace"),
        _kw("limit", None),
    )
    assert _sig(agentkit.agent.check_t3_thread) == (_pos("thread_id"), _pos("tables"))
    assert _sig(agentkit.agent.unique_json_object) == (_pos("pairs"),)
    assert _sig(agentkit.agent.read_t3_archive) == (
        _pos("config"),
        _pos("uid"),
        _kw("view"),
        _kw("limit"),
        _kw("primary_only", False),
        _kw("index", None),
    )
    assert _sig(agentkit.agent.decode_transcript_bytes) == (
        _pos("data"),
        _kw("start_line", 1),
        _kw("end_line", None),
        _kw("tail_start_line", 1),
        _kw("max_tail_lines", None),
        _kw("max_line_bytes", None),
        _kw("max_scan_bytes", None),
        _kw("path", None),
    )
    assert _sig(agentkit.agent.filter_session_events) == (_pos("events"), _pos("view"))
    assert _sig(agentkit.agent.read_session_view) == (
        _kw("path", None),
        _kw("thread_id", None),
        _kw("base_dir", None),
        _kw("environment_id", None),
        _kw("view", "trace"),
        _kw("start_line", 1),
        _kw("end_line", None),
        _kw("limit", None),
        _kw("all_items", True),
        _kw("timeout_seconds", 60.0),
        _kw("archive_dir", None),
        _kw("archive_index", None),
    )
    assert _sig(agentkit.agent.render_session_view) == (
        _pos("source"),
        _kw("view", None),
        _kw("max_chars", None),
        _kw("user_max_chars", None),
        _kw("assistant_max_chars", None),
        _kw("preserve_last_user", False),
    )
    assert _sig(agentkit.agent.estimate_event_work_tokens) == (_pos("event"),)
    assert _sig(agentkit.agent.resolve_subscription_scope) == (_pos("token"),)
    assert _sig(agentkit.agent.read_subscriptions) == (
        _pos("target"),
        _kw("home", None),
    )
    assert _sig(agentkit.agent.subscribe) == (
        _pos("target"),
        _pos("paths"),
        _kw("home", None),
        _kw("cwd", None),
        _kw("session_id", None),
    )
    assert _sig(agentkit.agent.unsubscribe) == (
        _pos("target"),
        _pos("paths"),
        _kw("home", None),
        _kw("cwd", None),
    )
    assert _sig(agentkit.agent.run_restoration) == (
        _pos("event"),
        _kw("note", None),
        _kw("defaults", ()),
        _kw("allowlist", None),
        _kw("max_nudges", 3),
        _kw("home", None),
    )
