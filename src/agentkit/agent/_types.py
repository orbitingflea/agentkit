# Frozen ledger records: token usage and one CallRecord per agent call.

from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from agentkit.agent._errors import ConfigError
from agentkit.agent._mounts import DEFAULT_SANDBOX_CWD, validate_cwd, validate_mounts
from agentkit.agent._platform import env_name

CallStatus: TypeAlias = Literal["ok", "error"]
WorkspaceKind: TypeAlias = Literal["sandbox", "host"]
ToolsKind: TypeAlias = Literal["full", "allowlist"]
ErrorKind: TypeAlias = Literal[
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
]


def _check_count(value: object, label: str) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63
    ):
        raise ConfigError(f"{label} must be an int in [0, 2**63) or None")


def _check_name(value: object, label: str, *, empty_ok: bool = False) -> None:
    # Metadata text: no NUL, encodable as UTF-8 for SQLite, usually non-empty.
    if not isinstance(value, str) or not (value or empty_ok) or "\0" in value:
        raise ConfigError(f"{label} must be a non-empty string without NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ConfigError(f"{label} must be valid Unicode text") from exc


def _check_type(value: object, kind: type | tuple[type, ...], label: str) -> None:
    if not isinstance(value, kind):
        raise ConfigError(f"{label} has the wrong type: {type(value).__name__}")


def check_tags(tags: object, label: str) -> Mapping[str, str]:
    if not isinstance(tags, Mapping):
        raise ConfigError(f"{label} has the wrong type: {type(tags).__name__}")
    for key, value in tags.items():
        _check_name(key, f"{label} key")
        _check_name(value, f"{label} value", empty_ok=True)
    return MappingProxyType(dict(tags))


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized per-turn token counts; ``input_tokens`` excludes cache reads, ``output_tokens`` includes reasoning, and ``context_tokens`` is the prompt size of the last model request."""

    input_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None
    context_tokens: int | None = None

    def __post_init__(self) -> None:
        _check_count(self.input_tokens, "TokenUsage.input_tokens")
        _check_count(self.cache_read_tokens, "TokenUsage.cache_read_tokens")
        _check_count(self.cache_write_tokens, "TokenUsage.cache_write_tokens")
        _check_count(self.output_tokens, "TokenUsage.output_tokens")
        _check_count(self.context_tokens, "TokenUsage.context_tokens")


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One recorded headless agent call stored in the shared SQLite ledger."""

    call_id: str
    written: datetime
    duration_ms: int
    source: str
    tags: Mapping[str, str]
    runner: str
    model: str
    effort: str
    workspace_kind: WorkspaceKind
    tools_kind: ToolsKind
    status: CallStatus
    error_kind: ErrorKind | None
    error_message: str
    usage: TokenUsage
    home_isolated: bool
    native_session_id: str | None
    prompt: str | None
    reply: str | None
    transcript: bytes | None
    peak_memory_mb: int | None = None

    def __post_init__(self) -> None:
        for label in ("call_id", "source", "runner", "model", "effort"):
            _check_name(getattr(self, label), f"CallRecord.{label}")
        if self.native_session_id is not None:
            _check_name(self.native_session_id, "CallRecord.native_session_id")
        _check_type(self.written, datetime, "CallRecord.written")
        if self.written.utcoffset() is None:
            raise ConfigError("CallRecord.written must be timezone-aware")
        _check_count(self.duration_ms, "CallRecord.duration_ms")
        _check_type(self.duration_ms, int, "CallRecord.duration_ms")
        object.__setattr__(self, "tags", check_tags(self.tags, "CallRecord.tags"))
        if self.workspace_kind not in get_args(WorkspaceKind):
            raise ConfigError(f"unknown workspace_kind {self.workspace_kind!r}")
        if self.tools_kind not in get_args(ToolsKind):
            raise ConfigError(f"unknown tools_kind {self.tools_kind!r}")
        if self.status == "ok":
            if self.error_kind is not None:
                raise ConfigError("CallRecord with status 'ok' must have no error_kind")
        elif self.status == "error":
            if self.error_kind not in get_args(ErrorKind):
                raise ConfigError(f"unknown error_kind {self.error_kind!r}")
        else:
            raise ConfigError(f"unknown status {self.status!r}")
        _check_type(self.error_message, str, "CallRecord.error_message")
        _check_type(self.usage, TokenUsage, "CallRecord.usage")
        _check_type(self.home_isolated, bool, "CallRecord.home_isolated")
        _check_type(self.prompt, (str, type(None)), "CallRecord.prompt")
        _check_type(self.reply, (str, type(None)), "CallRecord.reply")
        _check_type(self.transcript, (bytes, type(None)), "CallRecord.transcript")
        _check_count(self.peak_memory_mb, "CallRecord.peak_memory_mb")

    @property
    def ok(self) -> bool:
        """Return True when this call finished with status ``'ok'``."""
        return self.status == "ok"


RunnerKind: TypeAlias = Literal["claude", "codex", "agy"]
BUILT_IN_RUNNERS: Final[frozenset[str]] = frozenset(get_args(RunnerKind))
LaunchLane: TypeAlias = Literal["call", "short", "long"]
LAUNCH_LANES: Final[frozenset[str]] = frozenset(get_args(LaunchLane))


def _freeze_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ConfigError(f"{label} must be a sequence of strings, not a single string")
    for value in values:
        _check_name(value, f"{label} item")
    return tuple(values)


def _check_path(value: object, label: str, *, none_ok: bool = False) -> None:
    if value is None and none_ok:
        return
    if not isinstance(value, Path) or "\0" in str(value):
        raise ConfigError(f"{label} must be a Path without NUL")


_MCP_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _check_mcp_server_name(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or not _MCP_IDENT_RE.fullmatch(value)
        or "__" in value
    ):
        raise ConfigError(
            f"{label} must match [A-Za-z0-9][A-Za-z0-9_-]* without '__': {value!r}"
        )


def _check_mcp_tool_name(value: object, label: str) -> None:
    if not isinstance(value, str) or not _MCP_IDENT_RE.fullmatch(value):
        raise ConfigError(f"{label} must match [A-Za-z0-9][A-Za-z0-9_-]*: {value!r}")


@dataclass(frozen=True, slots=True)
class FullTools:
    """Grant the agent CLI its default built-in tools inside the workspace."""


@dataclass(frozen=True, slots=True)
class McpServer:
    """Private stdio MCP server configuration for AllowlistTools."""

    command: Sequence[str]
    env: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        command = _freeze_strings(self.command, "McpServer.command")
        if not command:
            raise ConfigError("McpServer.command must not be empty")
        if any("${" in arg for arg in command):
            raise ConfigError("McpServer.command items must not contain '${'")
        object.__setattr__(self, "command", command)
        env = check_tags(self.env, "McpServer.env")
        if any("=" in key for key in env):
            raise ConfigError("McpServer.env keys must not contain '='")
        if any("${" in value for value in env.values()):
            raise ConfigError("McpServer.env values must not contain '${'")
        object.__setattr__(self, "env", env)


@dataclass(frozen=True, slots=True)
class AllowlistTools:
    """Restrict built-in tools and allow only explicitly listed ``server/tool`` MCP tools.

    An empty ``allowed_mcp_tools`` grants zero MCP tools (fail-closed, never wildcard).
    """

    mcp_servers: Mapping[str, McpServer] = field(
        default_factory=lambda: MappingProxyType({})
    )
    allowed_mcp_tools: Sequence[str] = ()
    allow_readonly_builtins: bool = True

    def __post_init__(self) -> None:
        _check_type(self.mcp_servers, Mapping, "AllowlistTools.mcp_servers")
        servers: dict[str, McpServer] = {}
        for name, server in self.mcp_servers.items():
            _check_mcp_server_name(name, "AllowlistTools.mcp_servers key")
            _check_type(server, McpServer, f"AllowlistTools.mcp_servers[{name!r}]")
            servers[name] = server
        object.__setattr__(self, "mcp_servers", MappingProxyType(servers))
        allowed = _freeze_strings(
            self.allowed_mcp_tools, "AllowlistTools.allowed_mcp_tools"
        )
        for spec in allowed:
            server_name, sep, tool_name = spec.partition("/")
            if not sep or "/" in tool_name:
                raise ConfigError(
                    "AllowlistTools.allowed_mcp_tools item must be 'server/tool':"
                    f" {spec!r}"
                )
            _check_mcp_server_name(
                server_name, "AllowlistTools.allowed_mcp_tools server"
            )
            _check_mcp_tool_name(tool_name, "AllowlistTools.allowed_mcp_tools tool")
            if server_name not in servers:
                raise ConfigError(
                    "AllowlistTools.allowed_mcp_tools references unknown server"
                    f" {server_name!r}"
                )
        object.__setattr__(self, "allowed_mcp_tools", allowed)
        _check_type(
            self.allow_readonly_builtins,
            bool,
            "AllowlistTools.allow_readonly_builtins",
        )


FULL_TOOLS: Final = FullTools()
Tools: TypeAlias = FullTools | AllowlistTools


MIN_MEMORY_LIMIT_MB = 16


def _check_memory_limit(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an int")
    if value != 0 and not MIN_MEMORY_LIMIT_MB <= value < 2**63:
        raise ConfigError(
            f"{label} must be 0 or an int in [{MIN_MEMORY_LIMIT_MB}, 2**63)"
        )


@dataclass(frozen=True, slots=True)
class SandboxWorkspace:
    """Isolated workspace with read-only mounts and a temporary home.

    Linux uses an empty-root bwrap sandbox that shows each mount at its target path.
    Windows uses a Microsoft MXC process container, which cannot rename paths: the agent
    sees each mount at its host path, and the targets only name the mounts for ``cwd``.
    A Windows tool server that needs files beside its program needs a mount for them.
    """

    mounts: Mapping[PurePosixPath, Path]
    cwd: PurePosixPath = DEFAULT_SANDBOX_CWD
    scratch_dir: Path | None = None
    auth_files: Sequence[Path] = ()
    pass_env: Sequence[str] = ()
    memory_limit_mb: int = 0

    def __post_init__(self) -> None:
        mounts = validate_mounts(self.mounts)
        object.__setattr__(self, "mounts", mounts)
        validate_cwd(self.cwd, mounts)
        _check_path(self.scratch_dir, "SandboxWorkspace.scratch_dir", none_ok=True)
        label = "SandboxWorkspace.auth_files"
        if isinstance(self.auth_files, (str, bytes, Path)):
            raise ConfigError(f"{label} must be a sequence of Path")
        _check_type(self.auth_files, Sequence, label)
        for path in self.auth_files:
            _check_path(path, f"{label} item")
        object.__setattr__(self, "auth_files", tuple(self.auth_files))
        pass_env = _freeze_strings(self.pass_env, "SandboxWorkspace.pass_env")
        object.__setattr__(self, "pass_env", tuple(map(env_name, pass_env)))
        _check_memory_limit(self.memory_limit_mb, "SandboxWorkspace.memory_limit_mb")


@dataclass(frozen=True, slots=True)
class HostWorkspace:
    """Existing host working directory for direct runs and resumable sessions."""

    cwd: Path
    writable: bool = True
    memory_limit_mb: int = 0

    def __post_init__(self) -> None:
        _check_path(self.cwd, "HostWorkspace.cwd")
        try:
            expanded = self.cwd.expanduser()
            info = os.stat(expanded)
            real = Path(os.path.realpath(expanded))
        except FileNotFoundError as exc:
            raise ConfigError(f"HostWorkspace.cwd does not exist: {self.cwd}") from exc
        except (OSError, RuntimeError) as exc:
            raise ConfigError(
                f"cannot check HostWorkspace.cwd {self.cwd}: {exc}"
            ) from exc
        if not stat.S_ISDIR(info.st_mode):
            raise ConfigError(f"HostWorkspace.cwd is not a directory: {self.cwd}")
        object.__setattr__(self, "cwd", real)
        _check_type(self.writable, bool, "HostWorkspace.writable")
        _check_memory_limit(self.memory_limit_mb, "HostWorkspace.memory_limit_mb")


Workspace: TypeAlias = SandboxWorkspace | HostWorkspace


def check_system_prompt(
    system_prompt: object,
    runner: RunnerKind | CustomRunner,
    *,
    label: str = "system_prompt",
) -> None:
    if system_prompt is None:
        return
    _check_name(system_prompt, label, empty_ok=True)
    if isinstance(runner, str) and runner != "claude":
        raise ConfigError(f"runner {runner!r} does not support system_prompt")


@dataclass(frozen=True, slots=True)
class OneShotRequest:
    """Immutable turn request passed to built-in or custom runners."""

    call_id: str
    config: LaunchConfig
    workspace: Workspace
    tools: Tools
    prompt: str
    timeout_seconds: float
    persist_session: bool = False
    resume_id: str | None = None
    system_prompt: str | None = None
    expire_idle: bool = False

    def __post_init__(self) -> None:
        if self.expire_idle and not self.persist_session:
            raise ConfigError("expire_idle requires persist_session")
        if isinstance(self.workspace, SandboxWorkspace) and (
            self.persist_session or self.resume_id is not None
        ):
            raise ConfigError("SandboxWorkspace does not support persistent sessions")
        check_system_prompt(
            self.system_prompt,
            self.config.runner,
            label="OneShotRequest.system_prompt",
        )


@dataclass(frozen=True, slots=True)
class RunnerResult:
    """Outcome returned by a built-in or custom runner; carries reply or error_kind, never both."""

    reply: str | None = None
    error_kind: ErrorKind | None = None
    error_message: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    native_session_id: str | None = None
    home_isolated: bool = False
    transcript: bytes = b""
    secrets: Sequence[str] = ()
    duration_ms: int = 0
    peak_memory_mb: int | None = None

    def __post_init__(self) -> None:
        if (self.reply is None) == (self.error_kind is None):
            raise ConfigError("RunnerResult needs exactly one of reply and error_kind")
        _check_type(self.reply, (str, type(None)), "RunnerResult.reply")
        if self.error_kind is not None and self.error_kind not in get_args(ErrorKind):
            raise ConfigError(f"unknown error_kind {self.error_kind!r}")
        _check_type(self.error_message, str, "RunnerResult.error_message")
        _check_type(self.usage, TokenUsage, "RunnerResult.usage")
        _check_type(
            self.native_session_id, (str, type(None)), "RunnerResult.native_session_id"
        )
        _check_type(self.home_isolated, bool, "RunnerResult.home_isolated")
        _check_type(self.transcript, bytes, "RunnerResult.transcript")
        if isinstance(self.secrets, (str, bytes)):
            raise ConfigError("RunnerResult.secrets must be a sequence of strings")
        _check_type(self.secrets, Sequence, "RunnerResult.secrets")
        for secret in self.secrets:
            _check_type(secret, str, "RunnerResult.secrets item")
        object.__setattr__(self, "secrets", tuple(self.secrets))
        _check_count(self.duration_ms, "RunnerResult.duration_ms")
        _check_type(self.duration_ms, int, "RunnerResult.duration_ms")
        _check_count(self.peak_memory_mb, "RunnerResult.peak_memory_mb")


RunnerFn: TypeAlias = Callable[[OneShotRequest], RunnerResult]


@dataclass(frozen=True, slots=True)
class CustomRunner:
    """Named caller-supplied runner callback (must not collide with built-in runner names)."""

    name: str
    fn: RunnerFn

    def __post_init__(self) -> None:
        _check_name(self.name, "CustomRunner.name")
        if self.name in BUILT_IN_RUNNERS:
            raise ConfigError(f"CustomRunner.name {self.name!r} is a built-in runner")
        if not callable(self.fn):
            raise ConfigError("CustomRunner.fn must be callable")


@dataclass(frozen=True, slots=True)
class LaunchConfig:
    """Runner selection, model, reasoning effort, timeout, and environment overrides."""

    runner: RunnerKind | CustomRunner
    model: str
    effort: str = "high"
    timeout_seconds: float = 300.0
    binary_path: Path | None = None
    secret_env: Sequence[str] = ()
    extra_env: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    max_input_tokens: int | None = None
    lane: LaunchLane | None = None
    prompt_caching: bool | Literal["5m", "1h"] = True

    def __post_init__(self) -> None:
        if not isinstance(self.runner, CustomRunner) and (
            not isinstance(self.runner, str) or self.runner not in BUILT_IN_RUNNERS
        ):
            raise ConfigError(f"unknown runner {self.runner!r}")
        _check_name(self.model, "LaunchConfig.model")
        _check_name(self.effort, "LaunchConfig.effort")
        timeout = self.timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ConfigError(
                "LaunchConfig.timeout_seconds must be a finite number > 0"
            )
        _check_path(self.binary_path, "LaunchConfig.binary_path", none_ok=True)
        secret_env = _freeze_strings(self.secret_env, "LaunchConfig.secret_env")
        object.__setattr__(self, "secret_env", tuple(map(env_name, secret_env)))
        env = check_tags(self.extra_env, "LaunchConfig.extra_env")
        if any("=" in key for key in env):
            raise ConfigError("LaunchConfig.extra_env keys must not contain '='")
        names = {env_name(key): value for key, value in env.items()}
        object.__setattr__(self, "extra_env", MappingProxyType(names))
        _check_count(self.max_input_tokens, "LaunchConfig.max_input_tokens")
        if self.lane is not None and (
            not isinstance(self.lane, str) or self.lane not in LAUNCH_LANES
        ):
            raise ConfigError(f"unknown lane {self.lane!r}")
        if not isinstance(self.prompt_caching, bool) and self.prompt_caching not in (
            "5m",
            "1h",
        ):
            raise ConfigError(
                "LaunchConfig.prompt_caching must be a bool, '5m' or '1h', "
                f"not {self.prompt_caching!r}"
            )


@dataclass(frozen=True, slots=True)
class CallResult:
    """Completed call record paired with a non-fatal ledger write error when persistence failed."""

    record: CallRecord
    ledger_error: str | None = None

    @property
    def peak_memory_mb(self) -> int | None:
        return self.record.peak_memory_mb
