# Shared built-in runner execution, SpawnPlan, error classification, and result assembly.

from __future__ import annotations

import functools
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

from agentkit.agent._allowlist import active_server_tools
from agentkit.agent._argv import InvalidResumeError
from agentkit.agent._env_hook import (
    HookMode,
    HookMount,
    LaunchHookError,
    PreparedLaunch,
    find_home_mount,
    write_bwrap_args,
)
from agentkit.agent._errors import ConfigError
from agentkit.agent._lease import launch_lease
from agentkit.agent._mxc import find_wxc_exec, read_mxc_error
from agentkit.agent._parse import ParsedOutput, claude_mcp_init_watcher, parse_output
from agentkit.agent._platform import IS_WINDOWS, find_program
from agentkit.agent._proc import (
    ProcError,
    ProcOutcome,
    StdoutLineCallback,
    run_process,
)
from agentkit.agent._types import (
    AllowlistTools,
    ErrorKind,
    FullTools,
    LaunchConfig,
    LaunchLane,
    OneShotRequest,
    RunnerResult,
    SandboxWorkspace,
)

# First match wins; quota words precede busy/429 because quota errors often return 429.
_ERROR_WORDS: tuple[tuple[ErrorKind, tuple[str, ...]], ...] = (
    (
        "setup_failed",
        (
            "not logged in",
            "unauthorized",
            "invalid api key",
            "authentication required",
            "invalid_request_error",
            "model is not supported",
            "issue with the selected model",
            "unknown option",
            "unexpected argument",
            "flags provided but not defined",
            "required mcp servers failed to initialize",
            "mcp servers failed to connect",
        ),
    ),
    ("memory_limit", ("out of memory", "cannot allocate memory")),
    ("quota_exhausted", ("quota", "credit", "usage limit")),
)
_BUSY_RE = re.compile(
    r"\b(?:429|503|529)\b|rate[\s_-]+limit|too many requests|overloaded"
    r"|(?:model|server|service|capacity|temporarily)\s+(?:is\s+)?busy"
)
_SESSION_INVALID_RE = re.compile(
    r"no conversation found with session id"
    r"|--resume requires a valid session id"
    r"|does not match any session"
    r"|no rollout found for thread"
    r'|conversation\s+"[^"]*"\s+not found'
    r"|conversation\s+\S+\s+not found"
    r"|(?:session|conversation|thread)\s+(?:id\s+)?(?:not found|expired|invalid)"
    r"|invalid\s+(?:session|conversation|thread)(?:\s+id)?"
)


# MXC ends the run at the deadline and cleans up; the outer job is only a backstop.
_MXC_CLEANUP_SECONDS = 15.0


@dataclass(frozen=True, slots=True)
class BwrapWrap:
    """Bubblewrap binary and NUL-delimited --args options wrapping a SpawnPlan."""

    binary: str
    options: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", tuple(self.options))


@dataclass(frozen=True, slots=True)
class SpawnPlan:
    """Resolved process launch parameters, optional bwrap wrapper, and secrets.

    ``mxc`` marks a wxc-exec command, which ends the run at the deadline and reports its
    own errors.
    """

    argv: tuple[str, ...]
    env: Mapping[str, str]
    child_memrun_overrides: Mapping[str, str | None] = field(
        default_factory=lambda: MappingProxyType({})
    )
    cwd: Path | None = None
    bwrap: BwrapWrap | None = None
    mxc: bool = False
    secrets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        object.__setattr__(
            self,
            "child_memrun_overrides",
            MappingProxyType(dict(self.child_memrun_overrides)),
        )
        object.__setattr__(self, "secrets", tuple(dict.fromkeys(self.secrets)))


_AGY_CLAUDE_MODELS: Final[frozenset[str]] = frozenset(
    {"claude-opus-5-5", "claude-sonnet-5-5"}
)
_AGY_CLAUDE_EFFORTS: Final[frozenset[str]] = frozenset({"low", "medium", "high"})
_CLAUDE_OVERRIDE_ENV: Final[frozenset[str]] = frozenset(
    {"ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "CLAUDE_CONFIG_DIR"}
)

PlanFactory: TypeAlias = Callable[
    [str, str, str | None, PreparedLaunch | None], AbstractContextManager[SpawnPlan]
]


def prepare_runner_options(
    req: OneShotRequest,
    runner: str,
    prepared: PreparedLaunch | None,
    target_home: Path,
) -> tuple[bool, str, str, HookMount | None]:
    routed = runner != req.config.runner
    model = req.config.model.lower() if routed else req.config.model
    effort = req.config.effort.lower() if routed else req.config.effort
    agy_allowlist = runner == "agy" and isinstance(req.tools, AllowlistTools)
    gemini_mount = (
        find_home_mount(prepared, target_home, ".gemini") if agy_allowlist else None
    )
    if gemini_mount is not None and gemini_mount.rw:
        (Path(gemini_mount.src) / "antigravity-cli").mkdir(
            mode=0o700, parents=True, exist_ok=True
        )
    return routed, model, effort, gemini_mount


def _eligible_alternate_providers(
    req: OneShotRequest,
    *,
    runner: str,
    lane: LaunchLane,
    ephemeral: bool,
) -> tuple[str, ...]:
    pass_env = (
        req.workspace.pass_env if isinstance(req.workspace, SandboxWorkspace) else ()
    )
    override_keys = (
        set(req.config.extra_env) | set(req.config.secret_env) | set(pass_env)
    )
    if (
        runner == "claude"
        and ephemeral
        and not req.persist_session
        and req.resume_id is None
        and lane in ("call", "short")
        and req.system_prompt is None
        and isinstance(req.tools, FullTools)
        and req.config.binary_path is None
        and not (override_keys & _CLAUDE_OVERRIDE_ENV)
        and req.config.model.lower() in _AGY_CLAUDE_MODELS
        and req.config.effort.lower() in _AGY_CLAUDE_EFFORTS
    ):
        return ("agy",)
    return ()


def classify_error(text: str, *, resuming: bool = False) -> ErrorKind | None:
    lower = text.lower()
    if "bwrap: " in lower:
        return "sandbox_failed"
    if resuming and _SESSION_INVALID_RE.search(lower):
        return "session_invalid"
    for kind, words in _ERROR_WORDS:
        if any(word in lower for word in words):
            return kind
    if _BUSY_RE.search(lower):
        return "model_busy"
    return None


_BWRAP_PROBE_TIMEOUT_S = 5.0


def bwrap_usable(bwrap_path: str, env: Mapping[str, str]) -> bool:
    """Return whether ``bwrap_path`` can run a trivial command under ``env``."""
    true_bin = shutil.which("true", path=env.get("PATH")) or shutil.which("true")
    probe_cmd = [true_bin] if true_bin is not None else [sys.executable, "-c", ""]
    try:
        outcome = run_process(
            [bwrap_path, "--dev-bind", "/", "/", "--", *probe_cmd],
            stdin=b"",
            env=env,
            timeout_seconds=_BWRAP_PROBE_TIMEOUT_S,
        )
    except (OSError, ProcError):
        return False
    return not outcome.timed_out and outcome.returncode == 0


def _find_sandbox_program() -> str:
    if IS_WINDOWS:
        return find_wxc_exec()
    found = shutil.which("bwrap")
    if found is None:
        raise ConfigError("bwrap not found")
    return os.path.abspath(found)


def set_claude_cache_env(config: LaunchConfig, env: dict[str, str]) -> None:
    """Select `config.prompt_caching` in the `env` of `claude`; `True` keeps the inherited choice."""
    if config.prompt_caching is True:
        return
    names: dict[bool | str, str] = {
        False: "DISABLE_PROMPT_CACHING",
        "5m": "FORCE_PROMPT_CACHING_5M",
        "1h": "ENABLE_PROMPT_CACHING_1H",
    }
    # DISABLE wins over FORCE, and FORCE over ENABLE, so an inherited one could hide the choice.
    for name in names.values():
        env.pop(name, None)
    env[names[config.prompt_caching]] = "1"


def resolve_binary(
    runner: str,
    binary_path: Path | None,
    *,
    path: str | None = None,
    sandboxed: bool = False,
) -> str:
    variable = f"AGENTKIT_{runner.upper()}_BIN"
    named = os.environ.get(variable) if sandboxed or IS_WINDOWS else None
    try:
        found = (
            str(binary_path.expanduser())
            if binary_path is not None
            else named or find_program(runner, path)
        )
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc
    if IS_WINDOWS and (found is None or not found.lower().endswith(".exe")):
        raise ConfigError(
            f"{runner}.exe not found: a script launcher ({found or runner + '.cmd'}) cannot"
            f" be used; set {variable} to the {runner}.exe file"
        )
    if found is None:
        raise ConfigError(f"{runner} not found")
    program = os.path.abspath(found)
    if sandboxed:
        program = os.path.realpath(program)
    try:
        info = os.stat(program)
    except OSError as exc:
        raise ConfigError(f"runner binary is not a file: {found}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ConfigError(f"runner binary is not a file: {found}")
    return program


def finish_builtin(
    runner: str,
    outcome: ProcOutcome,
    *,
    started: float,
    timeout_seconds: float,
    memory_limit_mb: int,
    home_isolated: bool,
    secrets: Sequence[str] = (),
    resume_id: str | None = None,
    mxc: bool = False,
    required_mcp_servers: Sequence[str] = (),
) -> RunnerResult:
    elapsed = int((time.monotonic() - started) * 1000)
    stderr = outcome.stderr
    transcript = outcome.stdout + (b"\n--- stderr ---\n" + stderr if stderr else b"")
    make_result = functools.partial(
        RunnerResult,
        home_isolated=home_isolated,
        transcript=transcript,
        secrets=secrets,
        duration_ms=elapsed,
        peak_memory_mb=outcome.peak_memory_mb,
    )

    def _setup_failed(parsed_out: ParsedOutput) -> RunnerResult:
        parsed_sid = "" if parsed_out.invalid_session_id else parsed_out.session_id
        err_text = stderr.decode("utf-8", "replace").strip()
        msg = "\n".join(
            dict.fromkeys(p for p in (parsed_out.error_message, err_text) if p)
        )
        return make_result(
            error_kind="setup_failed",
            error_message=msg,
            usage=parsed_out.usage,
            native_session_id=parsed_sid,
        )

    mxc_error = read_mxc_error(stderr) if mxc else None
    if outcome.timed_out or mxc_error == "timed_out":
        if runner == "claude" and outcome.stdout:
            early = parse_output(
                runner, outcome.stdout, required_mcp_servers=required_mcp_servers
            )
            if early.error_kind == "setup_failed":
                return _setup_failed(early)
        return make_result(
            error_kind="timed_out",
            error_message=f"timed out after {timeout_seconds:g}s",
        )
    if outcome.memory_exceeded:
        return make_result(
            error_kind="memory_limit",
            error_message=f"exceeded {memory_limit_mb} MB memory limit",
        )
    parsed = parse_output(
        runner, outcome.stdout, required_mcp_servers=required_mcp_servers
    )
    if parsed.error_kind == "setup_failed":
        return _setup_failed(parsed)
    sid = "" if parsed.invalid_session_id else parsed.session_id
    if (
        runner == "codex"
        and resume_id is not None
        and parsed.session_id is not None
        and parsed.session_id.lower() != resume_id.lower()
    ):
        return make_result(
            error_kind="session_invalid",
            error_message=(
                f"codex started new thread {parsed.session_id}"
                f" instead of resuming {resume_id}"
            ),
            usage=parsed.usage,
            native_session_id=None,
        )
    if outcome.returncode == 0 and parsed.error_kind is None:
        return make_result(
            reply=parsed.reply,
            usage=parsed.usage,
            native_session_id=sid,
        )
    stderr_text = stderr.decode("utf-8", "replace").strip()
    noise = parsed.error_kind == "invalid_output" and stderr_text
    parts = ("" if noise else parsed.error_message, stderr_text)
    detail = "\n".join(dict.fromkeys(p for p in parts if p))
    kind = "sandbox_failed" if mxc_error is not None else parsed.error_kind
    if kind not in ("timed_out", "sandbox_failed"):
        reported = kind if kind == "cli_reported_error" else None
        nonzero = "cli_exit_nonzero" if outcome.returncode != 0 else None
        classified = classify_error(detail, resuming=resume_id is not None)
        kind = classified or reported or nonzero or kind or "runner_error"
    return make_result(
        error_kind=kind,
        error_message=detail or f"exit {outcome.returncode}",
        usage=parsed.usage,
        native_session_id=sid,
    )


def _execute_plan(
    plan: SpawnPlan,
    *,
    stdin: bytes,
    timeout_seconds: float,
    memory_limit_mb: int,
    on_stdout_line: StdoutLineCallback | None = None,
) -> ProcOutcome:
    run = functools.partial(
        run_process,
        stdin=stdin,
        env=plan.env,
        child_memrun_overrides=plan.child_memrun_overrides,
        cwd=plan.cwd,
        timeout_seconds=timeout_seconds + (_MXC_CLEANUP_SECONDS if plan.mxc else 0),
        memory_limit_mb=memory_limit_mb,
        on_stdout_line=on_stdout_line,
    )
    if plan.bwrap is not None:
        with tempfile.TemporaryFile() as options:
            fd = write_bwrap_args(options, plan.bwrap.options)
            return run(
                [plan.bwrap.binary, "--args", str(fd), "--", *plan.argv],
                pass_fds=(fd,),
            )
    return run(plan.argv)


def run_builtin(
    req: OneShotRequest,
    *,
    runner: str,
    home_isolated: bool,
    memory_limit_mb: int,
    mode: HookMode,
    lane: LaunchLane,
    ephemeral: bool,
    cwd_for_hook: str,
    plan_spawn: PlanFactory,
    target_home: str | None = None,
    early_secrets: Sequence[str] = (),
    binary_search_path: str | None = None,
) -> RunnerResult:
    started = time.monotonic()
    sandboxed = mode == "sandbox"
    secrets: tuple[str, ...] = tuple(dict.fromkeys(early_secrets))

    def fail(kind: ErrorKind, message: str) -> RunnerResult:
        elapsed = int((time.monotonic() - started) * 1000)
        return RunnerResult(
            error_kind=kind,
            error_message=message,
            home_isolated=home_isolated,
            secrets=secrets,
            duration_ms=elapsed,
        )

    try:
        program = resolve_binary(
            runner,
            req.config.binary_path,
            path=binary_search_path,
            sandboxed=sandboxed,
        )
        sandbox_program = _find_sandbox_program() if sandboxed else None
    except ConfigError as exc:
        return fail("setup_failed", str(exc))

    alternate_programs: dict[str, str] = {}
    for candidate in _eligible_alternate_providers(
        req, runner=runner, lane=lane, ephemeral=ephemeral
    ):
        try:
            alternate_programs[candidate] = resolve_binary(
                candidate,
                None,
                path=binary_search_path,
                sandboxed=sandboxed,
            )
        except ConfigError:
            continue
    alternate_providers = tuple(alternate_programs)

    hook_env = {**os.environ, **req.config.extra_env}
    try:
        with launch_lease(
            session_id=req.call_id,
            provider=runner,
            lane=lane,
            model=req.config.model,
            cwd=cwd_for_hook,
            mode=mode,
            target_home=target_home,
            ephemeral=ephemeral,
            expire_idle=req.expire_idle,
            resume_id=req.resume_id,
            alternate_providers=alternate_providers,
            timeout_seconds=req.timeout_seconds,
            env=hook_env,
        ) as lease:
            effective_runner = runner
            effective_program = program
            if lease.prepared is not None and lease.prepared.provider is not None:
                chosen = lease.prepared.provider
                if chosen != runner:
                    if chosen not in alternate_programs:
                        lease.result = fail(
                            "setup_failed",
                            f"launch hook returned disallowed provider {chosen!r}",
                        )
                        return lease.result
                    effective_runner = chosen
                    effective_program = alternate_programs[chosen]
            start_label = "sandbox" if home_isolated else effective_runner
            required_mcp_servers: tuple[str, ...] = (
                tuple(active_server_tools(req.tools))
                if effective_runner == "claude"
                and isinstance(req.tools, AllowlistTools)
                else ()
            )
            on_stdout_line = (
                claude_mcp_init_watcher(required_mcp_servers)
                if required_mcp_servers
                else None
            )
            try:
                with plan_spawn(
                    effective_runner,
                    effective_program,
                    sandbox_program,
                    lease.prepared,
                ) as plan:
                    if plan.secrets:
                        secrets = tuple(dict.fromkeys((*secrets, *plan.secrets)))
                    outcome = _execute_plan(
                        plan,
                        stdin=req.prompt.encode("utf-8"),
                        timeout_seconds=req.timeout_seconds,
                        memory_limit_mb=memory_limit_mb,
                        on_stdout_line=on_stdout_line,
                    )
            except InvalidResumeError as exc:
                lease.result = fail("session_invalid", str(exc))
                return lease.result
            except ConfigError as exc:
                lease.result = fail("setup_failed", str(exc))
                return lease.result
            except (OSError, RuntimeError, ProcError) as exc:
                lease.result = fail(
                    "setup_failed", f"cannot start {start_label}: {exc}"
                )
                return lease.result
            lease.result = finish_builtin(
                effective_runner,
                outcome,
                started=started,
                timeout_seconds=req.timeout_seconds,
                memory_limit_mb=memory_limit_mb,
                home_isolated=home_isolated,
                secrets=secrets,
                resume_id=req.resume_id,
                mxc=plan.mxc,
                required_mcp_servers=required_mcp_servers,
            )
            return lease.result
    except LaunchHookError as exc:
        return fail(exc.error_kind, exc.message)
