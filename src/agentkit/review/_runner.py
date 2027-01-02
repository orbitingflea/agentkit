"""Single-attempt execution bridge over agentkit's launchers and custom runners."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import cast, get_args

import agentkit.agent
from agentkit._runner import load_custom_runner as _load_custom_runner
from agentkit.agent import (
    DEFAULT_SANDBOX_CWD,
    FULL_TOOLS,
    AllowlistTools,
    CallRecord,
    CallResult,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    OneShotRequest,
    RunnerKind,
    RunnerResult,
    SandboxWorkspace,
    SecretScrubber,
    TokenUsage,
    Tools,
    Workspace,
    auth_file_secrets,
)
from agentkit.review import (
    BUILT_IN_RUNNERS,
    MAX_PROMPT_BYTES,
    ConfigError,
    ErrorKind,
    RunnerFn,
    RunnerSpec,
    SeatProfile,
    SeatRequest,
    SeatResult,
)
from agentkit.review._inspect import (
    SERVER_NAME,
    TOOL_NAMES,
    server_launch,
)


@dataclass(frozen=True, slots=True)
class BuiltinHarnessOptions:
    """Host environment allowlist and credential files for one built-in runner."""

    pass_env: tuple[str, ...] = ()
    secret_env: tuple[str, ...] = ()
    auth_files: tuple[Path, ...] = ()


def initial_scrubber(
    harnesses: Mapping[str, BuiltinHarnessOptions],
) -> SecretScrubber:
    """Seed a SecretScrubber with every harness's secret_env and auth_files."""
    secrets = [
        val
        for harness in harnesses.values()
        for key in harness.secret_env
        if (val := os.environ.get(key))
    ]
    for harness in harnesses.values():
        for auth in harness.auth_files:
            with contextlib.suppress(OSError, RuntimeError):
                expanded = auth.expanduser()
                if expanded.is_file():
                    secrets.extend(auth_file_secrets(expanded.read_bytes()))
    return SecretScrubber(secrets)


def check_prompt_size(prompt: str, *, max_bytes: int = MAX_PROMPT_BYTES) -> bytes:
    """Encode prompt as UTF-8 and reject prompts exceeding max_bytes (default 100 KB)."""
    try:
        encoded = prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ConfigError(f"prompt is not valid UTF-8: {exc}") from exc
    if len(encoded) > max_bytes:
        raise ConfigError(
            f"prompt size {len(encoded)} bytes exceeds {max_bytes}-byte limit"
        )
    return encoded


def load_custom_runner(spec: RunnerSpec) -> RunnerFn:
    """Dynamically load a trusted custom runner callable via spec_from_file_location."""
    return _load_custom_runner(spec, error_cls=ConfigError)


def runner_mounts_workspace(
    runner_name: str,
    custom_runners: Mapping[str, RunnerSpec],
    runner_override: Mapping[str, RunnerFn] | None = None,
    *,
    tool_free: bool = False,
) -> bool:
    """Return whether a runner attempt receives workspace mounts (including /code)."""
    if not tool_free:
        return True
    return runner_name in custom_runners or (
        runner_override is not None and runner_name in runner_override
    )


def preflight_runners(
    seats: Iterable[SeatProfile],
    custom_runners: Mapping[str, RunnerSpec],
    runner_override: Mapping[str, RunnerFn] | None = None,
) -> None:
    """Validate and load every custom runner referenced by seats before staging."""
    seen: set[str] = set()
    for seat in seats:
        name = seat.runner
        if name in seen or (runner_override is not None and name in runner_override):
            continue
        seen.add(name)
        if name in custom_runners:
            load_custom_runner(custom_runners[name])
        elif name not in BUILT_IN_RUNNERS:
            raise ConfigError(f"unknown runner {name!r}")


_REVIEW_ERROR_KINDS: frozenset[str] = frozenset(get_args(ErrorKind)) - {"empty_reply"}


def _adapt_custom_runner(
    *,
    name: str,
    fn: RunnerFn,
    seat: SeatProfile,
    attempt: int,
    cwd: PurePosixPath,
    scratch_dir: Path,
) -> CustomRunner:
    # CustomRunner names cannot collide with agentkit built-in names when overriding one.
    runner_name = f"override-{name}" if name in BUILT_IN_RUNNERS else name

    def _call(req: OneShotRequest) -> RunnerResult:
        assert isinstance(req.workspace, SandboxWorkspace)
        scratch_dir.mkdir(parents=True, exist_ok=True)
        seat_req = SeatRequest(
            call_id=req.call_id,
            attempt=attempt,
            seat=seat,
            mounts=req.workspace.mounts,
            cwd=cwd,
            prompt=req.prompt,
            timeout_seconds=req.timeout_seconds,
            memory_limit_mb=req.workspace.memory_limit_mb,
            scratch_dir=scratch_dir,
        )
        t0 = time.monotonic()
        res: object = fn(seat_req)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if not isinstance(res, SeatResult):
            return RunnerResult(
                error_kind="runner_error",
                error_message=(
                    f"custom runner {name!r} returned {type(res).__name__}, expected SeatResult"
                ),
                duration_ms=elapsed_ms,
            )
        duration = res.duration_ms if res.duration_ms > 0 else elapsed_ms
        if res.error_kind is not None:
            err_kind: agentkit.agent.ErrorKind | None = (
                "invalid_output"
                if res.error_kind == "empty_reply"
                else (
                    cast(agentkit.agent.ErrorKind, res.error_kind)
                    if res.error_kind in _REVIEW_ERROR_KINDS
                    else "runner_error"
                )
            )
            err_msg, reply = res.error_message, None
        elif res.reply is None:
            err_kind = "invalid_output"
            err_msg, reply = res.error_message or "empty reply", None
        else:
            err_kind, err_msg, reply = None, "", res.reply
        return RunnerResult(
            reply=reply,
            error_kind=err_kind,
            error_message=err_msg,
            transcript=res.transcript,
            secrets=res.secrets,
            duration_ms=duration,
        )

    return CustomRunner(name=runner_name, fn=_call)


def inspection_tools(
    mounts: Mapping[PurePosixPath, Path], *, sandbox: bool = True
) -> tuple[AllowlistTools, dict[PurePosixPath, Path]]:
    """Allow only the read-only code and Git tools, without a shell or built-in tools.

    Also returns the extra mounts that these tools need inside a sandbox.
    """
    command, extra_mounts = server_launch(mounts, sandbox=sandbox)
    tools = AllowlistTools(
        mcp_servers={SERVER_NAME: McpServer(command)},
        allowed_mcp_tools=tuple(f"{SERVER_NAME}/{name}" for name in TOOL_NAMES),
        allow_readonly_builtins=False,
    )
    return tools, extra_mounts


def _setup_failed_result(
    *,
    seat: SeatProfile,
    prompt: str,
    tags: Mapping[str, str] | None,
    scrubber: SecretScrubber | None,
    opts: BuiltinHarnessOptions,
    sandbox: bool,
    message: str,
) -> CallResult:
    scrub = scrubber if scrubber is not None else SecretScrubber()
    scrub.add(val for key in opts.secret_env if (val := os.environ.get(key)))
    return CallResult(
        CallRecord(
            call_id=uuid.uuid4().hex,
            written=datetime.now(UTC),
            duration_ms=0,
            source="agentkit-review",
            tags={} if tags is None else tags,
            runner=seat.runner,
            model=seat.model,
            effort=seat.effort,
            workspace_kind="sandbox" if sandbox else "host",
            tools_kind="allowlist",
            status="error",
            error_kind="setup_failed",
            error_message=scrub.scrub_text(message)[:2_000],
            usage=TokenUsage(),
            home_isolated=sandbox,
            native_session_id=None,
            prompt=scrub.scrub_text(prompt),
            reply=None,
            transcript=b"",
        )
    )


def run_attempt(
    *,
    seat: SeatProfile,
    attempt: int,
    mounts: Mapping[PurePosixPath, Path],
    cwd: PurePosixPath,
    prompt: str,
    timeout_seconds: float,
    memory_limit_mb: int,
    scratch_dir: Path,
    custom_runners: Mapping[str, RunnerSpec],
    runner_override: Mapping[str, RunnerFn] | None = None,
    harness_options: Mapping[str, BuiltinHarnessOptions] | None = None,
    tags: Mapping[str, str] | None = None,
    scrubber: SecretScrubber | None = None,
    tool_free: bool = False,
    sandbox: bool = True,
) -> CallResult:
    """Dispatch one attempt through agentkit.agent.run() without writing to a ledger.

    With ``sandbox=False``, built-in runners start directly on the host, limited only by
    their tools. Custom runners isolate themselves and ignore it.
    """
    name = seat.runner
    custom_fn = (
        runner_override[name]
        if runner_override is not None and name in runner_override
        else (
            load_custom_runner(custom_runners[name]) if name in custom_runners else None
        )
    )
    if custom_fn is None and name not in BUILT_IN_RUNNERS:
        raise ConfigError(f"unknown runner {name!r}")

    # Built-in CLIs always start in an empty folder so they never auto-load repo configs from cwd.
    sandbox_cwd = cwd if custom_fn is not None else DEFAULT_SANDBOX_CWD
    try:
        if custom_fn is not None:
            runner: RunnerKind | CustomRunner = _adapt_custom_runner(
                name=name,
                fn=custom_fn,
                seat=seat,
                attempt=attempt,
                cwd=cwd,
                scratch_dir=scratch_dir,
            )
            opts = BuiltinHarnessOptions()
        else:
            runner = cast(RunnerKind, name)
            opts = (harness_options or {}).get(name, BuiltinHarnessOptions())
        config = LaunchConfig(
            runner=runner,
            model=seat.model,
            effort=seat.effort,
            timeout_seconds=timeout_seconds,
            secret_env=opts.secret_env,
            lane="short",
        )
        # Inline tool-free runs keep the same workspace with empty mounts and no tools.
        ws_mounts = (
            mounts
            if runner_mounts_workspace(
                name, custom_runners, runner_override, tool_free=tool_free
            )
            else {}
        )
        tools: Tools = FULL_TOOLS
        setup_error: str | None = None
        if tool_free:
            tools = AllowlistTools(allow_readonly_builtins=False)
        elif custom_fn is None:
            try:
                tools, server_mounts = inspection_tools(mounts, sandbox=sandbox)
                ws_mounts = {**mounts, **server_mounts}
            except FileNotFoundError as exc:
                setup_error = str(exc)
        with contextlib.ExitStack() as cleanup:
            workspace: Workspace | None = None
            if custom_fn is not None or sandbox:
                workspace = SandboxWorkspace(
                    mounts=ws_mounts,
                    cwd=sandbox_cwd,
                    scratch_dir=scratch_dir,
                    auth_files=opts.auth_files,
                    pass_env=opts.pass_env,
                    memory_limit_mb=memory_limit_mb,
                )
            else:
                try:
                    scratch_dir.mkdir(parents=True, exist_ok=True)
                    work_dir = Path(
                        cleanup.enter_context(
                            tempfile.TemporaryDirectory(
                                prefix="agentkit-work-", dir=scratch_dir
                            )
                        )
                    )
                except OSError as exc:
                    setup_error = setup_error or f"cannot create host workspace: {exc}"
                else:
                    workspace = HostWorkspace(
                        work_dir,
                        writable=False,
                        memory_limit_mb=memory_limit_mb,
                    )
            if setup_error is not None or workspace is None:
                return _setup_failed_result(
                    seat=seat,
                    prompt=prompt,
                    tags=tags,
                    scrubber=scrubber,
                    opts=opts,
                    sandbox=sandbox,
                    message=setup_error or "cannot create host workspace",
                )
            return agentkit.agent.run(
                prompt,
                config=config,
                workspace=workspace,
                tools=tools,
                source="agentkit-review",
                tags=tags,
                ledger_path=None,
                scrubber=scrubber,
            )
    except agentkit.agent.ConfigError as exc:
        raise ConfigError(str(exc)) from exc
