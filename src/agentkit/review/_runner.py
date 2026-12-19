"""Single-attempt execution bridge over agentkit's sandbox launcher and custom runners."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

import agentkit.agent
from agentkit.agent import (
    DEFAULT_SANDBOX_CWD,
    FULL_TOOLS,
    AllowlistTools,
    CallResult,
    CustomRunner,
    LaunchConfig,
    OneShotRequest,
    RunnerKind,
    RunnerResult,
    SandboxWorkspace,
    SecretScrubber,
    auth_file_secrets,
)

from agentkit.review import (
    BUILT_IN_RUNNERS,
    MAX_PROMPT_BYTES,
    ConfigError,
    RunnerFn,
    RunnerSpec,
    SeatProfile,
    SeatRequest,
    SeatResult,
)

_LOAD_LOCK = threading.Lock()
_LOADED_RUNNERS: dict[tuple[Path, str], RunnerFn] = {}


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


def validate_mounts(
    mounts: Mapping[PurePosixPath, Path],
) -> Mapping[PurePosixPath, Path]:
    """Validate that mount targets are absolute, normalized, reserved-free, and disjoint."""
    try:
        return agentkit.agent.validate_mounts(mounts)
    except agentkit.agent.ConfigError as exc:
        raise ConfigError(str(exc)) from exc


def build_mounts_map(
    entries: Sequence[tuple[PurePosixPath, Path]],
) -> Mapping[PurePosixPath, Path]:
    """Reject duplicate targets and return a validated read-only mount mapping."""
    try:
        return agentkit.agent.build_mounts_map(entries)
    except agentkit.agent.ConfigError as exc:
        raise ConfigError(str(exc)) from exc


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
    real_file = Path(os.path.realpath(spec.file))
    key = (real_file, spec.func)
    with _LOAD_LOCK:
        cached = _LOADED_RUNNERS.get(key)
        if cached is not None:
            return cached
        if not real_file.is_file():
            raise ConfigError(f"runner file not found: {spec.file}")
        mod_name = f"agentkit_review_runner_{abs(hash(key))}"
        module_spec = importlib.util.spec_from_file_location(mod_name, real_file)
        if module_spec is None or module_spec.loader is None:
            raise ConfigError(f"cannot load Python runner from {spec.file}")
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except Exception as exc:
            raise ConfigError(f"failed loading runner {spec.file}: {exc}") from exc
        fn = getattr(module, spec.func, None)
        if not callable(fn):
            raise ConfigError(
                f"runner {spec.file} does not define callable {spec.func!r}"
            )
        _LOADED_RUNNERS[key] = fn
        return fn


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
        elif name not in _BUILTIN_RUNNER_MAP:
            raise ConfigError(f"unknown runner {name!r}")


_ERROR_KIND_MAP: Mapping[str, agentkit.agent.ErrorKind] = {
    "setup_failed": "setup_failed",
    "sandbox_failed": "sandbox_failed",
    "timed_out": "timed_out",
    "memory_limit": "memory_limit",
    "input_too_large": "input_too_large",
    "quota_exhausted": "quota_exhausted",
    "model_busy": "model_busy",
    "cli_exit_nonzero": "cli_exit_nonzero",
    "cli_reported_error": "cli_reported_error",
    "invalid_output": "invalid_output",
    "empty_reply": "invalid_output",
    "runner_error": "runner_error",
}


def _adapt_custom_runner(
    *,
    name: str,
    fn: RunnerFn,
    seat: SeatProfile,
    attempt: int,
    mounts: Mapping[PurePosixPath, Path],
    cwd: PurePosixPath,
    scratch_dir: Path,
) -> CustomRunner:
    # CustomRunner names cannot collide with agentkit built-in names when overriding one.
    runner_name = f"override-{name}" if name in BUILT_IN_RUNNERS else name

    def _call(req: OneShotRequest) -> RunnerResult:
        if not isinstance(req.workspace, SandboxWorkspace):
            return RunnerResult(
                error_kind="setup_failed",
                error_message="agentkit review requires a SandboxWorkspace",
            )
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
            err_kind: agentkit.agent.ErrorKind | None = _ERROR_KIND_MAP.get(
                res.error_kind, "runner_error"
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

    try:
        return CustomRunner(name=runner_name, fn=_call)
    except agentkit.agent.ConfigError as exc:
        raise ConfigError(str(exc)) from exc


_BUILTIN_RUNNER_MAP: Mapping[str, RunnerKind] = {
    "claude": "claude",
    "codex": "codex",
    "agy": "agy",
}

_SEAT_LAUNCH_LANE: Final = "short"


def _accepts_kwarg(fn: Callable[..., object], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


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
    ledger_path: Path | None = None,
    scrubber: SecretScrubber | None = None,
    tool_free: bool = False,
    max_prompt_bytes: int = MAX_PROMPT_BYTES,
) -> CallResult:
    """Dispatch one attempt through agentkit.agent.run() and record it to ledger_path when set."""
    check_prompt_size(prompt, max_bytes=max_prompt_bytes)
    validated_mounts = validate_mounts(mounts)
    if (
        not cwd.is_absolute()
        or ".." in cwd.parts
        or "\0" in str(cwd)
        or (
            cwd != DEFAULT_SANDBOX_CWD
            and not any(cwd.is_relative_to(t) for t in validated_mounts)
        )
    ):
        raise ConfigError(f"cwd {cwd} is outside mounted paths")

    name = seat.runner
    custom_fn = (
        runner_override[name]
        if runner_override is not None and name in runner_override
        else (
            load_custom_runner(custom_runners[name]) if name in custom_runners else None
        )
    )
    if custom_fn is not None:
        runner: RunnerKind | CustomRunner = _adapt_custom_runner(
            name=name,
            fn=custom_fn,
            seat=seat,
            attempt=attempt,
            mounts=validated_mounts,
            cwd=cwd,
            scratch_dir=scratch_dir,
        )
        opts = BuiltinHarnessOptions()
    else:
        builtin = _BUILTIN_RUNNER_MAP.get(name)
        if builtin is None:
            raise ConfigError(f"unknown runner {name!r}")
        runner = builtin
        opts = (harness_options or {}).get(name, BuiltinHarnessOptions())

    # Built-in CLIs always start in empty /work so they never auto-load repo configs from cwd.
    sandbox_cwd = cwd if custom_fn is not None else DEFAULT_SANDBOX_CWD
    try:
        if _accepts_kwarg(LaunchConfig, "lane"):
            config = LaunchConfig(
                runner=runner,
                model=seat.model,
                effort=seat.effort,
                timeout_seconds=timeout_seconds,
                secret_env=opts.secret_env,
                lane=_SEAT_LAUNCH_LANE,
            )
        else:
            config = LaunchConfig(
                runner=runner,
                model=seat.model,
                effort=seat.effort,
                timeout_seconds=timeout_seconds,
                secret_env=opts.secret_env,
            )
        # Inline tool-free runs stay in the bwrap sandbox with empty mounts and no tools.
        ws_mounts = {} if (tool_free and custom_fn is None) else validated_mounts
        tools = (
            AllowlistTools(allow_readonly_builtins=False) if tool_free else FULL_TOOLS
        )
        workspace = SandboxWorkspace(
            mounts=ws_mounts,
            cwd=sandbox_cwd,
            scratch_dir=scratch_dir,
            auth_files=opts.auth_files,
            pass_env=opts.pass_env,
            memory_limit_mb=memory_limit_mb,
        )
        return agentkit.agent.run(
            prompt,
            config=config,
            workspace=workspace,
            tools=tools,
            source="agentkit-review",
            tags=tags,
            ledger_path=ledger_path,
            scrubber=scrubber,
        )
    except agentkit.agent.ConfigError as exc:
        raise ConfigError(str(exc)) from exc
