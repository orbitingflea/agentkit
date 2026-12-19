# Shared turn validation, custom runner dispatch, and ledger recording.

from __future__ import annotations

import logging
import os
import time
import traceback
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from agentkit.agent._errors import ConfigError, LedgerError
from agentkit.agent._parse import sanitize_session_id
from agentkit.agent._scrub import SecretScrubber
from agentkit.agent._store import DEFAULT_LEDGER, _Default, save_call
from agentkit.agent._types import (
    AllowlistTools,
    CallRecord,
    CallResult,
    CustomRunner,
    FullTools,
    LaunchConfig,
    OneShotRequest,
    RunnerKind,
    RunnerResult,
    TokenUsage,
    Tools,
    ToolsKind,
    WorkspaceKind,
    _check_name,
)

MAX_ERROR_CHARS = 2_000
_log = logging.getLogger("agentkit")


class _RunnerCrashed(Exception):
    pass


def call_custom(
    runner: CustomRunner, req: OneShotRequest, scrub: SecretScrubber
) -> RunnerResult:
    # Any exception from caller code becomes a runner_error result; the debug log
    # carries only the scrubbed traceback.
    started = time.monotonic()
    try:
        try:
            result = runner.fn(req)
        except Exception as exc:
            trace = scrub.scrub_text("".join(traceback.format_exception(exc)))
            _log.debug("custom runner %s failed:\n%s", runner.name, trace)
            raise _RunnerCrashed(f"{type(exc).__name__}: {exc}") from exc
    except _RunnerCrashed as crashed:
        message = str(crashed)
    else:
        if isinstance(result, RunnerResult):
            return result
        message = f"custom runner returned {type(result).__name__}, not RunnerResult"
    elapsed = int((time.monotonic() - started) * 1000)
    return RunnerResult(
        error_kind="runner_error", error_message=message, duration_ms=elapsed
    )


def check_common(
    config: object,
    tools: object,
    ledger_path: object,
    scrubber: object,
    store_prompt: object,
) -> None:
    if not isinstance(config, LaunchConfig):
        raise ConfigError("config must be a LaunchConfig")
    if not isinstance(tools, (FullTools, AllowlistTools)):
        raise ConfigError("tools must be FullTools or AllowlistTools")
    if ledger_path not in (None, DEFAULT_LEDGER) and not isinstance(ledger_path, Path):
        raise ConfigError("ledger_path must be a Path, DEFAULT_LEDGER, or None")
    if scrubber is not None and not isinstance(scrubber, SecretScrubber):
        raise ConfigError("scrubber must be a SecretScrubber or None")
    if not isinstance(store_prompt, bool):
        raise ConfigError("store_prompt must be a bool")


def check_system_prompt(
    system_prompt: object, runner: RunnerKind | CustomRunner
) -> None:
    if system_prompt is None:
        return
    _check_name(system_prompt, "system_prompt", empty_ok=True)
    if isinstance(runner, str) and runner != "claude":
        raise ConfigError(f"runner {runner!r} does not support system_prompt")


def clean_session_id(raw: str | None, scrub: SecretScrubber) -> str | None:
    sid = sanitize_session_id(raw)
    if sid is not None and scrub.scrub_text(sid) != sid:
        return None
    return sid


def prepare_env(config: LaunchConfig, scrub: SecretScrubber) -> dict[str, str]:
    env = {**os.environ, **config.extra_env}
    scrub.add(env[key] for key in config.secret_env if key in env)
    return env


def tools_kind(tools: Tools) -> ToolsKind:
    return "allowlist" if isinstance(tools, AllowlistTools) else "full"


def build_record(
    *,
    call_id: str,
    prompt: str,
    config: LaunchConfig,
    workspace_kind: WorkspaceKind,
    tools_kind: ToolsKind,
    source: str,
    tags: Mapping[str, str],
    scrub: SecretScrubber,
    result: RunnerResult,
    elapsed: int,
    usage: TokenUsage,
    sid: str | None,
) -> CallRecord:
    scrub.add(result.secrets)
    runner = config.runner
    reply = None if result.reply is None else scrub.scrub_text(result.reply)
    return CallRecord(
        call_id=call_id,
        written=datetime.now(UTC),
        duration_ms=result.duration_ms or elapsed,
        source=source,
        tags=tags,
        runner=runner.name if isinstance(runner, CustomRunner) else runner,
        model=config.model,
        effort=config.effort,
        workspace_kind=workspace_kind,
        tools_kind=tools_kind,
        status="ok" if result.error_kind is None else "error",
        error_kind=result.error_kind,
        error_message=scrub.scrub_text(result.error_message)[:MAX_ERROR_CHARS],
        usage=usage,
        home_isolated=result.home_isolated,
        native_session_id=clean_session_id(sid, scrub),
        prompt=scrub.scrub_text(prompt),
        reply=reply,
        transcript=scrub.scrub_bytes(result.transcript),
        peak_memory_mb=result.peak_memory_mb,
    )


def record_and_save(
    *,
    call_id: str,
    prompt: str,
    config: LaunchConfig,
    workspace_kind: WorkspaceKind,
    tools_kind: ToolsKind,
    source: str,
    tags: Mapping[str, str],
    ledger_path: Path | Literal[_Default.LEDGER] | None,
    scrub: SecretScrubber,
    result: RunnerResult,
    elapsed: int,
    usage: TokenUsage,
    sid: str | None,
    store_prompt: bool = True,
) -> CallResult:
    record = build_record(
        call_id=call_id,
        prompt=prompt,
        config=config,
        workspace_kind=workspace_kind,
        tools_kind=tools_kind,
        source=source,
        tags=tags,
        scrub=scrub,
        result=result,
        elapsed=elapsed,
        usage=usage,
        sid=sid,
    )
    if ledger_path is None:
        return CallResult(record)
    to_save = record if store_prompt else replace(record, prompt=None)
    try:
        save_call(to_save, ledger_path=ledger_path, scrubber=scrub)
    except LedgerError as exc:
        return CallResult(record, ledger_error=str(exc))
    return CallResult(record)
