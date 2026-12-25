# Resumable multi-turn host Session with per-turn ledger recording.

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

from agentkit.agent._errors import ConfigError
from agentkit.agent._host import run_host
from agentkit.agent._limits import (
    check_input_limit,
    next_context_tokens,
    resolve_max_input_tokens,
)
from agentkit.agent._parse import sanitize_session_id
from agentkit.agent._scrub import SecretScrubber
from agentkit.agent._store import DEFAULT_LEDGER, _Default
from agentkit.agent._turn import (
    call_custom,
    check_common,
    check_system_prompt,
    clean_session_id,
    prepare_env,
    record_and_save,
    tools_kind,
)
from agentkit.agent._types import (
    FULL_TOOLS,
    CallResult,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    LaunchLane,
    OneShotRequest,
    RunnerKind,
    RunnerResult,
    TokenUsage,
    Tools,
    _check_count,
    _check_name,
    _check_type,
    check_tags,
)

_Hwm = tuple[int | None, int | None, int | None, int | None]
_EMPTY_HWM: _Hwm = (None, None, None, None)


def _hwm_seed(usage: TokenUsage) -> _Hwm:
    return (
        usage.input_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.output_tokens,
    )


def _hwm_delta(
    prev: _Hwm, raw: TokenUsage, *, unknown_unseeded: bool = False
) -> tuple[TokenUsage, _Hwm]:
    curr = _hwm_seed(raw)
    deltas: list[int | None] = []
    next_hwm: list[int | None] = []
    for old, value in zip(prev, curr):
        if value is None:
            deltas.append(None)
            next_hwm.append(old)
        elif old is None:
            deltas.append(None if unknown_unseeded else value)
            next_hwm.append(value)
        else:
            deltas.append(max(0, value - old))
            next_hwm.append(max(old, value))
    usage = TokenUsage(deltas[0], deltas[1], deltas[2], deltas[3], raw.context_tokens)
    return usage, (next_hwm[0], next_hwm[1], next_hwm[2], next_hwm[3])


class Session:
    """Logical multi-turn host conversation with per-turn ledger recording and no silent retries."""

    def __init__(
        self,
        config: LaunchConfig,
        workspace: HostWorkspace,
        tools: Tools = FULL_TOOLS,
        *,
        resume_id: str | None = None,
        source: str = "agentkit",
        tags: Mapping[str, str] | None = None,
        ledger_path: Path | Literal[_Default.LEDGER] | None = DEFAULT_LEDGER,
        scrubber: SecretScrubber | None = None,
        store_prompt: bool = True,
        system_prompt: str | None = None,
        prior_context_tokens: int = 0,
        lane: LaunchLane | None = None,
        expire_idle: bool = False,
    ) -> None:
        check_common(config, tools, ledger_path, scrubber, store_prompt)
        if lane is not None:
            config = replace(config, lane=lane)
        if not isinstance(workspace, HostWorkspace):
            raise ConfigError("Session requires a HostWorkspace")
        check_system_prompt(system_prompt, config.runner)
        _check_count(prior_context_tokens, "prior_context_tokens")
        if prior_context_tokens is None:
            raise ConfigError("prior_context_tokens must be a non-negative int")
        _check_name(source, "source")
        _check_type(expire_idle, bool, "expire_idle")
        frozen_tags = check_tags({} if tags is None else tags, "tags")
        clean_resume: str | None = None
        if resume_id is not None:
            clean_resume = sanitize_session_id(resume_id)
            if clean_resume is None:
                raise ConfigError(f"invalid resume_id: {resume_id!r}")
        if clean_resume is None and prior_context_tokens > 0:
            raise ConfigError("prior_context_tokens requires resume_id")
        self._config = config
        self._workspace = workspace
        self._tools = tools
        self._source = source
        self._tags = frozen_tags
        self._ledger_path = ledger_path
        self._scrubber = scrubber if scrubber is not None else SecretScrubber()
        self._store_prompt = store_prompt
        self._system_prompt = system_prompt
        self._expire_idle = expire_idle
        self._session_id: str | None = clean_resume
        self._turns = 0
        self._last_context_tokens: int | None = (
            prior_context_tokens if prior_context_tokens > 0 else None
        )
        self._allow_over_cap_probe: bool = False
        self._hwm_session: str | None = None
        self._hwm: _Hwm = _EMPTY_HWM
        self._hwm_attached: bool = False
        self._lock = threading.Lock()

    @property
    def session_id(self) -> str | None:
        """Active native CLI session ID passed to the next turn, or None when starting fresh."""
        return self._session_id

    @property
    def turns(self) -> int:
        """Number of completed (status ``'ok'``) turns run through this Session."""
        return self._turns

    def _next_session_id(
        self, result: RunnerResult, clean_sid: str | None
    ) -> str | None:
        if result.error_kind == "session_invalid":
            return None
        if result.native_session_id is None:
            return self._session_id
        return clean_sid

    def _adjust_usage(
        self,
        runner: RunnerKind | CustomRunner,
        sent_resume: str | None,
        next_sid: str | None,
        result: RunnerResult,
    ) -> TokenUsage:
        # Codex turn.completed reports cumulative thread totals on resume.
        if runner != "codex":
            return result.usage
        if result.error_kind == "session_invalid":
            self._hwm_session = None
            self._hwm = _EMPTY_HWM
            self._hwm_attached = False
            return result.usage
        if sent_resume is not None and self._hwm_session == sent_resume:
            delta, next_hwm = _hwm_delta(
                self._hwm, result.usage, unknown_unseeded=self._hwm_attached
            )
            if next_sid is None:
                self._hwm_session = None
                self._hwm = _EMPTY_HWM
                self._hwm_attached = False
            else:
                self._hwm_session = next_sid
                self._hwm = next_hwm
            return delta
        if next_sid is None:
            self._hwm_session = None
            self._hwm = _EMPTY_HWM
            self._hwm_attached = False
        else:
            self._hwm_session = next_sid
            self._hwm = _hwm_seed(result.usage)
            self._hwm_attached = sent_resume is not None
        if sent_resume is not None:
            # Attached to an existing Codex thread with no prior baseline: do not
            # record cumulative prior-thread totals as this turn's token usage.
            return TokenUsage(context_tokens=result.usage.context_tokens)
        return result.usage

    def turn(self, prompt: str, *, tags: Mapping[str, str] | None = None) -> CallResult:
        """Run one turn, update ``session_id`` without retrying, and record to the ledger."""
        _check_name(prompt, "prompt", empty_ok=True)
        turn_tags = check_tags({} if tags is None else tags, "tags")
        merged_tags = check_tags({**self._tags, **turn_tags}, "tags")
        with self._lock:
            prepare_env(self._config, self._scrubber)
            sent_resume = self._session_id
            call_id = uuid.uuid4().hex
            req = OneShotRequest(
                call_id,
                self._config,
                self._workspace,
                self._tools,
                prompt,
                float(self._config.timeout_seconds),
                persist_session=True,
                resume_id=sent_resume,
                system_prompt=self._system_prompt,
                expire_idle=self._expire_idle,
            )
            started = time.monotonic()
            runner = self._config.runner
            cli_overhead = not isinstance(runner, CustomRunner)
            limit = resolve_max_input_tokens(
                self._config.model, self._config.max_input_tokens
            )
            prior = self._last_context_tokens or 0
            probing_over_cap = (
                self._allow_over_cap_probe and limit is not None and prior > limit
            )
            blocked = (
                None
                if limit is None
                else check_input_limit(
                    self._config.model,
                    limit,
                    prompt,
                    system_prompt=self._system_prompt,
                    prior_context_tokens=0 if probing_over_cap else prior,
                    tools=self._tools,
                    include_cli_overhead=cli_overhead,
                    home_isolated=False,
                )
            )
            if blocked is not None:
                result, usage, sid = blocked, blocked.usage, sent_resume
                elapsed = int((time.monotonic() - started) * 1000)
            else:
                if isinstance(runner, CustomRunner):
                    result = call_custom(runner, req, self._scrubber)
                else:
                    result = run_host(req)
                elapsed = int((time.monotonic() - started) * 1000)
                self._scrubber.add(result.secrets)
                sid = clean_session_id(result.native_session_id, self._scrubber)
                next_sid = self._next_session_id(result, sid)
                usage = self._adjust_usage(runner, sent_resume, next_sid, result)
                self._session_id = next_sid
                if next_sid is None:
                    self._last_context_tokens = None
                    self._allow_over_cap_probe = False
                elif result.error_kind is None:
                    self._last_context_tokens = next_context_tokens(
                        self._last_context_tokens,
                        usage,
                        prompt=prompt,
                        reply=result.reply,
                        system_prompt=self._system_prompt,
                        tools=self._tools,
                        include_cli_overhead=cli_overhead,
                    )
                    self._allow_over_cap_probe = (
                        not probing_over_cap
                        and limit is not None
                        and self._last_context_tokens is not None
                        and self._last_context_tokens > limit
                    )
                elif probing_over_cap:
                    self._allow_over_cap_probe = False
                if result.error_kind is None:
                    self._turns += 1
            return record_and_save(
                call_id=call_id,
                prompt=prompt,
                config=self._config,
                workspace_kind="host",
                tools_kind=tools_kind(self._tools),
                source=self._source,
                tags=merged_tags,
                ledger_path=self._ledger_path,
                scrub=self._scrubber,
                result=result,
                elapsed=elapsed,
                usage=usage,
                sid=sid,
                store_prompt=self._store_prompt,
            )
