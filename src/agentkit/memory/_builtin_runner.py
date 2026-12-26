"""Built-in organizer runner backed by agentkit.agent."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeGuard

from agentkit import agent
from agentkit.agent import CallResult, HostWorkspace, LaunchConfig
from agentkit.agent import ConfigError as AgentKitAgentConfigError
from agentkit.memory import (
    BUILT_IN_RUNNERS,
    ORGANIZER_ENV_VAR,
    OrganizerRequest,
    OrganizerResult,
)
from agentkit.memory._quota import parse_retry_after_seconds
from agentkit.memory._runners import _scrub_secret_text, _WindowRunner
from agentkit.memory._types import _BuiltInRunner

_MAX_TAG_REASON_CHARS = 200


def _clean_text(value: str) -> str:
    return value.replace("\0", "").encode("utf-8", "replace").decode("utf-8")


def _is_built_in(name: str) -> TypeGuard[_BuiltInRunner]:
    return name in BUILT_IN_RUNNERS


def _build_tags(req: OrganizerRequest, reason: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    profile = _clean_text(req.seat.name).strip()
    if profile:
        tags["profile"] = profile
    if req.session is not None:
        tags["session"] = _clean_text(req.session)
    trimmed = _clean_text(reason).strip()
    if trimmed:
        tags["reason"] = trimmed[:_MAX_TAG_REASON_CHARS]
    return tags


def _to_organizer_result(
    call_res: CallResult,
    *,
    warnings: list[str] | None = None,
) -> OrganizerResult:
    if call_res.ledger_error and warnings is not None:
        warnings.append(f"agentkit ledger write failed: {call_res.ledger_error}")
    rec = call_res.record
    if not rec.ok:
        return OrganizerResult(
            error_kind=rec.error_kind or "runner_error",
            error_message=_scrub_secret_text(rec.error_message or ""),
            retry_after_s=parse_retry_after_seconds(rec.error_message),
        )
    return OrganizerResult(reply=rec.reply)


def _launch_config(req: OrganizerRequest) -> LaunchConfig:
    runner = req.seat.runner
    if not _is_built_in(runner):
        raise AgentKitAgentConfigError(f"unknown built-in runner: {runner!r}")
    return LaunchConfig(
        runner=runner,
        model=req.seat.model,
        effort=req.seat.effort,
        timeout_seconds=req.timeout_seconds,
        extra_env={ORGANIZER_ENV_VAR: "1"},
        prompt_caching=req.prompt_caching,
    )


def _tools_for_request(req: OrganizerRequest) -> agent.AllowlistTools:
    srv = req.mcp_server
    if srv is None:
        return agent.AllowlistTools(allow_readonly_builtins=False)
    return agent.AllowlistTools(
        mcp_servers={srv.name: agent.McpServer(srv.command)},
        allowed_mcp_tools=tuple(f"{srv.name}/{tool}" for tool in srv.tool_names),
        allow_readonly_builtins=False,
    )


class _BuiltinPassRunner(_WindowRunner):
    """Execute built-in organizer turns via agentkit.agent.run."""

    def __init__(
        self,
        *,
        reason: str = "",
        warnings: list[str] | None = None,
    ) -> None:
        self._reason = reason
        self._warnings = warnings

    def _attempt(self, call: Callable[[], CallResult]) -> OrganizerResult:
        try:
            return _to_organizer_result(call(), warnings=self._warnings)
        except Exception as exc:  # noqa: BLE001
            is_setup = isinstance(exc, AgentKitAgentConfigError)
            return OrganizerResult(
                error_kind="setup_failed" if is_setup else "runner_error",
                error_message=_scrub_secret_text(str(exc)),
            )

    def open_window(self, req: OrganizerRequest) -> Callable[[str], OrganizerResult]:
        """Start fresh for each window and supply its context only on a fresh turn."""
        tags = _build_tags(req, self._reason)
        context = _clean_text(req.prompt)
        native: agent.Session | None = None

        def start(prompt: str) -> CallResult:
            nonlocal native
            native = agent.Session(
                _launch_config(req),
                HostWorkspace(cwd=req.stage_dir, writable=False),
                tools=_tools_for_request(req),
                source="agentkit-memory",
                ledger_path=agent.default_ledger_path(),
                lane="short",
                expire_idle=True,
            )
            return native.turn(prompt + context, tags=tags)

        def turn(prompt: str) -> OrganizerResult:
            prompt = _clean_text(prompt)
            session = native
            if session is not None and session.session_id:
                result = self._attempt(lambda: session.turn(prompt, tags=tags))
                if result.error_kind != "session_invalid":
                    return result
                if self._warnings is not None:
                    self._warnings.append(
                        "Session expired. Retrying the correction with the original window."
                    )
            return self._attempt(lambda: start(prompt))

        return turn

    def __call__(self, req: OrganizerRequest) -> OrganizerResult:
        return self._attempt(
            lambda: agent.run(
                _clean_text(req.prompt),
                config=_launch_config(req),
                workspace=HostWorkspace(cwd=req.stage_dir, writable=False),
                source="agentkit-memory",
                tags=_build_tags(req, self._reason),
                ledger_path=agent.default_ledger_path(),
                tools=_tools_for_request(req),
            )
        )
