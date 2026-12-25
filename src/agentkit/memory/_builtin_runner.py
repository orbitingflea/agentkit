"""Built-in organizer runner backed by agentkit.agent."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeGuard

from agentkit import agent
from agentkit.agent import CallResult, HostWorkspace, LaunchConfig
from agentkit.agent import ConfigError as AgentKitAgentConfigError
from agentkit.memory import (
    BUILT_IN_RUNNERS,
    ORGANIZER_ENV_VAR,
    OrganizerRequest,
    OrganizerResult,
    _BuiltInRunner,
)
from agentkit.memory._quota import parse_retry_after_seconds
from agentkit.memory._runners import _scrub_secret_text, _WindowRunner

_MAX_TAG_REASON_CHARS = 200


def _default_ledger_path() -> Path | None:
    return agent.default_ledger_path()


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
    allowlist = getattr(agent, "AllowlistTools", None)
    if not callable(allowlist):
        raise AgentKitAgentConfigError(
            "toolless execution requires agentkit.agent.AllowlistTools"
        )
    if req.mcp_server is not None:
        mcp_server_cls = getattr(agent, "McpServer", None)
        if not callable(mcp_server_cls):
            raise AgentKitAgentConfigError(
                "MCP tool execution requires agentkit.agent.McpServer"
            )
        srv = req.mcp_server
        return allowlist(
            mcp_servers={srv.name: mcp_server_cls(srv.command)},
            allowed_mcp_tools=tuple(f"{srv.name}/{tool}" for tool in srv.tool_names),
            allow_readonly_builtins=False,
        )
    return allowlist(allow_readonly_builtins=False)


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

    def open_window(self, req: OrganizerRequest) -> Callable[[str], OrganizerResult]:
        """Start fresh for each window and supply its context only on a fresh turn."""
        tags = _build_tags(req, self._reason)
        context = _clean_text(req.prompt)
        native: agent.Session | None = None

        def turn(prompt: str) -> OrganizerResult:
            nonlocal native
            prompt = _clean_text(prompt)
            try:
                if native is not None and native.session_id:
                    call = native.turn(prompt, tags=tags)
                    result = _to_organizer_result(call, warnings=self._warnings)
                    if result.error_kind != "session_invalid":
                        return result
                    if self._warnings is not None:
                        self._warnings.append(
                            "Session expired. Retrying the correction with the original window."
                        )
                native = agent.Session(
                    _launch_config(req),
                    HostWorkspace(cwd=req.stage_dir, writable=False),
                    tools=_tools_for_request(req),
                    source="agentkit-memory",
                    ledger_path=_default_ledger_path(),
                    lane="short",
                    expire_idle=True,
                )
                return _to_organizer_result(
                    native.turn(prompt + context, tags=tags), warnings=self._warnings
                )
            except AgentKitAgentConfigError as exc:
                return OrganizerResult(
                    error_kind="setup_failed",
                    error_message=_scrub_secret_text(str(exc)),
                )
            except Exception as exc:  # noqa: BLE001
                return OrganizerResult(
                    error_kind="runner_error",
                    error_message=_scrub_secret_text(str(exc)),
                )

        return turn

    def __call__(self, req: OrganizerRequest) -> OrganizerResult:
        prompt = _clean_text(req.prompt)
        tags = _build_tags(req, self._reason)
        resolved_ledger = _default_ledger_path()
        try:
            launch_cfg = _launch_config(req)
            workspace = HostWorkspace(cwd=req.stage_dir, writable=False)
            call_res = agent.run(
                prompt,
                config=launch_cfg,
                workspace=workspace,
                source="agentkit-memory",
                tags=tags,
                ledger_path=resolved_ledger,
                tools=_tools_for_request(req),
            )
            return _to_organizer_result(call_res, warnings=self._warnings)
        except AgentKitAgentConfigError as exc:
            return OrganizerResult(error_kind="setup_failed", error_message=str(exc))
        except Exception as exc:  # noqa: BLE001
            return OrganizerResult(error_kind="runner_error", error_message=str(exc))
