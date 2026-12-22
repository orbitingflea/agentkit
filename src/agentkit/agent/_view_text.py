"""Shared user-channel normalization, proxy unwrapping, and runner error inspection."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agentkit.agent._parse import clean_text
from agentkit.agent._view_types import SessionEventKind

_T3_CLOSE = "</t3_code_instructions>"
_USER_REQ_OPEN = "<user_request>"
_USER_REQ_CLOSE = "</user_request>"
_HANDOFF_PREFIX = "Context handoff ("
_HANDOFF_USER_MARKER = "\n\nUser message:\n"
_T3_UNREAD_INBOX = "You have unread inbox message(s). Check and address them."
_T3_BANNER_RE = re.compile(r"^\[T3 Code:[^\n\]]*\]")
_T3_DELEGATED_RE = re.compile(
    r"^Delegated tasks?\s+\S[^\n]*?(?:"
    r"\[(?:completed|failed|cancelled|interrupted)\](?:[:.]|\s|$)"
    r"|reached (?:a )?terminal states?(?:[:.]|\s|$)"
    r"|asked a question and is still working\."
    r"|is blocked on a question and cannot continue until it is answered\."
    r")"
)
_T3_PROXY_SERVERS = frozenset({"t3-code", "t3_code"})
_T3_EAGER_PROXY_TOOLS = frozenset({"mcp_t3-code_tool_call", "mcp_t3_code_tool_call"})
_T3_PROXY_BLOCKED_TARGETS = frozenset({"tool_call", "tool_search"})


def strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def require_str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def clean_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, Mapping):
        return {clean_text(str(k)): clean_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json_value(v) for v in value]
    return value


def compact_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return cleaned[:limit]
    return cleaned[: limit - 1].rstrip() + "…"


def _strip_trailing_blocks(text: str, tags: tuple[tuple[str, str], ...]) -> str:
    current = text
    while True:
        matched = False
        for open_tag, close_tag in tags:
            if current.endswith(close_tag):
                idx = current.rfind(open_tag)
                if idx >= 0:
                    current = current[:idx].strip()
                    matched = True
                    break
        if not matched:
            return current


def _strip_t3_wrappers(raw: str, *, has_wrapper: bool) -> str:
    text = raw.strip()
    if not text:
        return ""
    if has_wrapper:
        prefix = re.match(r"<(external_\w+)>.*?</\1>\s*", text, re.DOTALL)
        if prefix and text.startswith("<t3_code_instructions>", prefix.end()):
            text = text[prefix.end() :]
    if text.startswith("<t3_code_instructions>"):
        has_wrapper = True
        close_idx = text.find(_T3_CLOSE)
        if close_idx >= 0:
            text = text[close_idx + len(_T3_CLOSE) :].strip()
    if has_wrapper or text.startswith(_USER_REQ_OPEN):
        text = _strip_trailing_blocks(
            text,
            (
                ("<t3_chat_mode>", "</t3_chat_mode>"),
                ("<runtime_info>", "</runtime_info>"),
            ),
        )
    if text.startswith(_USER_REQ_OPEN) and text.endswith(_USER_REQ_CLOSE):
        text = text[len(_USER_REQ_OPEN) : -len(_USER_REQ_CLOSE)].strip()
    return text


def classify_user_text(
    raw: str, *, has_wrapper: bool = False
) -> list[tuple[SessionEventKind, str]]:
    """Strip T3 wrappers and classify one user-channel message into typed events."""
    text = _strip_t3_wrappers(raw, has_wrapper=has_wrapper)
    if not text:
        return []
    events: list[tuple[SessionEventKind, str]] = []
    if text.startswith(_HANDOFF_PREFIX):
        marker_idx = text.find(_HANDOFF_USER_MARKER)
        if marker_idx >= 0:
            handoff = text[:marker_idx].strip()
            if handoff:
                events.append(("control", handoff))
            text = text[marker_idx + len(_HANDOFF_USER_MARKER) :].strip()
            if not text:
                return events
    if text.startswith("<task-notification>"):
        events.append(("notice", text))
        return events
    if m := _T3_BANNER_RE.match(text):
        body = text[m.end() :].strip()
        if not body or body == _T3_UNREAD_INBOX:
            events.append(("control", text))
            return events
        if _T3_DELEGATED_RE.match(body):
            events.append(("notice", text))
            return events
        events.append(("agent_message", text))
        return events
    if _T3_DELEGATED_RE.match(text):
        events.append(("notice", text))
        return events
    if text == "/compact" or text.startswith("/compact "):
        events.append(("control", text))
        return events
    events.append(("user", text))
    return events


def decode_tool_args(raw: Any) -> Mapping[str, Any] | str | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                return raw
            if isinstance(parsed, Mapping):
                return {str(k): v for k, v in parsed.items()}
        return raw
    return None


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _decode_json_object(value: Any) -> dict[str, Any] | None:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return None
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return None


def _unwrap_t3_tool_call_proxy(
    args: Mapping[str, Any] | str | None,
) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(args, Mapping):
        return None
    raw_target = args.get("name")
    if not isinstance(raw_target, str):
        return None
    target = raw_target.strip()
    if not target or target in _T3_PROXY_BLOCKED_TARGETS:
        return None
    if "arguments" not in args:
        return target, {}
    inner = args.get("arguments")
    if not isinstance(inner, Mapping):
        return None
    return target, {str(k): v for k, v in inner.items()}


def unwrap_tool_call(
    raw_name: str,
    args: Mapping[str, Any] | str | None,
) -> tuple[str, str | None, Mapping[str, Any] | str | None]:
    """Unwrap Antigravity call_mcp_tool and T3 tool_call proxy layers."""
    name = raw_name.strip()
    if name == "call_mcp_tool" and isinstance(args, Mapping):
        server = _first_present(args, ("ServerName", "server_name", "server"))
        tool = _first_present(args, ("ToolName", "tool_name", "tool", "name"))
        raw_inner = _first_present(
            args, ("Arguments", "ToolArguments", "arguments", "args", "input")
        )
        inner_args = _decode_json_object(raw_inner)
        if (
            isinstance(server, str)
            and server.strip()
            and isinstance(tool, str)
            and tool.strip()
            and inner_args is not None
        ):
            clean_server = server.strip()
            clean_tool = tool.strip()
            if clean_server.lower() in _T3_PROXY_SERVERS and clean_tool == "tool_call":
                unwrapped = _unwrap_t3_tool_call_proxy(inner_args)
                if unwrapped is not None:
                    return unwrapped[0], "call_mcp_tool/tool_call", unwrapped[1]
            resolved_name = (
                clean_tool
                if clean_server.lower() in _T3_PROXY_SERVERS
                else f"{clean_server}/{clean_tool}"
            )
            return resolved_name, "call_mcp_tool", inner_args
        return name, None, args

    if name.startswith("mcp__"):
        parts = name[5:].split("__")
        if (
            len(parts) == 2
            and parts[0].lower() in _T3_PROXY_SERVERS
            and parts[1] == "tool_call"
        ):
            unwrapped = _unwrap_t3_tool_call_proxy(args)
            if unwrapped is not None:
                return unwrapped[0], name, unwrapped[1]

    if name.lower() in _T3_EAGER_PROXY_TOOLS or name == "tool_call":
        unwrapped = _unwrap_t3_tool_call_proxy(args)
        if unwrapped is not None:
            return unwrapped[0], name, unwrapped[1]

    return name, None, args
