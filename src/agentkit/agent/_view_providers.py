"""Per-provider JSONL record decoders for Claude Code, Codex, and Antigravity."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

from agentkit.agent._view_text import (
    classify_user_text,
    decode_tool_args,
    extract_text_blocks,
    find_tag_content,
    inspect_agy_generic_output,
    inspect_codex_tool_output,
    iter_text_blocks,
    unwrap_agy_user_envelope,
    unwrap_tool_call,
)
from agentkit.agent._view_types import SessionEvent

_CLAUDE_CONTROL_PREFIXES = (
    "<local-command-stdout>",
    "<local-command-caveat>",
    "<bash-stdout>",
    "<bash-stderr>",
    "[Request interrupted by user",
)
_CLAUDE_CONTROL_COMMANDS = frozenset({"/clear", "/compact"})
_CODEX_CONTROL_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<permissions instructions>",
    "<collaboration_mode>",
    "<turn_aborted>",
    "<codex_internal_context>",
    "<hook_prompt",
    "<INSTRUCTIONS>",
)
_AGY_TYPES = frozenset(
    {"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT"}
)


def opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def is_agy_record(obj: Mapping[str, Any]) -> bool:
    entry_type = obj.get("type")
    if not isinstance(entry_type, str) or not entry_type:
        return False
    return entry_type in _AGY_TYPES or entry_type.isupper()


def _decode_claude_user_text(
    raw: str, *, line: int | None, ts: str | None
) -> list[SessionEvent]:
    text = raw.strip()
    if not text:
        return []
    if text.startswith(_CLAUDE_CONTROL_PREFIXES):
        return [SessionEvent(kind="control", text=text, line=line, ts=ts)]
    if text.startswith("<task-notification>"):
        return [SessionEvent(kind="notice", text=text, line=line, ts=ts)]
    if text.startswith(("<command-name>", "<command-message>")):
        name = (
            find_tag_content(text, "<command-name>", "</command-name>") or ""
        ).strip()
        args = (
            find_tag_content(text, "<command-args>", "</command-args>") or ""
        ).strip()
        if not name or name.lower() in _CLAUDE_CONTROL_COMMANDS:
            return [SessionEvent(kind="control", text=text, line=line, ts=ts)]
        cmd_text = f"{name} {args}" if args else name
        return [
            SessionEvent(kind=kind, text=body, line=line, ts=ts)
            for kind, body in classify_user_text(cmd_text)
        ]
    return [
        SessionEvent(kind=kind, text=body, line=line, ts=ts)
        for kind, body in classify_user_text(text)
    ]


def decode_claude(obj: Mapping[str, Any], *, line: int | None) -> list[SessionEvent]:
    """Decode one Claude Code user or assistant JSONL record."""
    entry_type = obj.get("type")
    message = obj.get("message")
    if (
        not isinstance(entry_type, str)
        or entry_type not in {"user", "assistant"}
        or not isinstance(message, Mapping)
    ):
        return []
    ts = opt_str(obj.get("timestamp"))
    content = message.get("content")

    if obj.get("isSidechain") is True:
        text = extract_text_blocks(content).strip()
        return (
            [SessionEvent(kind="control", text=text, line=line, ts=ts)] if text else []
        )

    out: list[SessionEvent] = []
    if entry_type == "user":
        if (
            obj.get("isMeta") is True
            or obj.get("isCompactSummary") is True
            or obj.get("isVisibleInTranscriptOnly") is True
        ):
            text = extract_text_blocks(content).strip()
            if text:
                out.append(SessionEvent(kind="control", text=text, line=line, ts=ts))
            return out
        if isinstance(content, str):
            out.extend(_decode_claude_user_text(content, line=line, ts=ts))
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "text":
                    raw_text = block.get("text")
                    if isinstance(raw_text, str):
                        out.extend(_decode_claude_user_text(raw_text, line=line, ts=ts))
                elif btype == "tool_result":
                    is_error = block.get("is_error") is True
                    output = extract_text_blocks(block.get("content"))
                    out.append(
                        SessionEvent(
                            kind="tool_result",
                            text=output if is_error else "",
                            line=line,
                            ts=ts,
                            call_id=opt_str(block.get("tool_use_id")),
                            is_error=is_error,
                            output=output,
                        )
                    )
        return out

    if isinstance(content, str) and content.strip():
        out.append(SessionEvent(kind="assistant", text=content, line=line, ts=ts))
    elif isinstance(content, list):
        for idx, block in enumerate(content):
            if not isinstance(block, Mapping):
                continue
            btype = block.get("type")
            if btype == "thinking":
                thought = block.get("thinking")
                if not isinstance(thought, str) or not thought.strip():
                    thought = block.get("text")
                if isinstance(thought, str) and thought.strip():
                    out.append(
                        SessionEvent(kind="thinking", text=thought, line=line, ts=ts)
                    )
            elif btype == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    out.append(
                        SessionEvent(kind="assistant", text=text, line=line, ts=ts)
                    )
            elif btype == "tool_use":
                raw_name = opt_str(block.get("name"))
                if raw_name is None:
                    continue
                decoded_args = decode_tool_args(block.get("input"))
                tool_name, proxy_name, final_args = unwrap_tool_call(
                    raw_name, decoded_args
                )
                call_id = opt_str(block.get("id")) or f"cl:{line or 0}:{idx}"
                out.append(
                    SessionEvent(
                        kind="tool_call",
                        line=line,
                        ts=ts,
                        tool_name=tool_name,
                        proxy_name=proxy_name,
                        args=final_args,
                        call_id=call_id,
                    )
                )
    return out


def _decode_codex_reasoning(payload: Mapping[str, Any]) -> str:
    summary = payload.get("summary")
    if isinstance(summary, list):
        text = extract_text_blocks(summary).strip()
        if text:
            return text
    for key in ("content", "text"):
        text = extract_text_blocks(payload.get(key)).strip()
        if text:
            return text
    return ""


def decode_codex(obj: Mapping[str, Any], *, line: int | None) -> list[SessionEvent]:
    """Decode one Codex response_item JSONL record."""
    payload = obj.get("payload")
    if not isinstance(payload, Mapping):
        return []
    ptype = payload.get("type")
    if not isinstance(ptype, str):
        return []
    ts = opt_str(obj.get("timestamp"))
    status = opt_str(payload.get("status"))

    if ptype == "message":
        role = payload.get("role")
        if role in {"developer", "system"}:
            text = extract_text_blocks(payload.get("content")).strip()
            return (
                [SessionEvent(kind="control", text=text, line=line, ts=ts)]
                if text
                else []
            )
        if role == "user":
            out: list[SessionEvent] = []
            for raw in iter_text_blocks(payload.get("content")):
                stripped = raw.strip()
                if not stripped:
                    continue
                if stripped.startswith(_CODEX_CONTROL_PREFIXES):
                    out.append(
                        SessionEvent(kind="control", text=stripped, line=line, ts=ts)
                    )
                    continue
                for kind, body in classify_user_text(stripped):
                    out.append(SessionEvent(kind=kind, text=body, line=line, ts=ts))
            return out
        if role == "assistant":
            text = extract_text_blocks(payload.get("content"))
            if text.strip():
                return [SessionEvent(kind="assistant", text=text, line=line, ts=ts)]
        return []

    if ptype == "reasoning":
        thought = _decode_codex_reasoning(payload)
        return (
            [SessionEvent(kind="thinking", text=thought, line=line, ts=ts)]
            if thought
            else []
        )

    if ptype in {"function_call", "custom_tool_call"}:
        raw_name = opt_str(payload.get("name"))
        if raw_name is None:
            return []
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("input")
        decoded_args = decode_tool_args(raw_args)
        tool_name, proxy_name, final_args = unwrap_tool_call(raw_name, decoded_args)
        call_id = (
            opt_str(payload.get("call_id"))
            or opt_str(payload.get("id"))
            or f"cx:{line or 0}"
        )
        return [
            SessionEvent(
                kind="tool_call",
                line=line,
                ts=ts,
                tool_name=tool_name,
                proxy_name=proxy_name,
                args=final_args,
                call_id=call_id,
                status=status,
            )
        ]

    if ptype in {"web_search_call", "local_shell_call"}:
        action = payload.get("action")
        source = action if isinstance(action, Mapping) else payload
        args = {
            str(k): v
            for k, v in source.items()
            if k not in {"type", "status", "id", "call_id"}
        }
        call_id = opt_str(payload.get("call_id")) or opt_str(payload.get("id"))
        return [
            SessionEvent(
                kind="tool_call",
                line=line,
                ts=ts,
                tool_name=ptype,
                args=args,
                call_id=call_id,
                status=status,
            )
        ]

    if ptype in {"function_call_output", "custom_tool_call_output"}:
        text = extract_text_blocks(payload.get("output"))
        is_error, exit_code, excerpt = inspect_codex_tool_output(payload, text)
        full_output = text if text else excerpt
        call_id = opt_str(payload.get("call_id")) or opt_str(payload.get("id"))
        return [
            SessionEvent(
                kind="tool_result",
                text=excerpt if is_error else "",
                line=line,
                ts=ts,
                call_id=call_id,
                is_error=is_error,
                status=status,
                exit_code=exit_code,
                output=full_output,
            )
        ]

    return []


def decode_agy(
    obj: Mapping[str, Any], *, line: int | None, pending_calls: deque[str]
) -> list[SessionEvent]:
    """Decode one Antigravity transcript_full.jsonl step record."""
    entry_type = obj.get("type")
    ts = opt_str(obj.get("created_at"))
    status = opt_str(obj.get("status"))

    if entry_type == "SYSTEM_MESSAGE" or obj.get("source") == "SYSTEM_SDK":
        content = obj.get("content")
        if isinstance(content, str) and content.strip():
            return [
                SessionEvent(
                    kind="control", text=content, line=line, ts=ts, status=status
                )
            ]
        return []

    if entry_type == "USER_INPUT":
        content = obj.get("content")
        if not isinstance(content, str) or not content.strip():
            return []
        inner, has_wrapper = unwrap_agy_user_envelope(content)
        return [
            SessionEvent(kind=kind, text=body, line=line, ts=ts, status=status)
            for kind, body in classify_user_text(inner, has_wrapper=has_wrapper)
        ]

    if entry_type == "PLANNER_RESPONSE":
        out: list[SessionEvent] = []
        thinking = obj.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            out.append(
                SessionEvent(
                    kind="thinking", text=thinking, line=line, ts=ts, status=status
                )
            )
        for key in ("response", "text", "content"):
            text = obj.get(key)
            if isinstance(text, str) and text.strip():
                out.append(
                    SessionEvent(
                        kind="assistant", text=text, line=line, ts=ts, status=status
                    )
                )
                break
        tool_calls = obj.get("tool_calls")
        if isinstance(tool_calls, list):
            pending_calls.clear()
            for idx, call in enumerate(tool_calls):
                if not isinstance(call, Mapping):
                    continue
                raw_name = opt_str(call.get("name"))
                if raw_name is None:
                    continue
                raw_args = call.get("args")
                if raw_args is None:
                    raw_args = call.get("arguments")
                decoded_args = decode_tool_args(raw_args, agy=True)
                tool_name, proxy_name, final_args = unwrap_tool_call(
                    raw_name, decoded_args
                )
                call_id = opt_str(call.get("id")) or f"agy:{line or 0}:{idx}"
                pending_calls.append(call_id)
                out.append(
                    SessionEvent(
                        kind="tool_call",
                        line=line,
                        ts=ts,
                        tool_name=tool_name,
                        proxy_name=proxy_name,
                        args=final_args,
                        call_id=call_id,
                        status=status,
                    )
                )
        return out

    if entry_type == "GENERIC":
        call_id = pending_calls.popleft() if pending_calls else None
        is_error, exit_code, full_output, excerpt = inspect_agy_generic_output(obj)
        return [
            SessionEvent(
                kind="tool_result",
                text=excerpt if is_error else "",
                line=line,
                ts=ts,
                call_id=call_id,
                is_error=is_error,
                status=status,
                exit_code=exit_code,
                output=full_output,
            )
        ]

    status_upper = status.upper() if status is not None else ""
    err_field = obj.get("error")
    content_field = obj.get("content")
    if status_upper in ("ERROR", "FAILED") or (
        isinstance(err_field, str) and err_field.strip()
    ):
        err_text = (
            err_field
            if isinstance(err_field, str) and err_field.strip()
            else (content_field if isinstance(content_field, str) else "")
        )
        if err_text.strip():
            return [
                SessionEvent(
                    kind="tool_result",
                    text=err_text,
                    line=line,
                    ts=ts,
                    is_error=True,
                    status=status,
                    output=err_text,
                )
            ]
    return []
