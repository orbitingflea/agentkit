"""Compact readable text renderer for normalized SessionView / SessionEvent sequences."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from agentkit.agent._errors import ConfigError

if TYPE_CHECKING:
    from agentkit.agent._view_logical import LogicalSessionInfo
from agentkit.agent._view_decode import filter_session_events
from agentkit.agent._view_types import (
    SessionEvent,
    SessionEventKind,
    SessionView,
    SessionViewKind,
    check_positive_int,
)

_ERROR_MAX_CHARS = 400
_BULKY_ARG_MAX_CHARS = 200
_SCALAR_ARG_MAX_CHARS = 500
_NO_CLIP_ARG_KEYS = frozenset(
    {
        "task",
        "prompt",
        "brief",
        "message",
        "body",
        "text",
        "question",
        "instructions",
        "command",
        "commandline",
        "cmd",
    }
)
_FILE_WRITE_TOOLS = frozenset(
    {
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
    }
)
_BULKY_FILE_ARG_KEYS = frozenset(
    {
        "content",
        "codecontent",
        "replacementcontent",
        "targetcontent",
        "old_string",
        "new_string",
        "target",
        "replacement",
        "patch",
        "diff",
        "edits",
        "replacementchunks",
    }
)
_TEXT_LABELS: Mapping[SessionEventKind, str] = {
    "user": "User",
    "agent_message": "AgentMessage",
    "assistant": "Assistant",
    "thinking": "Thinking",
    "notice": "Notice",
    "control": "Control",
}


def compact_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return cleaned[:limit]
    return cleaned[: limit - 1].rstrip() + "…"


def _format_arg_value(key: str | None, value: Any, *, is_file_tool: bool) -> str:
    key_low = key.lower() if key is not None else ""
    no_clip = key_low in _NO_CLIP_ARG_KEYS
    bulky = key_low in _BULKY_FILE_ARG_KEYS and (is_file_tool or key_low != "content")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        if no_clip:
            return text
        if bulky:
            return compact_text(text, _BULKY_ARG_MAX_CHARS)
        return compact_text(text, _SCALAR_ARG_MAX_CHARS)
    if isinstance(value, (bool, int, float)):
        return str(value)
    if isinstance(value, Mapping):
        if bulky:
            return f"{{{len(value)} keys}}"
        parts = [
            f"{k}={formatted}"
            for k, v in value.items()
            if (formatted := _format_arg_value(str(k), v, is_file_tool=is_file_tool))
        ]
        return "{" + ", ".join(parts) + "}" if parts else ""
    if isinstance(value, list):
        if not value:
            return ""
        if bulky:
            return f"[{len(value)} items]"
        if all(isinstance(item, str) for item in value):
            joined = " ".join(item.strip() for item in value if item.strip())
            if not joined:
                return ""
            return joined if no_clip else compact_text(joined, _SCALAR_ARG_MAX_CHARS)
        items = [
            formatted
            for item in value
            if (formatted := _format_arg_value(None, item, is_file_tool=is_file_tool))
        ]
        return "[" + ", ".join(items) + "]" if items else ""
    return ""


def _format_tool_call(event: SessionEvent) -> str:
    name = (event.tool_name or "").strip() or "tool"
    args = event.args
    if args is None:
        return name
    is_file_tool = name.lower() in _FILE_WRITE_TOOLS
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return name
        shown = compact_text(text, _BULKY_ARG_MAX_CHARS) if is_file_tool else text
        return f"{name}({shown})"
    if isinstance(args, Mapping):
        parts = [
            f"{k}={formatted}"
            for k, v in args.items()
            if (formatted := _format_arg_value(k, v, is_file_tool=is_file_tool))
        ]
        return f"{name}({', '.join(parts)})" if parts else name
    return name


def _format_event_lines(
    event: SessionEvent,
    *,
    effective_view: SessionViewKind | None,
    user_max_chars: int | None,
    assistant_max_chars: int | None,
) -> list[tuple[SessionEventKind, str]]:
    if label := _TEXT_LABELS.get(event.kind):
        if not event.text.strip():
            return []
        text = event.text.strip("\r\n").rstrip()
        limit = {
            "user": user_max_chars,
            "agent_message": user_max_chars,
            "assistant": assistant_max_chars,
        }.get(event.kind)
        shown = compact_text(text, limit) if limit is not None else text
        return [(event.kind, f"{label}: {shown}")]
    if event.kind == "tool_call":
        out: list[tuple[SessionEventKind, str]] = [
            ("tool_call", f"Tool: {_format_tool_call(event)}")
        ]
        if event.is_error is True:
            raw_err = (event.output or "").strip()
            if not raw_err and event.text:
                marker = "\n[error] "
                idx = event.text.find(marker)
                raw_err = (
                    event.text[idx + len(marker) :].strip()
                    if idx >= 0
                    else event.text.strip()
                )
            if raw_err:
                out.append(
                    (
                        "tool_result",
                        f"ToolError: {compact_text(raw_err, _ERROR_MAX_CHARS)}",
                    )
                )
        elif effective_view != "trace" and event.output is not None:
            raw_out = event.output.strip()
            if raw_out:
                out.append(("tool_result", f"ToolResult: {raw_out}"))
        return out
    if event.kind == "tool_result":
        if event.is_error is True:
            raw_err = event.text.strip() or (event.output or "").strip()
            if not raw_err:
                return []
            return [
                ("tool_result", f"ToolError: {compact_text(raw_err, _ERROR_MAX_CHARS)}")
            ]
        raw_out = (event.output if event.output is not None else event.text).strip()
        if not raw_out:
            return []
        return [("tool_result", f"ToolResult: {raw_out}")]
    return []


def render_trace_event(event: SessionEvent) -> str:
    """Render one event of the trace view."""
    lines = _format_event_lines(
        event,
        effective_view="trace",
        user_max_chars=None,
        assistant_max_chars=None,
    )
    return "\n".join(line for _, line in lines)


def _tail_join(seq: Sequence[str], limit: int) -> tuple[str, int]:
    kept: list[str] = []
    total = 0
    first_kept = len(seq)
    for idx in range(len(seq) - 1, -1, -1):
        item = seq[idx]
        added = len(item) + (1 if kept else 0)
        if total + added > limit:
            if not kept:
                kept.append("…" + item[-(limit - 1) :] if limit > 1 else item[-limit:])
                first_kept = idx
            break
        kept.append(item)
        total += added
        first_kept = idx
    kept.reverse()
    return "\n".join(kept), first_kept


def render_session_view(
    source: SessionView | Sequence[SessionEvent],
    *,
    view: SessionViewKind | None = None,
    max_chars: int | None = None,
    user_max_chars: int | None = None,
    assistant_max_chars: int | None = None,
    preserve_last_user: bool = False,
) -> str:
    """Render a SessionView or SessionEvent sequence into compact readable text."""
    raw_events = source.events if isinstance(source, SessionView) else source
    events = filter_session_events(raw_events, view) if view is not None else raw_events

    if max_chars is not None and max_chars <= 0:
        return ""
    if user_max_chars is not None:
        check_positive_int(user_max_chars, "user_max_chars")
    if assistant_max_chars is not None:
        check_positive_int(assistant_max_chars, "assistant_max_chars")

    effective_view = view or (source.view if isinstance(source, SessionView) else None)
    rendered: list[tuple[SessionEventKind, str]] = []
    for event in events:
        rendered.extend(
            _format_event_lines(
                event,
                effective_view=effective_view,
                user_max_chars=user_max_chars,
                assistant_max_chars=assistant_max_chars,
            )
        )

    if (
        isinstance(source, SessionView)
        and effective_view == "messages"
        and source.design_tree_markdown
    ):
        rendered.append(("control", source.design_tree_markdown))

    prefix = ""
    if (
        isinstance(source, SessionView)
        and source.source == "archive"
        and source.provider == "t3"
        and source.thread
        and "gaps" in source.thread
    ):
        prefix = json.dumps(
            {
                "source": source.source,
                "provider": source.provider,
                "native": False,
                "thread_id": source.thread["thread_id"],
                "gaps": source.thread["gaps"],
            },
            ensure_ascii=False,
        )
        backup = source.thread.get("source_backup")
        if isinstance(backup, dict) and isinstance(backup.get("name"), str):
            prefix += "\n" + json.dumps({"source_backup": backup["name"]})
            checked = source.thread.get("checked_backups")
            purges = []
            if isinstance(checked, list):
                for entry in checked:
                    purge = entry.get("purge") if isinstance(entry, dict) else None
                    if isinstance(purge, dict) and purge not in purges:
                        purges.append(purge)
            if purges:
                prefix += "\n" + json.dumps({"purge": purges})
        if max_chars is not None:
            if max_chars < len(prefix):
                raise ConfigError({"max_chars": max_chars, "metadata": len(prefix)})
            max_chars -= len(prefix) + 1
        if not rendered or max_chars is not None and max_chars <= 0:
            return prefix
        prefix += "\n"
    if not rendered:
        return ""

    lines = [line for _, line in rendered]
    if max_chars is None:
        return prefix + "\n".join(lines)

    tail, first_kept = _tail_join(lines, max_chars)
    if preserve_last_user:
        last_user: int | None = None
        for idx in range(len(rendered) - 1, -1, -1):
            if rendered[idx][0] == "user":
                last_user = idx
                break
        if (
            last_user is not None
            and last_user < first_kept
            and len(lines[last_user]) + 1 < max_chars
        ):
            after, _ = _tail_join(
                lines[last_user + 1 :], max_chars - len(lines[last_user]) - 1
            )
            return prefix + (
                f"{lines[last_user]}\n{after}" if after else lines[last_user]
            )
    return prefix + tail


def render_logical_session_info(info: LogicalSessionInfo) -> str:
    """Render logical session runners and physical native sessions as compact plain text."""
    lines = [f"Thread: {info.thread_id} (source: {info.source})"]
    for runner in info.runners:
        sessions = (
            ", ".join(
                f"{ref.provider}:{ref.session_id}" for ref in runner.native_sessions
            )
            or "-"
        )
        parts = [
            f"Runner: {runner.name}",
            f"role={runner.role}",
            f"status={runner.status}",
            f"id={runner.runner_id}",
            f"thread={runner.physical_thread_id}",
            f"native={sessions}",
        ]
        if runner.task:
            parts.append(f"task={compact_text(runner.task, 120)}")
        lines.append("  " + "  ".join(parts))
    return "\n".join(lines)
