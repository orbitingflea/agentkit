"""Three-CLI JSONL transcript byte-stream decoder and view projection."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._view_chat import project_messages
from agentkit.agent._view_providers import (
    decode_agy,
    decode_claude,
    decode_codex,
    is_agy_record,
    opt_str,
)
from agentkit.agent._view_text import (
    classify_user_text,
    clean_json_value,
    extract_codex_decoded_outputs,
    extract_text_blocks,
)
from agentkit.agent._view_types import (
    SessionEvent,
    SessionViewKind,
    validate_session_view_kind,
)

_TRACE_DIRECT_KINDS = frozenset({"user", "agent_message", "assistant", "tool_call"})
_TRACE_ERROR_KINDS = frozenset({"tool_result", "notice"})


def _check_not_compact_agy(
    obj: Mapping[str, Any], *, is_agy: bool, path: Path | None
) -> None:
    if obj.get("truncated_fields"):
        raise SessionViewError(
            "compact or truncated Antigravity transcript rejected "
            "(record contains truncated_fields); pass transcript_full.jsonl instead"
        )
    if is_agy and path is not None and path.name == "transcript.jsonl":
        raise SessionViewError(
            "compact Antigravity transcript.jsonl rejected; "
            "pass transcript_full.jsonl instead"
        )


def _decode_record(
    obj: Mapping[str, Any],
    *,
    line: int | None,
    pending_agy_calls: deque[str],
    path: Path | None,
) -> tuple[list[SessionEvent], str | None]:
    is_agy = is_agy_record(obj)
    _check_not_compact_agy(obj, is_agy=is_agy, path=path)

    entry_type = obj.get("type")
    if isinstance(entry_type, str):
        if entry_type in {"user", "assistant"} and isinstance(
            obj.get("message"), Mapping
        ):
            return decode_claude(obj, line=line), "claude"
        if entry_type == "response_item":
            return decode_codex(obj, line=line), "codex"
        if is_agy:
            return decode_agy(obj, line=line, pending_calls=pending_agy_calls), "agy"

    role = obj.get("role")
    if isinstance(role, str) and role in {"user", "assistant"}:
        ts = opt_str(obj.get("timestamp")) or opt_str(obj.get("ts"))
        text = extract_text_blocks(obj.get("content"))
        if role == "user":
            return (
                [
                    SessionEvent(kind=kind, text=body, line=line, ts=ts)
                    for kind, body in classify_user_text(text)
                ],
                "generic",
            )
        if text.strip():
            return (
                [SessionEvent(kind="assistant", text=text, line=line, ts=ts)],
                "generic",
            )
    return [], None


def _parse_json_record(raw: bytes) -> tuple[Mapping[str, Any] | None, bool]:
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return None, False
    if b"\\u" in raw or b"\\U" in raw:
        parsed = clean_json_value(parsed)
    return (parsed if isinstance(parsed, Mapping) else None), True


def decode_json_line(
    raw: bytes,
    *,
    line: int | None,
    pending_agy_calls: deque[str],
    path: Path | None,
) -> tuple[list[SessionEvent], str | None]:
    """Decode one raw JSONL line, resetting pending Antigravity calls on parse failure."""
    parsed, ok = _parse_json_record(raw)
    if not ok:
        pending_agy_calls.clear()
        return [], None
    if parsed is None:
        return [], None
    return _decode_record(
        parsed,
        line=line,
        pending_agy_calls=pending_agy_calls,
        path=path,
    )


def decode_tool_outputs(raw_line: bytes) -> list[str]:
    """Decode one JSONL transcript record and return non-error tool_result outputs."""
    if not raw_line.strip():
        return []
    parsed, _ = _parse_json_record(raw_line)
    if parsed is None:
        return []
    try:
        events, detected = _decode_record(
            parsed, line=None, pending_agy_calls=deque(), path=None
        )
    except SessionViewError:
        return []
    outputs: list[str] = []
    for ev in events:
        if ev.kind == "tool_result" and not ev.is_error and ev.output:
            outputs.append(ev.output)
            if detected == "codex":
                outputs.extend(extract_codex_decoded_outputs(ev.output))
    return outputs


def decode_transcript_bytes_with_meta(
    data: bytes,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    tail_start_line: int = 1,
    max_tail_lines: int | None = None,
    max_line_bytes: int | None = None,
    max_scan_bytes: int | None = None,
    path: Path | str | None = None,
) -> tuple[tuple[SessionEvent, ...], str | None, int]:
    """Decode complete JSONL lines from raw bytes, returning (events, provider, total_lines)."""
    if end_line is not None and end_line < 1:
        raise ConfigError(f"end_line must be >= 1: {end_line!r}")
    if (
        (max_tail_lines is not None and max_tail_lines <= 0)
        or (max_line_bytes is not None and max_line_bytes <= 0)
        or (max_scan_bytes is not None and max_scan_bytes <= 0)
    ):
        return (), None, 0

    end = data.rfind(b"\n")
    if end < 0:
        return (), None, 0
    base_line = max(1, tail_start_line)
    total_lines = base_line + data.count(b"\n") - 1
    eff_start = max(base_line, start_line)
    eff_end = total_lines if end_line is None else min(total_lines, end_line)
    if eff_start > eff_end:
        return (), None, total_lines

    line_cap = max_line_bytes
    if max_scan_bytes is not None:
        line_cap = max_scan_bytes if line_cap is None else min(line_cap, max_scan_bytes)

    selected: list[tuple[int, bytes | None]] = []
    line_no = total_lines
    visited = 0
    scanned_bytes = 0
    cursor = end
    while line_no >= eff_start and cursor >= 0:
        prev = data.rfind(b"\n", 0, cursor)
        line_start = prev + 1
        line_len = cursor - line_start
        current_line = line_no
        line_no -= 1
        cursor = prev
        if current_line > eff_end:
            continue
        if max_tail_lines is not None and visited >= max_tail_lines:
            break
        visited += 1
        if line_len == 0:
            continue
        if line_cap is not None and line_len > line_cap:
            selected.append((current_line, None))
            continue
        if max_scan_bytes is not None and scanned_bytes + line_len > max_scan_bytes:
            break
        selected.append((current_line, data[line_start : line_start + line_len]))
        scanned_bytes += line_len
    selected.reverse()

    path_obj = Path(path) if path is not None else None
    pending_agy_calls: deque[str] = deque()
    events: list[SessionEvent] = []
    provider: str | None = None
    for abs_line, raw in selected:
        if raw is None:
            pending_agy_calls.clear()
            continue
        decoded, detected = decode_json_line(
            raw,
            line=abs_line,
            pending_agy_calls=pending_agy_calls,
            path=path_obj,
        )
        if detected is not None and provider is None:
            provider = detected
        events.extend(decoded)

    return tuple(events), provider, total_lines


def decode_transcript_bytes(
    data: bytes,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    tail_start_line: int = 1,
    max_tail_lines: int | None = None,
    max_line_bytes: int | None = None,
    max_scan_bytes: int | None = None,
    path: Path | str | None = None,
) -> tuple[SessionEvent, ...]:
    """Decode complete JSONL transcript lines from bytes into normalized SessionEvent tuples."""
    events, _, _ = decode_transcript_bytes_with_meta(
        data,
        start_line=start_line,
        end_line=end_line,
        tail_start_line=tail_start_line,
        max_tail_lines=max_tail_lines,
        max_line_bytes=max_line_bytes,
        max_scan_bytes=max_scan_bytes,
        path=path,
    )
    return events


def _project_trace_event(event: SessionEvent) -> SessionEvent:
    if (
        event.kind == "tool_call"
        and event.is_error is not True
        and (event.output is not None or event.text)
    ):
        return replace(event, text="", output=None)
    return event


def filter_session_events(
    events: Sequence[SessionEvent],
    view: SessionViewKind,
) -> tuple[SessionEvent, ...]:
    """Project normalized session events onto the messages, trace, or activity view."""
    resolved = validate_session_view_kind(view)
    if resolved == "activity":
        return tuple(events)
    if resolved == "messages":
        return project_messages(events)
    return tuple(
        _project_trace_event(event)
        for event in events
        if event.kind in _TRACE_DIRECT_KINDS
        or (event.kind in _TRACE_ERROR_KINDS and event.is_error is True)
    )
