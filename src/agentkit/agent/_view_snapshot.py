"""Decode stored T3 thread JSON and 3-CLI JSONL bytes into SessionView."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_decode import (
    decode_transcript_bytes_with_meta,
    filter_session_events,
)
from agentkit.agent._view_providers import opt_str
from agentkit.agent._view_text import clean_json_value
from agentkit.agent._view_types import (
    SessionEvent,
    SessionSourceKind,
    SessionView,
    SessionViewKind,
    check_positive_int,
    parse_session_event_kind,
    validate_line_range,
    validate_session_view_kind,
)


def _opt_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def parse_t3_json(text: str, *, view_label: str) -> Mapping[str, Any]:
    """Parse and validate a T3 `thread show --json` response payload."""
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise SessionViewError("t3 returned invalid JSON") from exc
    if "\\u" in text or "\\U" in text:
        payload = clean_json_value(payload)
    if not isinstance(payload, Mapping):
        raise SessionViewError("t3 returned a non-object JSON payload")
    if "items" not in payload:
        raise SessionViewError(
            f"t3 response missing 'items' list for view {view_label!r}"
        )
    if not isinstance(payload["items"], list):
        raise SessionViewError("t3 response 'items' field is not a list")
    return payload


def t3_position(raw: object) -> int:
    if not isinstance(raw, Mapping):
        raise SessionViewError("t3 returned a non-object item entry")
    position = raw.get("position")
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise SessionViewError("t3 item missing required 'position'")
    return position


def parse_t3_item(raw: object) -> SessionEvent:
    """Parse one T3 thread JSON item dict into a SessionEvent."""
    if not isinstance(raw, Mapping):
        raise SessionViewError("t3 returned a non-object item entry")
    kind = parse_session_event_kind(raw.get("kind"))
    if kind is None:
        raise SessionViewError(f"t3 returned unknown event kind: {raw.get('kind')!r}")
    text_val = raw.get("text")
    text = text_val if isinstance(text_val, str) else ""
    args_val = raw.get("args")
    args: Mapping[str, Any] | str | None = (
        args_val if isinstance(args_val, (Mapping, str)) else None
    )
    output_val = raw.get("output")
    output = output_val if isinstance(output_val, str) else None
    status = opt_str(raw.get("status"))
    is_error = _opt_bool(raw.get("isError"))
    if (
        is_error is None
        and status is not None
        and status.upper() in ("FAILED", "ERROR")
    ):
        is_error = True
    return SessionEvent(
        kind=kind,
        text=text,
        line=None,
        ts=opt_str(raw.get("ts")),
        tool_name=opt_str(raw.get("toolName")),
        proxy_name=opt_str(raw.get("proxyName")),
        args=args,
        call_id=opt_str(raw.get("callId")),
        is_error=is_error,
        status=status,
        exit_code=None,
        output=output,
        item_id=opt_str(raw.get("itemId")),
        run_id=opt_str(raw.get("runId")),
        from_voice=_opt_bool(raw.get("fromVoice")),
    )


def extract_t3_envelope(
    payload: Mapping[str, Any],
) -> tuple[Mapping[str, Any] | None, str | None, str | None]:
    """Extract (thread, error, provider) from a parsed T3 payload."""
    thread_obj = payload.get("thread")
    thread = thread_obj if isinstance(thread_obj, Mapping) else None
    err_obj = payload.get("error")
    error = err_obj if isinstance(err_obj, str) else None
    provider = opt_str(thread.get("providerInstanceId")) if thread is not None else None
    return thread, error, provider


def extract_t3_metadata(
    payload: Mapping[str, Any],
    thread: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    """Validate and return the optional sessionViewV1 metadata mapping."""
    metadata = payload.get("sessionViewV1", {})
    if not isinstance(metadata, Mapping) or (
        metadata and (not thread or not opt_str(thread.get("threadId")))
    ):
        raise SessionViewError("t3 returned invalid sessionViewV1 metadata")
    return metadata


def project_t3_items(
    payload: Mapping[str, Any],
    items: Iterable[object],
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> tuple[SessionView, Mapping[str, Any]]:
    """Project a parsed T3 payload into a SessionView and validated sessionViewV1 metadata."""
    resolved_view = validate_session_view_kind(view)
    if limit is not None:
        check_positive_int(limit, "limit")
    thread, error, provider = extract_t3_envelope(payload)
    metadata = extract_t3_metadata(payload, thread)
    drop_children = resolved_view == "messages"
    events = tuple(
        parse_t3_item(item)
        for item in items
        if not (
            drop_children and isinstance(item, Mapping) and item.get("parentItemId")
        )
    )
    events = filter_session_events(events, resolved_view)
    if limit is not None:
        events = events[-limit:]
    if resolved_view == "messages" and (
        tree := opt_str(metadata.get("designTreeMarkdown"))
    ):
        thread = {**(thread or {}), "design_tree_markdown": tree}
    return (
        SessionView(
            source="t3",
            view=resolved_view,
            events=events,
            provider=provider,
            thread=thread,
            error=error,
            total_lines=None,
        ),
        metadata,
    )


def decode_t3_session_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> SessionView:
    """Decode stored T3 `thread show --json` bytes into a projected SessionView."""
    resolved_view = validate_session_view_kind(view)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SessionViewError("t3 snapshot is not valid UTF-8") from exc
    payload = parse_t3_json(text, view_label=resolved_view)
    session_view, _ = project_t3_items(
        payload, payload["items"], view=resolved_view, limit=limit
    )
    return session_view


def decode_jsonl_session_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
    path: Path | str | None = None,
    source: SessionSourceKind = "archive",
) -> SessionView:
    """Decode stored 3-CLI JSONL transcript bytes into a projected SessionView."""
    resolved_view = validate_session_view_kind(view)
    validate_line_range(start_line, end_line)
    if limit is not None:
        check_positive_int(limit, "limit")
    decoded, provider, total_lines = decode_transcript_bytes_with_meta(
        data,
        start_line=start_line,
        end_line=end_line,
        path=path,
    )
    projected = filter_session_events(decoded, resolved_view)
    if limit is not None:
        projected = projected[-limit:]
    return SessionView(
        source=source,
        view=resolved_view,
        events=projected,
        provider=provider,
        total_lines=total_lines,
    )
