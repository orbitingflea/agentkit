"""Decode stored T3 thread JSON and 3-CLI JSONL bytes into SessionView."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_decode import (
    decode_transcript_bytes_with_meta,
    filter_session_events,
)
from agentkit.agent._view_types import (
    SessionSourceKind,
    SessionView,
    SessionViewKind,
    check_positive_int,
    validate_line_range,
    validate_session_view_kind,
)


def make_t3_view(answer: Mapping[str, Any], view: SessionViewKind) -> SessionView:
    """Return the view in one answer about a T3 thread."""
    return SessionView(
        source="t3",
        view=view,
        events=decode_events(answer),
        provider=answer["provider"],
        thread=answer["thread"],
        error=answer["error"],
        total_lines=None,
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
    answer = read_answer(
        {
            "op": "snapshot",
            "data": text,
            "view": resolved_view,
            "limit": limit,
            "templates": READER_TEMPLATES,
        }
    )
    return make_t3_view(answer, resolved_view)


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
