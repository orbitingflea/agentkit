"""Session events that the native reader decodes, projects, and measures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.agent._errors import ConfigError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_types import (
    SessionEvent,
    SessionViewKind,
    validate_session_view_kind,
)


def read_file_view(
    path: Path | str | None, data: bytes | None, **options: Any
) -> Mapping[str, Any]:
    """Return one view of the transcript file, or of its bytes when the caller has them."""
    request = {
        "op": "view",
        "path": str(path or ""),
        "templates": READER_TEMPLATES,
        **options,
    }
    if data is None:
        return read_answer(request)
    return read_answer({**request, "size": len(data)}, [data])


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
    if end_line is not None and end_line < 1:
        raise ConfigError(f"end_line must be >= 1: {end_line!r}")
    limits = {
        "max_tail_lines": max_tail_lines,
        "max_line_bytes": max_line_bytes,
        "max_scan_bytes": max_scan_bytes,
    }
    if any(limit is not None and limit <= 0 for limit in limits.values()):
        return ()
    return decode_events(
        read_file_view(
            path,
            data,
            view="activity",
            start_line=start_line,
            end_line=end_line,
            tail_start_line=tail_start_line,
            **limits,
        )
    )


def _project(
    events: Sequence[SessionEvent], view: SessionViewKind
) -> tuple[SessionEvent, ...]:
    return decode_events(
        read_answer(
            {
                "op": "filter",
                "view": view,
                "events": [event.to_dict() for event in events],
                "templates": READER_TEMPLATES,
            }
        )
    )


def filter_session_events(
    events: Sequence[SessionEvent],
    view: SessionViewKind,
) -> tuple[SessionEvent, ...]:
    """Project normalized session events onto the messages, trace, or activity view."""
    resolved = validate_session_view_kind(view)
    if resolved == "activity" or not events:
        return tuple(events)
    return _project(events, resolved)


def estimate_event_work_tokens(event: SessionEvent) -> int:
    """Count structured calls, results with distinct diagnostics, and message text."""
    if not hasattr(event, "work_tokens"):
        (event,) = _project((event,), "activity")
    return event.work_tokens


def decode_tool_outputs(lines: Sequence[bytes]) -> list[list[str]]:
    """Return the tool outputs without errors in each JSONL transcript record."""
    texts = [line.decode("utf-8", errors="replace") for line in lines]
    return read_answer({"op": "outputs", "lines": texts})["outputs"]
