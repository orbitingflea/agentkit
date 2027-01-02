"""Decode stored T3 thread JSON and 3-CLI JSONL bytes into SessionView."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._view_archive_config import ArchiveMatch
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_decode import read_file_view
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
    )


def decode_t3_session_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> SessionView:
    """Decode stored T3 `thread show --json` bytes into a projected SessionView."""
    resolved_view = validate_session_view_kind(view)
    if limit is not None:
        check_positive_int(limit, "limit")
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


def read_file_session_view(
    path: Path | str | None,
    data: bytes | None = None,
    *,
    source: SessionSourceKind,
    view: SessionViewKind,
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
) -> SessionView:
    """Return the view of a transcript file, or of its bytes when the caller has them."""
    answer = read_file_view(
        path, data, view=view, start_line=start_line, end_line=end_line, limit=limit
    )
    return SessionView(
        source=source,
        view=view,
        events=decode_events(answer),
        provider=answer["provider"],
        total_lines=answer["total_lines"],
    )


def read_match_session_view(
    file: Path | ArchiveMatch,
    *,
    source: SessionSourceKind,
    view: SessionViewKind,
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
) -> SessionView:
    """Read a local path or archived match into a SessionView, preserving archive provider fallback."""
    match = file if isinstance(file, ArchiveMatch) else ArchiveMatch(file)
    session_view = read_file_session_view(
        match.path,
        match.read() if match.read else None,
        source=source,
        view=view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
    )
    if session_view.provider is None and match.provider is not None:
        return replace(session_view, provider=match.provider)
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
    return read_file_session_view(
        path,
        data,
        source=source,
        view=resolved_view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
    )
