"""Portable copies of session transcripts, and source excerpts cut from those copies."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agentkit._source_hash import SourceRef
from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_stream_file import _slice_matching_bytes
from agentkit.agent._session_stream_t3 import T3SessionTarget, render_excerpt
from agentkit.agent._view import iter_t3_pages
from agentkit.agent._view_archive_t3 import (
    T3_ARCHIVE_FORMAT,
    decode_archived_thread,
    select_archived_events,
)
from agentkit.agent._view_render import render_trace_event
from agentkit.agent._view_snapshot import decode_t3_session_view


def export_t3_trace(target: T3SessionTarget) -> bytes:
    """Return the trace of the whole T3 thread as `thread show --json` data."""
    pages = list(
        iter_t3_pages(target.thread_id, base_dir=target.base_dir, after_position=-1)
    )
    items = [item for page in pages for item in page["items"]]
    if not items:
        raise SessionViewError(f"T3 thread {target.thread_id} has no items")
    return json.dumps({**pages[-1], "items": items}).encode("utf-8")


def _select_t3_items(
    ref: SourceRef, items: list[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    if ref.item_id is not None:
        return [item for item in items if item.get("itemId") == ref.item_id]
    if ref.run_id is not None:
        items = [item for item in items if item.get("runId") == ref.run_id]
    if not items or ref.pos_start is None:
        return []
    first = items[0]["position"] if ref.run_id is not None else 0
    start = first + ref.pos_start
    end = first + (ref.pos_end if ref.pos_end is not None else ref.pos_start)
    if items[-1]["position"] < end:
        return []
    return [item for item in items if start <= item["position"] <= end]


def excerpt_exported_session(ref: SourceRef, data: bytes) -> str | None:
    """Return the finished text that a session locator names in a stored copy, if present."""
    if ref.kind != "t3":
        _, excerpt = _slice_matching_bytes("", data, ref)
        return excerpt[1] if excerpt is not None else None
    try:
        thread = json.loads(data)
        if thread.get("format") == T3_ARCHIVE_FORMAT:
            view = decode_archived_thread(
                thread, data, view="activity", run_id=ref.run_id
            )
            if (view.thread or {}).get("thread_id") != ref.session_id:
                return None
            archived = select_archived_events(
                view,
                run_id=ref.run_id,
                item_id=ref.item_id,
                pos_start=ref.pos_start,
                pos_end=ref.pos_end,
            )
            return render_excerpt(archived or ()) or None
        items = _select_t3_items(ref, thread["items"])
        thread_info = thread.get("thread")
        raw_id = (
            thread_info.get("threadId") if isinstance(thread_info, Mapping) else None
        )
        if not isinstance(raw_id, str) or raw_id.strip() != ref.session_id:
            return None
    except (AttributeError, ValueError, KeyError, TypeError) as exc:
        raise SessionViewError(f"invalid stored T3 thread: {exc}") from exc
    if not items or any(item.get("finalized") is not True for item in items):
        return None
    part = json.dumps({**thread, "items": items}).encode("utf-8")
    events = decode_t3_session_view(part, view="trace").events
    texts = (render_trace_event(ev) for ev in events)
    return "\n".join(text for text in texts if text) or None
