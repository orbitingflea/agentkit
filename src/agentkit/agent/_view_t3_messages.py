"""Supplement a T3 messages view with thread-local records."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_t3 import decode_t3_turns, merge_t3_events
from agentkit.agent._view_chat import CHAT_COMMAND
from agentkit.agent._view_decode import filter_session_events
from agentkit.agent._view_design_tree import read_design_tree
from agentkit.agent._view_types import SessionEvent, SessionView


def _commands(db: sqlite3.Connection, thread_id: str) -> list[SessionEvent]:
    columns = {
        row[1]
        for row in db.execute(
            "PRAGMA table_info(orchestration_v2_projection_turn_items)"
        )
    }
    if "payload_json" not in columns:
        return []
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute(
        """SELECT * FROM orchestration_v2_projection_turn_items
           WHERE thread_id = ? AND type IN ('command_execution', 'dynamic_tool')
             AND status = 'completed' AND instr(payload_json, ?) > 0
           ORDER BY ordinal, turn_item_id""",
        (thread_id, CHAT_COMMAND),
    )
    return list(decode_t3_turns([dict(row) for row in rows], {}, "messages"))


def local_state(base_dir: str | None) -> Path | None:
    base = Path(base_dir).expanduser() if base_dir else Path.home() / ".t3"
    state = base / "userdata" / "statev2.sqlite"
    return state if state.is_file() else None


def read_local_messages(
    state: Path | None, thread_id: str, view: SessionView, limit: int | None
) -> SessionView:
    if state is None:
        return view
    try:
        uri = state.absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("BEGIN")
            tree = read_design_tree(db, thread_id)
            commands = _commands(db, thread_id) if view.source == "t3" else []
        events = view.events
        if commands:
            events = tuple(merge_t3_events(list(events), commands))
        if view.source == "t3":
            events = filter_session_events(events, "messages")
            if limit:
                events = events[-limit:]
        thread = view.thread
        if tree:
            thread = {**(thread or {}), "design_tree_markdown": tree}
        return replace(view, events=events, thread=thread)
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        raise SessionViewError(f"Could not read T3 messages: {exc}") from exc
