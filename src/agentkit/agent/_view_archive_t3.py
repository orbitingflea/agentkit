"""Stored T3 threads from the cold archive."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from typing import Any

from agentkit._markdown import render
from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._view_archive_config import ArchiveConfig
from agentkit.agent._view_archive_index import IndexMatches, read_index, t3_member_name
from agentkit.agent._view_archive_pack import Member, load_member
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_types import (
    SessionEvent,
    SessionView,
    SessionViewKind,
    check_positive_int,
    validate_session_view_kind,
)

_TREE = "agent/design_tree"
T3_ARCHIVE_FORMAT = "t3thread1"


@dataclass(frozen=True)
class ThreadArchive:
    """The stored bytes of a T3 thread, which are decoded only for the view."""

    member: Member
    raw: bytes
    view_kind: SessionViewKind
    limit: int | None

    @cached_property
    def view(self) -> SessionView:
        return self.view_for_run(None)

    def view_for_run(self, run_id: str | None) -> SessionView:
        source = self.member.source
        header = {
            "thread_id": source.uid,
            "format": source.kind,
            "version": source.version,
            "metadata": self.member.metadata,
        }
        return decode_archived_thread(
            header, self.raw, view=self.view_kind, limit=self.limit, run_id=run_id
        )


def _design_tree(cards: Sequence[Mapping[str, Any]]) -> str:
    def named(section: str, ids: Sequence[str]) -> str:
        if not ids:
            return ""
        names = ", ".join(render(f"{_TREE}#name", id=id) for id in ids)
        return render(f"{_TREE}#{section}", names=names)

    blocks = [render(_TREE)]
    for card in cards:
        heading = render(f"{_TREE}#card", role=card["role"].capitalize(), id=card["id"])
        blocks.append(
            heading + named("parents", card["parents"]) + named("parts", card["parts"])
        )
        if card["quote"]:
            lines = card["quote"].split("\n")
            blocks.append(
                "\n".join(render(f"{_TREE}#quote", line=line) for line in lines)
            )
        if card["text"]:
            blocks.append(card["text"])
    return "\n\n".join(blocks)


def decode_archived_thread(
    header: Mapping[str, Any],
    raw: bytes,
    *,
    view: SessionViewKind,
    limit: int | None = None,
    run_id: str | None = None,
) -> SessionView:
    """Decode the bytes of a `t3thread1` thread whose header fields are already known."""
    uid, version = header["thread_id"], header["version"]
    if (
        header["format"] != T3_ARCHIVE_FORMAT
        or not isinstance(uid, str)
        or not uid
        or type(version) is not int
        or version < 1
        or not isinstance(header["metadata"], Mapping)
    ):
        raise SessionViewError(f"invalid {T3_ARCHIVE_FORMAT} thread header")
    request: dict[str, Any] = {
        "op": "archive",
        "size": len(raw),
        "thread_id": uid,
        "format": header["format"],
        "version": version,
        "metadata": header["metadata"],
        "view": view,
        "limit": limit,
        "templates": READER_TEMPLATES,
    }
    if run_id is not None:
        request["run_id"] = run_id
    try:
        answer = read_answer(request, [raw])
    except SessionViewError as exc:
        raise SessionViewError(
            {T3_ARCHIVE_FORMAT: uid, "version": version, "error": str(exc)}
        ) from exc
    thread = {
        **(header["metadata"] or {}),
        "thread_id": uid,
        "format": header["format"],
        "native": False,
        "version": version,
        "size": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "rows": answer["rows"],
        "turn_count": answer["turn_count"],
    }
    if answer["tree"]:
        thread["design_tree_markdown"] = _design_tree(answer["tree"])
    events = decode_events(answer)
    return SessionView(
        source="archive", provider="t3", thread=thread, view=view, events=events
    )


def decode_t3_archive_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> SessionView:
    """Decode a whole `t3thread1` thread, which names its own thread and version."""
    resolved_view = validate_session_view_kind(view)
    if limit is not None:
        check_positive_int(limit, "limit")
    try:
        header = json.loads(data)
        if not isinstance(header, Mapping):
            raise TypeError("expected JSON object")
        return decode_archived_thread(header, data, view=resolved_view, limit=limit)
    except (ValueError, KeyError, TypeError) as exc:
        raise SessionViewError(f"invalid {T3_ARCHIVE_FORMAT} thread: {exc}") from exc


def select_archived_events(
    view: SessionView,
    *,
    run_id: str | None,
    item_id: str | None,
    pos_start: int | None,
    pos_end: int | None,
) -> list[SessionEvent] | None:
    """Return the events that a source locator names, or None past the end of the thread."""
    if item_id is not None:
        found = [
            ev
            for ev in view.events
            if ev.item_id == item_id and (run_id is None or ev.run_id == run_id)
        ]
    elif pos_start is None:
        found = []
    else:
        end = pos_end if pos_end is not None else pos_start
        if end >= (view.thread or {}).get("turn_count", 0):
            return None
        found = [
            ev
            for ev in view.events
            if ev.line is not None and pos_start + 1 <= ev.line <= end + 1
        ]
    return [ev for ev in found if ev.kind != "tool_result"]


def read_t3_archive(
    config: ArchiveConfig,
    uid: str,
    *,
    view: SessionViewKind,
    limit: int | None,
    primary_only: bool = False,
    index: IndexMatches | None = None,
) -> ThreadArchive | None:
    if config.archive_index is None:
        return None
    matches = index or read_index(config.archive_index, thread_id=uid)
    rows = matches.rows(uid, "t3")
    rel = t3_member_name(uid)
    primary = [load_member(config, row) for row in rows if row.rel == rel]
    aliases = []
    warning = None
    for row in rows:
        if row.rel == rel or primary_only and row in matches.other_owners:
            continue
        try:
            aliases.append(load_member(config, row))
        except SessionViewError as exc:
            if row not in matches.other_owners or (
                not primary and not isinstance(exc.__cause__, FileNotFoundError)
            ):
                raise
            warning = exc
    if warning and not primary and not primary_only:
        raise warning
    members = primary if primary or primary_only else aliases
    if not members:
        return None
    threads = sorted({m.source.uid for m in members})
    if len(threads) != 1:
        raise SessionViewError({"alias": uid, "threads": threads})
    version = max(m.source.version for m in members)
    latest = [m for m in members if m.source.version == version]
    if len(latest) != 1:
        raise SessionViewError({"thread_id": threads[0], "version": version})
    member = latest[0]
    try:
        raw = member.read(config)
    except SessionViewError as exc:
        raise SessionViewError(
            {"t3thread1": member.source.uid, "version": version, "error": str(exc)}
        ) from exc
    if warning:
        logging.getLogger("agentkit").warning(warning)
    return ThreadArchive(member, raw, view, limit)
