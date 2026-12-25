"""Stored T3 threads from the cold archive."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from agentkit._markdown import render
from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._view_archive_config import ArchiveConfig
from agentkit.agent._view_archive_index import IndexMatches, read_index, t3_member_name
from agentkit.agent._view_archive_pack import Member, load_member
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_types import SessionView, SessionViewKind

_TREE = "agent/design_tree"


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object for `object_pairs_hook`, and reject a repeated field name."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("a field name is repeated")
    return fields


def check_t3_thread(
    thread_id: str, tables: Mapping[str, Iterable[dict[str, Any]]]
) -> frozenset[tuple[str, str]]:
    """Check the stored rows of a T3 thread without keeping them.

    Each row is a dict of JSON values. Return the driver and native ID of each
    session that the rows prove.
    """

    def lines() -> Iterator[bytes]:
        for name in sorted(tables):
            for row in tables[name]:
                yield json.dumps([name, row]).encode() + b"\n"
        yield b"null\n"

    try:
        known = read_answer({"op": "check", "thread_id": thread_id}, lines())
    except SessionViewError as exc:
        raise SessionViewError({"t3thread1": thread_id, "error": str(exc)}) from exc
    return frozenset(map(tuple, known))


@dataclass(frozen=True)
class ThreadArchive:
    """The stored bytes of a T3 thread, which are decoded only for the view."""

    member: Member
    raw: bytes
    view_kind: SessionViewKind
    limit: int | None

    @cached_property
    def view(self) -> SessionView:
        return _decode(self.member, self.raw, self.view_kind, self.limit)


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


def _decode(
    member: Member, raw: bytes, view: SessionViewKind, limit: int | None
) -> SessionView:
    src = member.source
    request = {
        "op": "archive",
        "size": len(raw),
        "thread_id": src.uid,
        "format": src.kind,
        "version": src.version,
        "metadata": member.metadata,
        "view": view,
        "limit": limit,
        "templates": READER_TEMPLATES,
    }
    try:
        answer = read_answer(request, [raw])
    except SessionViewError as exc:
        raise SessionViewError(
            {"t3thread1": src.uid, "version": src.version, "error": str(exc)}
        ) from exc
    thread = {
        **(member.metadata or {}),
        "thread_id": src.uid,
        "format": src.kind,
        "native": False,
        "version": src.version,
        "size": src.size,
        "sha256": src.digest,
        "rows": answer["rows"],
    }
    if answer["tree"]:
        thread["design_tree_markdown"] = _design_tree(answer["tree"])
    events = decode_events(answer)
    return SessionView(
        source="archive", provider="t3", thread=thread, view=view, events=events
    )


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
            {"t3thread1": member.source.uid, "version": version}
        ) from exc
    if warning:
        logging.getLogger("agentkit").warning(warning)
    return ThreadArchive(member, raw, view, limit)
