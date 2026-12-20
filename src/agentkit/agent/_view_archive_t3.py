from __future__ import annotations

import base64
import json
import logging
import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from operator import itemgetter
from typing import Any, NamedTuple

from agentkit.agent._errors import SessionViewError
from agentkit.agent._parse import clean_text
from agentkit.agent._view_archive_config import ArchiveConfig
from agentkit.agent._view_archive_index import IndexMatches, read_index, t3_member_name
from agentkit.agent._view_archive_pack import Member, load_member
from agentkit.agent._view_decode import filter_session_events
from agentkit.agent._view_text import (
    classify_user_text,
    clean_json_value,
    decode_tool_args,
    render_t3_voice_text,
    unwrap_tool_call,
)
from agentkit.agent._view_types import (
    SessionEvent,
    SessionEventKind,
    SessionView,
    SessionViewKind,
)

_PREFIX = "orchestration_v2_projection_"
_TREE_TABLE = "fork_tree_chat_nodes"
FAILURE_TABLES = tuple(_PREFIX + name for name in ("runs", "run_attempts", "nodes"))
_Row = dict[str, Any]
_Tables = dict[str, list[_Row]]


class ThreadArchive(NamedTuple):
    raw: bytes
    view: SessionView


def _object(pairs: list[tuple[str, Any]]) -> _Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _payload(row: _Row) -> _Row:
    payload = json.loads(row["payload_json"], object_pairs_hook=_object)
    if (
        not isinstance(payload, dict)
        or payload.get("threadId", row["thread_id"]) != row["thread_id"]
    ):
        raise ValueError
    return clean_json_value(payload) if "\\u" in row["payload_json"] else payload


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def _tables(data: _Row, uid: str) -> _Tables:
    tables = data["tables"]
    if not isinstance(tables, dict) or len(tables[_PREFIX + "threads"]) != 1:
        raise ValueError
    for name, rows in tables.items():
        if not name or not isinstance(rows, list):
            raise ValueError
        for row in rows:
            if not isinstance(row, dict) or not (
                row["thread_id"] == uid
                or name == _PREFIX + "subagents"
                and row["child_thread_id"] == uid
            ):
                raise ValueError
            for value in row.values():
                if isinstance(value, dict) and value.keys() == {"base64"}:
                    base64.b64decode(_text(value["base64"]), validate=True)
                elif value is None or type(value) in (str, int):
                    continue
                elif not isinstance(value, float) or not math.isfinite(value):
                    raise ValueError
    thread = _payload(tables[_PREFIX + "threads"][0])
    if thread.get("id", uid) != uid:
        raise ValueError
    return tables


def _aliases(tables: _Tables, uid: str) -> set[tuple[str, str]]:
    aliases = set()
    drivers = {}
    for row in tables.get(_PREFIX + "provider_threads", []):
        driver = drivers[row["provider_thread_id"]] = row["driver"]
        ref = _payload(row).get("nativeThreadRef")
        if ref and ref.get("driver") == driver and ref.get("strength") == "strong":
            aliases.add((driver, ref["nativeId"]))
    for row in tables.get(_PREFIX + "run_attempts", []):
        native = _payload(row).get("nativeThreadId")
        if native and row["provider_thread_id"] in drivers:
            aliases.add((drivers[row["provider_thread_id"]], native))
    for row in tables.get(_PREFIX + "subagents", []):
        if row["child_thread_id"] != uid:
            continue
        task = _payload(row)
        ref = task.get("nativeTaskRef")
        if (
            task.get("childThreadId") == uid
            and task.get("driver") == "claudeAgent"
            and ref
            and ref.get("driver") == "claudeAgent"
            and ref.get("strength") == "strong"
        ):
            aliases.add(("claudeAgent", ref["nativeId"]))
    return aliases


_TOOL_INPUTS = {
    "file_change": ("fileName", "additions", "deletions", "changes"),
    "file_search": ("pattern",),
    "web_search": ("patterns",),
    "subagent": ("prompt", "childThreadId", "providerInstanceId"),
}


def _message(role: str, row: _Row, payload: _Row) -> Iterator[SessionEvent]:
    text = _text(payload["text"])
    from_voice: bool | None = None
    parts: list[tuple[SessionEventKind, str]]
    if role == "assistant":
        parts = [("assistant", text)]
    elif role == "system" or payload.get("createdBy") == "system":
        parts = [("notice", text)]
    elif payload.get("createdBy") == "agent" or payload.get("senderThreadId"):
        parts = [("agent_message", text)]
    elif payload.get("voiceTranscripts"):
        parts = [("user", render_t3_voice_text(text, payload))]
        from_voice = True
    else:
        parts = classify_user_text(text)
    for kind, body in parts:
        yield SessionEvent(
            kind=kind,
            text=body,
            ts=row.get("created_at")
            or payload.get("startedAt")
            or row.get("updated_at"),
            item_id=row.get("turn_item_id", row.get("message_id")),
            run_id=row.get("run_id"),
            from_voice=from_voice,
        )


def decode_t3_turns(
    rows: list[_Row], messages: dict[str, tuple[_Row, _Row]], view: SessionViewKind
) -> Iterator[SessionEvent]:
    previous = None
    for row in rows:
        order = row["ordinal"], _text(row["turn_item_id"])
        if type(order[0]) is not int or previous is not None and order <= previous:
            raise ValueError
        previous = order
        p = _payload(row)
        kind = _text(row["type"])
        if p["type"] != kind:
            raise ValueError
        ts = p.get("startedAt") or row.get("updated_at")
        run_id = row.get("run_id")
        if kind in ("user_message", "assistant_message"):
            role = kind.removesuffix("_message")
            message = messages.pop(p["messageId"], None)
            if message is not None:
                stored, payload = message
                if (role == "assistant") != (stored["role"] == "assistant"):
                    raise ValueError
                role = stored["role"]
                row = {
                    **stored,
                    **row,
                    "run_id": row.get("run_id") or stored.get("run_id"),
                }
                p = {**p, **payload}
            elif p.get("textOmitted"):
                raise ValueError
            yield from _message(role, row, p)
        elif kind == "reasoning":
            yield SessionEvent(
                kind="thinking",
                text=_text(p["text"]),
                ts=ts,
                item_id=order[1],
                run_id=run_id,
            )
        elif kind == "proposed_plan":
            yield SessionEvent(
                kind="assistant",
                text=_text(p["markdown"]),
                ts=ts,
                item_id=order[1],
                run_id=run_id,
            )
        elif kind in ("command_execution", "dynamic_tool") or kind in _TOOL_INPUTS:
            if view == "messages":
                if p.get("parentItemId") is not None or row.get("status") not in (
                    None,
                    "completed",
                ):
                    continue
                ts = p.get("completedAt") or row.get("updated_at") or ts
            if kind == "command_execution":
                args = {"command": _text(p["input"])}
            elif kind == "dynamic_tool":
                args = decode_tool_args(p["input"])
            else:
                args = {key: p[key] for key in _TOOL_INPUTS[kind] if key in p}
            name, proxy, args = unwrap_tool_call(_text(p.get("toolName") or kind), args)
            output = p.get("output", p.get("result", p.get("results")))
            yield SessionEvent(
                kind="tool_call",
                ts=ts,
                tool_name=name,
                proxy_name=proxy,
                args=args,
                item_id=order[1],
                run_id=run_id,
                output=(
                    output
                    if output is None or isinstance(output, str)
                    else json.dumps(output, ensure_ascii=False)
                ),
                exit_code=p.get("exitCode"),
                is_error=bool(
                    row.get("status") == "failed"
                    or p.get("exitCode")
                    or p.get("outputIndicatesFailure")
                ),
            )
        elif kind == "error":
            yield SessionEvent(
                kind="tool_result",
                is_error=True,
                text=row["payload_json"],
                ts=ts,
                item_id=order[1],
                run_id=run_id,
            )
        else:
            yield SessionEvent(
                kind="notice",
                text=row["payload_json"],
                ts=ts,
                item_id=order[1],
                run_id=run_id,
            )


def _timed(event: SessionEvent) -> tuple[SessionEvent, datetime | None]:
    if not event.ts:
        return event, None
    when = datetime.fromisoformat(event.ts)
    return (event, when) if when.tzinfo else (replace(event, ts=None), None)


def merge_t3_events(
    turns: list[SessionEvent], extra: list[SessionEvent]
) -> Iterator[SessionEvent]:
    by_run: dict[str | None, list[tuple[datetime, int]]] = {None: []}
    start = datetime.min.replace(tzinfo=UTC)
    for i, turn in enumerate(turns):
        turns[i], when = _timed(turn)
        for key in (None, turn.run_id) if turn.run_id else (None,):
            order = by_run.setdefault(key, [])
            latest = order[-1][0] if order else start
            order.append((max(latest, when or start), i))

    slots: dict[int, list[tuple[datetime | None, SessionEvent]]] = {}
    for event, when in map(_timed, extra):
        order = by_run.get(event.run_id, by_run[None])
        slot = order[-1][1] + 1 if order else 0
        if when is not None:
            pos = bisect_right(order, when, key=itemgetter(0))
            if pos < len(order):
                slot = order[pos][1]
        slots.setdefault(slot, []).append((when, event))

    for slot in range(len(turns) + 1):
        if slot in slots:
            for _, event in sorted(
                slots[slot], key=lambda pair: (pair[0] is None, pair[0])
            ):
                yield event
        if slot < len(turns):
            yield turns[slot]


def _events(tables: _Tables, view: SessionViewKind) -> Iterator[SessionEvent]:
    messages = {}
    for row in tables[_PREFIX + "messages"]:
        key = _text(row["message_id"])
        p = _payload(row)
        if (
            key in messages
            or p.get("id", key) != key
            or not isinstance(p.get("text"), str)
            or row["role"] not in ("user", "assistant", "system")
            or p.get("role", row["role"]) != row["role"]
        ):
            raise ValueError
        messages[key] = row, p
    turns = list(decode_t3_turns(tables[_PREFIX + "turn_items"], messages, view))
    extra = [e for row, p in messages.values() for e in _message(row["role"], row, p)]
    for name in FAILURE_TABLES:
        for row in tables.get(name, []):
            if row.get("status") == "failed":
                p = _payload(row)
                extra.append(
                    SessionEvent(
                        kind="tool_result",
                        is_error=True,
                        text=row["payload_json"],
                        run_id=row.get("run_id"),
                        ts=row.get("completed_at")
                        or p.get("completedAt")
                        or row.get("started_at")
                        or p.get("startedAt")
                        or row.get("requested_at"),
                    )
                )
    yield from merge_t3_events(turns, extra)


class _TreeNode(NamedTuple):
    card_id: str
    seq: int
    role: str
    body: str
    quote: str | None
    parents: tuple[str, ...]
    merged: tuple[str, ...]
    consolidated_by: str | None


def _id_list(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    parsed = json.loads(_text(raw), object_pairs_hook=_object)
    if not isinstance(parsed, list):
        raise TypeError
    ids: list[str] = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            raise ValueError
        ids.append(clean_text(item))
    return tuple(ids)


def _visible_id(card_id: str, by_id: dict[str, _TreeNode]) -> str | None:
    current: str | None = card_id
    seen: set[str] = set()
    while current is not None and current not in seen:
        seen.add(current)
        node = by_id.get(current)
        if node is None:
            return None
        if node.consolidated_by is None:
            return node.card_id
        current = node.consolidated_by
    return None


def _decode_design_tree(rows: list[_Row]) -> str:
    nodes: list[_TreeNode] = []
    by_id: dict[str, _TreeNode] = {}
    for row in rows:
        card_id = clean_text(_text(row["id"]))
        if not card_id or card_id in by_id:
            raise ValueError
        seq = row["seq"]
        if type(seq) is not int:
            raise TypeError
        role = clean_text(_text(row["role"]))
        if not role:
            raise ValueError
        raw_quote = row.get("quote")
        quote = clean_text(_text(raw_quote)).strip() if raw_quote is not None else ""
        raw_consolidated = row.get("consolidated_by_id")
        consolidated_by = (
            clean_text(_text(raw_consolidated)) if raw_consolidated is not None else ""
        )
        node = _TreeNode(
            card_id=card_id,
            seq=seq,
            role=role,
            body=clean_text(_text(row["text"])),
            quote=quote or None,
            parents=_id_list(row.get("parents_json")),
            merged=_id_list(row.get("consolidated_from_json")),
            consolidated_by=consolidated_by or None,
        )
        nodes.append(node)
        by_id[card_id] = node

    visible = sorted(
        (node for node in nodes if node.consolidated_by is None),
        key=lambda node: (node.seq, node.card_id),
    )
    if not visible:
        return ""
    blocks = ["## Design Tree"]
    for node in visible:
        mapped_parents = list(
            dict.fromkeys(
                target
                for parent_id in node.parents
                if (target := _visible_id(parent_id, by_id)) is not None
                and target != node.card_id
            )
        )
        heading = f"### {node.role.capitalize()} `{node.card_id}`"
        if mapped_parents:
            heading += " · Reply to " + ", ".join(f"`{pid}`" for pid in mapped_parents)
        if node.merged:
            heading += " · Consolidates " + ", ".join(f"`{cid}`" for cid in node.merged)
        blocks.append(heading)
        if node.quote:
            blocks.append("> " + node.quote.replace("\n", "\n> "))
        if node.body:
            blocks.append(node.body)
    return "\n\n".join(blocks)


def _decode(
    member: Member, raw: bytes, view: SessionViewKind, limit: int | None
) -> ThreadArchive:
    src = member.source
    try:
        data = json.loads(raw.decode(), object_pairs_hook=_object)
        metadata = member.metadata
        if (
            not isinstance(data, dict)
            or not metadata
            or data["format"] != src.kind
            or data["thread_id"] != src.uid
            or type(data["version"]) is not int
            or data["version"] != src.version
            or data["metadata"] != metadata
            or not _text(metadata["snapshot"])
            or not isinstance(metadata["gaps"], list)
            or not all(_text(gap) for gap in metadata["gaps"])
        ):
            raise ValueError
        tables = _tables(data, src.uid)
        evidence = _aliases(tables, src.uid)
        aliases = metadata["aliases"]
        if not isinstance(aliases, list):
            raise TypeError
        for alias in aliases:
            if (
                not isinstance(alias, list)
                or len(alias) != 2
                or not all(_text(part) for part in alias)
                or tuple(alias) not in evidence
            ):
                raise ValueError
        events = filter_session_events(tuple(_events(tables, view)), view)
        thread = {
            **metadata,
            "thread_id": src.uid,
            "format": src.kind,
            "native": False,
            "version": src.version,
            "size": src.size,
            "sha256": src.digest,
            "rows": {name: len(rows) for name, rows in tables.items()},
        }
        if view == "messages" and (
            tree := _decode_design_tree(tables.get(_TREE_TABLE, []))
        ):
            thread["design_tree_markdown"] = tree
        return ThreadArchive(
            raw,
            SessionView(
                source="archive",
                provider="t3",
                thread=thread,
                view=view,
                events=events[-limit:] if limit else events,
            ),
        )
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise SessionViewError({"t3thread1": src.uid, "version": src.version}) from exc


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
    archive = _decode(member, raw, view, limit)
    if warning:
        logging.getLogger("agentkit").warning(warning)
    return archive
