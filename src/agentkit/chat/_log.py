"""Append-only JSONL message log codec, torn-tail recovery, and folding."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from agentkit.chat._fsio import append_line, read_lines
from agentkit.chat._types import LogEntry, Message, MessageRole, ThreadLog

_ADD_FIELDS = frozenset({"op", "id", "role", "text", "ts", "ext_id"})
_ADD_OPTIONAL_FIELDS = frozenset(
    {"reply_to", "files", "author_id", "reply_hint", "addressed", "blocks_post"}
)
_EDIT_FIELDS = frozenset({"op", "id", "text"})
_EDIT_OPTIONAL_FIELDS = frozenset({"ext_id"})
_DELETE_FIELDS = frozenset({"op", "id"})

_FoldFn = Callable[[dict[str, Any], list[LogEntry], dict[str, int], Path, int], None]


def is_file_names(value: object) -> bool:
    """Return True when `value` is a list of non-empty attachment filename strings."""
    return isinstance(value, list) and all(
        isinstance(name, str) and name for name in value
    )


def encode_add(message: Message, ext_id: str = "") -> dict[str, Any]:
    """Encode an `add` record matching `ThreadStore`'s JSONL schema."""
    record: dict[str, Any] = {
        "op": "add",
        "id": message.id,
        "role": message.role,
        "text": message.text,
        "ts": message.ts,
        "ext_id": ext_id,
    }
    if message.reply_to:
        record["reply_to"] = message.reply_to
    if message.files:
        record["files"] = list(message.files)
    if message.author_id is not None:
        record["author_id"] = message.author_id
    if message.reply_hint is not None:
        record["reply_hint"] = message.reply_hint
    if not message.addressed:
        record["addressed"] = False
    if not message.blocks_post:
        record["blocks_post"] = False
    return record


def encode_edit(msg_id: str, text: str, *, ext_id: str | None = None) -> dict[str, Any]:
    """Encode an `edit` record matching `ThreadStore`'s JSONL schema."""
    record: dict[str, Any] = {"op": "edit", "id": msg_id, "text": text}
    if ext_id is not None:
        record["ext_id"] = ext_id
    return record


def encode_delete(msg_id: str) -> dict[str, Any]:
    """Encode a `delete` record matching `ThreadStore`'s JSONL schema."""
    return {"op": "delete", "id": msg_id}


def append_record(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSONL record to `path`, truncating any torn EOF fragment first."""
    append_line(path, json.dumps(dict(record), ensure_ascii=False))


def _fold_add(
    raw: dict[str, Any],
    items: list[LogEntry],
    index: dict[str, int],
    path: Path,
    line_no: int,
) -> None:
    reply_to = raw.get("reply_to", "")
    files = raw.get("files", [])
    author_id = raw.get("author_id")
    reply_hint = raw.get("reply_hint")
    addressed = raw.get("addressed", True)
    blocks_post = raw.get("blocks_post", True)
    if (
        raw.keys() - _ADD_OPTIONAL_FIELDS != _ADD_FIELDS
        or not all(isinstance(raw[field], str) for field in _ADD_FIELDS)
        or not isinstance(reply_to, str)
        or not is_file_names(files)
        or not isinstance(author_id, (str, type(None)))
        or not isinstance(reply_hint, (str, type(None)))
        or not isinstance(addressed, bool)
        or not isinstance(blocks_post, bool)
    ):
        raise ValueError(f"Malformed add record at {path}:{line_no}")
    role = raw["role"]
    if role not in ("user", "agent"):
        raise ValueError(f"Invalid message role {role!r} at {path}:{line_no}")
    msg_id = raw["id"]
    if msg_id in index:
        raise ValueError(f"Duplicate message id {msg_id!r} at {path}:{line_no}")
    index[msg_id] = len(items)
    items.append(
        LogEntry(
            message=Message(
                id=msg_id,
                role=cast(MessageRole, role),
                text=raw["text"],
                ts=raw["ts"],
                reply_to=reply_to,
                files=tuple(files),
                author_id=author_id,
                reply_hint=reply_hint,
                addressed=addressed,
                blocks_post=blocks_post,
            ),
            deleted=False,
            ext_id=raw["ext_id"],
        )
    )


def _fold_edit(
    raw: dict[str, Any],
    items: list[LogEntry],
    index: dict[str, int],
    path: Path,
    line_no: int,
) -> None:
    if (
        raw.keys() - _EDIT_OPTIONAL_FIELDS != _EDIT_FIELDS
        or not all(isinstance(raw[field], str) for field in _EDIT_FIELDS)
        or ("ext_id" in raw and not isinstance(raw["ext_id"], str))
    ):
        raise ValueError(f"Malformed edit record at {path}:{line_no}")
    msg_id = raw["id"]
    pos = index.get(msg_id)
    if pos is None:
        raise ValueError(f"Edit for unknown id {msg_id!r} at {path}:{line_no}")
    prev = items[pos]
    if prev.deleted:
        raise ValueError(f"Edit for deleted id {msg_id!r} at {path}:{line_no}")
    items[pos] = LogEntry(
        message=dataclasses.replace(prev.message, text=raw["text"]),
        deleted=False,
        ext_id=raw.get("ext_id", prev.ext_id),
    )


def _fold_delete(
    raw: dict[str, Any],
    items: list[LogEntry],
    index: dict[str, int],
    path: Path,
    line_no: int,
) -> None:
    if raw.keys() != _DELETE_FIELDS or not all(
        isinstance(raw[field], str) for field in _DELETE_FIELDS
    ):
        raise ValueError(f"Malformed delete record at {path}:{line_no}")
    msg_id = raw["id"]
    pos = index.get(msg_id)
    if pos is None:
        raise ValueError(f"Delete for unknown id {msg_id!r} at {path}:{line_no}")
    prev = items[pos]
    if prev.deleted:
        raise ValueError(
            f"Delete for already-deleted id {msg_id!r} at {path}:{line_no}"
        )
    items[pos] = dataclasses.replace(prev, deleted=True)


_FOLD_OPS: dict[str, _FoldFn] = {
    "add": _fold_add,
    "edit": _fold_edit,
    "delete": _fold_delete,
}


def read_log(path: Path) -> ThreadLog:
    """Read and fold `path` into an immutable `ThreadLog`, dropping a torn EOF line."""
    items: list[LogEntry] = []
    index: dict[str, int] = {}
    for line_no, line in enumerate(read_lines(path), start=1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or "op" not in raw:
            raise ValueError(f"Malformed message record at {path}:{line_no}")
        op = raw["op"]
        if not isinstance(op, str) or op not in _FOLD_OPS:
            raise ValueError(f"Unknown message op {op!r} at {path}:{line_no}")
        _FOLD_OPS[op](raw, items, index, path, line_no)
    return ThreadLog(tuple(items))
