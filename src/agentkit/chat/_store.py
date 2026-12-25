"""Per-thread JSON metadata and append-only JSONL message persistence."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from agentkit.chat import _log
from agentkit.chat._attachments import (
    Attachment,
    StagedFiles,
    keep_staged,
    open_stored_attachments,
    staged_attachments,
)
from agentkit.chat._fsio import atomic_write_text, fsync_dir
from agentkit.chat._types import LogEntry, Message, MessageRole, Thread, ThreadLog
from agentkit.chat._validate import ThreadStatus, check_str, is_valid_segment, segment

_KEYS = ("id", "key", "title", "session_id", "status")
_FIELDS = frozenset(_KEYS)
_OPT = frozenset(
    {"title_auto", "title_prev", "title_shown", "adoption_floor", "follow"}
)
_SCAN_ERRS = (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError)
__all__ = ["ThreadStore", "check_opt_uint"]


def _is_uint(v: object) -> bool:
    return v is None or (type(v) is int and v >= 0)


def check_opt_uint(value: object, field: str) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | None):
        raise TypeError(f"{field} must be an int or None")
    if value is not None and value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _match_ext(entries: Sequence[LogEntry], ext_id: str) -> LogEntry | None:
    if not ext_id:
        return None
    for r in entries:
        if r.ext_id == ext_id:
            return r
    return next((r for r in entries if ext_id in r.ext_id.split(",")), None)


class ThreadStore:
    """Per-thread JSON metadata and JSONL log store; sole owner of `_meta_lock`."""

    def __init__(self, data_dir: str | Path) -> None:
        self._root, self._meta_lock = Path(data_dir), threading.Lock()

    def locked(self) -> AbstractContextManager[bool]:
        return self._meta_lock

    def _path(self, p: str, tid: str, ext: str) -> Path:
        s = segment
        return self._root / s(p, "project") / "threads" / f"{s(tid, 'thread_id')}{ext}"

    def _jsons(self, p: str) -> list[Path]:
        d = self._root / segment(p, "project") / "threads"
        return (
            [f for f in sorted(d.glob("*.json")) if f.name[0] != "."]
            if d.is_dir()
            else []
        )

    def create_empty_log(self, p: str, tid: str) -> None:
        path = self._path(p, tid, ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        existed, fd = path.exists(), os.open(path, os.O_WRONLY | os.O_CREAT, 0o666)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if not existed:
            fsync_dir(path.parent)

    def load(self, p: str, tid: str) -> Thread | None:
        path = self._path(p, tid, ".json")
        return _read_thread(path) if path.exists() else None

    def require(self, p: str, tid: str) -> Thread:
        if (t := self.load(p, tid)) is None:
            raise RuntimeError(f"Thread missing from store: {tid}")
        return t

    def find_thread(self, p: str, key: str, tid: str | None = None) -> Thread | None:
        if tid is not None and (t := self.load(p, tid)) and t.key == key:
            return t
        return self.find_by_key(p, key)

    def resolve(
        self, ref: str, ok: Sequence[str], ch: str | None, pref: str | None
    ) -> tuple[str, Thread]:
        def _hit(c: str) -> Thread | None:
            return (
                self.find_by_key(c, ref) or self.load_exact(c, ref) if c in ok else None
            )

        with self._meta_lock:
            if ch is not None:
                if t := _hit(ch):
                    return ch, t
                raise ValueError(f"Unknown thread {ref!r} in channel {ch!r}")
            if pref is not None and (t := _hit(pref)):
                return pref, t
            by_id = [(p, t) for p in ok if (t := self.load_exact(p, ref))]
            hits = by_id or [(p, t) for p in ok if (t := self.find_by_key(p, ref))]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"Unknown thread: {ref!r}")
        names = ", ".join(sorted(p for p, _ in hits))
        kind = "ID" if by_id else "key"
        raise ValueError(
            f"Thread {kind} {ref!r} is in several channels; pass --channel: {names}"
        )

    def mark_title_shown(
        self, p: str, key: str, title: str, op: str, tid: str | None
    ) -> bool:
        with self._meta_lock:
            if (t := self.find_thread(p, key, tid)) is None:
                return False
            cur = t.title_shown
            if op == "record":
                upd = tuple(x for x in cur if x != title) + (title,)
                res, chg = title not in cur, upd != cur or t.title_prev is not None
            elif op == "unrecord":
                chg = res = len(cur) > 1 and cur[0] != title and title in cur
                upd = tuple(x for x in cur if x != title) if chg else cur
            else:
                ok = title in cur or title == t.title
                upd = (title,) if ok else cur
                chg = res = ok and (cur != (title,) or t.title_prev is not None)
            if chg:
                t.title_shown, t.title_prev = upd, None
                self.save(p, t)
            return res

    def resolve_key(self, p: str, key: str) -> str:
        with self._meta_lock:
            if (t := self.find_by_key(p, key)) is None:
                raise ValueError(f"Unknown thread key: {key!r}")
            return t.id

    def save(self, p: str, t: Thread) -> None:
        auto = check_opt_uint(t.title_auto, "title_auto")
        if t.title_prev is not None and not isinstance(t.title_prev, str):
            raise TypeError("title_prev must be a string or None")
        ts = t.title_shown
        if not isinstance(ts, tuple) or not all(isinstance(x, str) for x in ts):
            raise TypeError("title_shown must be a tuple of strings")
        if not isinstance(t.follow, bool):
            raise TypeError("follow must be a bool")
        floor, shown, t.title_prev = (
            check_opt_uint(t.adoption_floor, "adoption_floor"),
            tuple(dict.fromkeys(ts)),
            None,
        )
        rec: dict[str, Any] = {k: getattr(t, k) for k in _KEYS}
        if auto is not None:
            rec["title_auto"] = auto
        if shown not in ((), (t.title,)):
            rec["title_shown"] = list(shown)
        if floor is not None:
            rec["adoption_floor"] = floor
        if not t.follow:
            rec["follow"] = False
        body = json.dumps(rec, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(self._path(p, t.id, ".json"), body, prefix=f".{t.id}.")

    def list_all(self, p: str) -> list[Thread]:
        return [_read_thread(f) for f in self._jsons(p)]

    def scan(self, p: str) -> list[tuple[str, Thread | Exception]]:
        rows: list[tuple[str, Thread | Exception]] = []
        for f in self._jsons(p):
            try:
                rows.append((f.stem, _read_thread(f)))
            except FileNotFoundError:
                continue
            except _SCAN_ERRS as exc:
                rows.append((f.stem, exc))
        return rows

    def scan_all(
        self, project_filter: Callable[[str], bool] | None = None
    ) -> list[tuple[str, str, Thread | Exception]]:
        with self._meta_lock:
            projs = self.list_projects()
        rows: list[tuple[str, str, Thread | Exception]] = []
        for p in projs:
            if project_filter is None or project_filter(p):
                with self._meta_lock:
                    try:
                        rows.extend((p, tid, item) for tid, item in self.scan(p))
                    except (OSError, ValueError) as exc:
                        rows.append((p, "", exc))
        return rows

    def find_by_key(self, p: str, key: str) -> Thread | None:
        return next((t for t in self.list_all(p) if t.key == key), None)

    def list_projects(self) -> list[str]:
        if not self._root.is_dir():
            return []
        return [
            d.name
            for d in sorted(self._root.iterdir())
            if d.is_dir() and is_valid_segment(d.name) and (d / "threads").is_dir()
        ]

    def load_exact(self, p: str, tid: str) -> Thread | None:
        if is_valid_segment(tid) and tid[0] != ".":
            with contextlib.suppress(FileNotFoundError):
                d = self._root / segment(p, "project") / "threads"
                if f"{tid}.json" in os.listdir(d):
                    return self.load(p, tid)
        return None

    def find_by_id(self, tid: str) -> list[tuple[str, Thread]]:
        if not is_valid_segment(tid) or tid[0] == ".":
            return []
        return [(p, t) for p in self.list_projects() if (t := self.load_exact(p, tid))]

    def append_message(
        self,
        p: str,
        tid: str,
        role: MessageRole,
        text: str,
        ext_id: str = "",
        reply_to: str = "",
        files: Sequence[str] = (),
        author_id: str | None = None,
        *,
        reply_hint: str | None = None,
        addressed: bool = True,
        blocks_post: bool = True,
        staged: StagedFiles | None = None,
    ) -> Message:
        """Append a message; `staged` files are kept with it and name its `files`."""
        for v, nm in ((author_id, "author_id"), (reply_hint, "reply_hint")):
            if v is not None and not isinstance(v, str):
                raise TypeError(f"{nm} must be a string or None")
        if not isinstance(addressed, bool):
            raise TypeError("addressed must be a bool")
        if not isinstance(blocks_post, bool):
            raise TypeError("blocks_post must be a bool")
        check_str(ext_id, "ext_id")
        check_str(reply_to, "reply_to")
        if (
            isinstance(files, str)
            or not isinstance(files, Sequence)
            or not _log.is_file_names(list(files))
        ):
            raise TypeError("files must be a sequence of non-empty strings")
        path = self._path(p, tid, ".jsonl")
        mid = f"m-{len(_log.read_log(path).entries) + 1}-{secrets.token_hex(3)}"
        if staged:
            staging, files = staged
            keep_staged(staging, self._files_dir(p, tid, mid))
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        msg = Message(
            mid,
            role,
            text,
            ts,
            reply_to,
            tuple(files),
            author_id,
            reply_hint,
            addressed,
            blocks_post,
        )
        _log.append_record(path, _log.encode_add(msg, ext_id=ext_id))
        return msg

    def _files_dir(self, p: str, tid: str, mid: str) -> Path:
        return self._path(p, tid, ".files") / segment(mid, "msg_id")

    def staged_files(
        self, p: str, files: object
    ) -> AbstractContextManager[StagedFiles | None]:
        """Copy inbound files for `append_message`; call without holding the lock."""
        return staged_attachments(self._root / segment(p, "project") / "threads", files)

    def open_files(
        self, p: str, tid: str, msg: Message, stack: contextlib.ExitStack
    ) -> list[Attachment]:
        return open_stored_attachments(
            self._files_dir(p, tid, msg.id), msg.files, stack
        )

    def append_edit(
        self, p: str, tid: str, mid: str, text: str, *, ext_id: str | None = None
    ) -> None:
        if ext_id is not None and not isinstance(ext_id, str):
            raise TypeError("ext_id must be a string or None")
        path = self._path(p, tid, ".jsonl")
        _require_live(path, check_str(mid, "msg_id"))
        _log.append_record(
            path, _log.encode_edit(mid, check_str(text, "text"), ext_id=ext_id)
        )

    def append_delete(self, p: str, tid: str, mid: str) -> None:
        path = self._path(p, tid, ".jsonl")
        _require_live(path, check_str(mid, "msg_id"))
        _log.append_record(path, _log.encode_delete(mid))

    def get_message_with_ext_id(
        self, p: str, tid: str, mid: str
    ) -> tuple[Message, str] | None:
        for r in self.log(p, tid).entries:
            if not r.deleted and r.message.id == mid:
                return r.message, r.ext_id
        return None

    def find_by_ext_id(self, p: str, tid: str, ext_id: str) -> Message | None:
        live = [r for r in self.log(p, tid).entries if not r.deleted]
        return found.message if (found := _match_ext(live, ext_id)) else None

    def find_by_ext_id_any(self, p: str, tid: str, ext_id: str) -> LogEntry | None:
        return _match_ext(self.log(p, tid).entries, ext_id)

    def log(self, p: str, tid: str) -> ThreadLog:
        return _log.read_log(self._path(p, tid, ".jsonl"))

    def log_signature(self, p: str, tid: str) -> tuple[int, int] | None:
        try:
            st = os.stat(self._path(p, tid, ".jsonl"))
            return st.st_size, st.st_mtime_ns
        except OSError:
            return None

    def list_messages(self, p: str, tid: str) -> list[Message]:
        return self.log(p, tid).live

    def list_message_records(self, p: str, tid: str) -> list[tuple[Message, str]]:
        return [
            (r.message, r.ext_id) for r in self.log(p, tid).entries if not r.deleted
        ]

    def list_messages_after(
        self, p: str, tid: str, after: str | None = None
    ) -> list[Message]:
        return self.log(p, tid).after(after)

    def has_user_messages(self, p: str, tid: str) -> bool:
        return any(e.message.role == "user" for e in self.log(p, tid).entries)

    def thread_mtime(self, p: str, tid: str) -> float:
        latest = 0.0
        for ext in (".json", ".jsonl"):
            with contextlib.suppress(FileNotFoundError):
                latest = max(latest, self._path(p, tid, ext).stat().st_mtime)
        return latest


def _require_live(path: Path, msg_id: str) -> LogEntry:
    for rec in _log.read_log(path).entries:
        if rec.message.id == msg_id:
            if rec.deleted:
                raise ValueError(f"Message already deleted: {msg_id!r}")
            return rec
    raise ValueError(f"Unknown message id: {msg_id!r}")


def _read_thread(path: Path) -> Thread:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (
        isinstance(raw, dict)
        and raw.keys() - _OPT == _FIELDS | {"summary"}
        and isinstance(raw["summary"], str)
    ):
        del raw["summary"]
    has_shown = isinstance(raw, dict) and "title_shown" in raw
    rs = raw.get("title_shown") if has_shown else None
    good_rs = isinstance(rs, list) and bool(rs) and all(isinstance(x, str) for x in rs)
    follow = raw.get("follow", True) if isinstance(raw, dict) else None
    ok = (
        isinstance(raw, dict)
        and raw.keys() - _OPT == _FIELDS
        and _is_uint(raw.get("title_auto"))
        and isinstance(raw.get("title_prev"), str | None)
        and (not has_shown or good_rs)
        and _is_uint(raw.get("adoption_floor"))
        and isinstance(follow, bool)
        and all(isinstance(raw[f], str) for f in _FIELDS)
        and raw["id"] == path.stem
        and bool(raw["key"])
    )
    if not ok:
        raise ValueError(f"Malformed thread file: {path}")
    if (st := raw["status"]) not in ("open", "done"):
        raise ValueError(f"Invalid thread status {st!r} in {path}")
    title, prev = raw["title"], raw.get("title_prev")
    shown = (
        tuple(dict.fromkeys(rs))
        if has_shown and isinstance(rs, list)
        else ((prev, title) if prev is not None and prev != title else (title,))
    )
    t_id, key, sid = raw["id"], raw["key"], raw["session_id"]
    auto, fl = raw.get("title_auto"), raw.get("adoption_floor")
    return Thread(
        t_id, key, title, sid, cast(ThreadStatus, st), auto, prev, shown, fl, follow
    )
