"""Stat-validated bounded LRU log cache and stat helpers for `ThreadStore`."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from agentkit.chat import _log
from agentkit.chat._types import LogEntry, Message, ThreadLog
from agentkit.chat._validate import is_valid_segment, segment

LOG_CACHE_MAX_THREADS = 128
LOG_CACHE_MAX_ENTRIES = 50_000
StatSig = tuple[int, int, int, int, int]


def stat_sig(st: os.stat_result) -> StatSig:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def stat_sig_or_none(path: Path) -> StatSig | None:
    try:
        return stat_sig(os.stat(path))
    except OSError:
        return None


def file_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except FileNotFoundError:
        return 0.0


def log_signatures(
    root_str: str, keys: Sequence[tuple[str, str]]
) -> list[tuple[int, int] | None]:
    dirs: dict[str, str] = {}
    stat_fn = os.stat
    valid_seg = is_valid_segment
    out: list[tuple[int, int] | None] = []
    append = out.append
    for p, tid in keys:
        pdir = dirs.get(p) if type(p) is str else None
        if pdir is None:
            pdir = dirs[p] = f"{root_str}/{segment(p, 'project')}/threads/"
        if not valid_seg(tid):
            segment(tid, "thread_id")
        try:
            st = stat_fn(f"{pdir}{tid}.jsonl")
            append((st.st_size, st.st_mtime_ns))
        except OSError:
            append(None)
    return out


@dataclass(slots=True)
class CachedLog:
    """Stat-validated parsed log with O(1) id, ext_id, and user-role indexes."""

    sig: StatSig
    entries: list[LogEntry]
    by_id: dict[str, int]
    user_count: int
    snapshot: ThreadLog | None = None
    ext_exact_any: dict[str, int] | None = None
    ext_chunk_any: dict[str, int] | None = None
    ext_exact_live: dict[str, int] | None = None
    ext_chunk_live: dict[str, int] | None = None

    def clear_ext_index(self) -> None:
        self.ext_exact_any = self.ext_chunk_any = None
        self.ext_exact_live = self.ext_chunk_live = None

    def ensure_ext_index(self) -> None:
        if self.ext_exact_any is not None:
            return
        ex_any: dict[str, int] = {}
        ch_any: dict[str, int] = {}
        ex_live: dict[str, int] = {}
        ch_live: dict[str, int] = {}
        for idx, entry in enumerate(self.entries):
            ext = entry.ext_id
            if not ext:
                continue
            ex_any.setdefault(ext, idx)
            if not entry.deleted:
                ex_live.setdefault(ext, idx)
            if "," in ext:
                for chunk in ext.split(","):
                    if chunk:
                        ch_any.setdefault(chunk, idx)
                        if not entry.deleted:
                            ch_live.setdefault(chunk, idx)
        self.ext_exact_any, self.ext_chunk_any = ex_any, ch_any
        self.ext_exact_live, self.ext_chunk_live = ex_live, ch_live

    def index_appended_ext(self, idx: int, ext: str) -> None:
        if not ext or self.ext_exact_any is None:
            return
        self.ext_exact_any.setdefault(ext, idx)
        assert self.ext_exact_live is not None
        self.ext_exact_live.setdefault(ext, idx)
        if "," in ext:
            assert self.ext_chunk_any is not None and self.ext_chunk_live is not None
            for chunk in ext.split(","):
                if chunk:
                    self.ext_chunk_any.setdefault(chunk, idx)
                    self.ext_chunk_live.setdefault(chunk, idx)

    def find_ext(
        self, ext_id: str, *, live_only: bool, exact_only: bool = False
    ) -> LogEntry | None:
        if not ext_id:
            return None
        self.ensure_ext_index()
        exact = self.ext_exact_live if live_only else self.ext_exact_any
        assert exact is not None
        idx = exact.get(ext_id)
        if idx is None and not exact_only:
            chunk = self.ext_chunk_live if live_only else self.ext_chunk_any
            assert chunk is not None
            idx = chunk.get(ext_id)
        return None if idx is None else self.entries[idx]

    def to_thread_log(self) -> ThreadLog:
        if self.snapshot is None:
            self.snapshot = ThreadLog(tuple(self.entries))
        return self.snapshot

    def live_messages(self) -> list[Message]:
        return [e.message for e in self.entries if not e.deleted]

    def live_records(self) -> list[tuple[Message, str]]:
        return [(e.message, e.ext_id) for e in self.entries if not e.deleted]

    def messages_after(
        self,
        after: str | None = None,
        *,
        skip_author: str | None = None,
        skip_from: int = 0,
    ) -> list[Message]:
        if not after:
            start = 0
        elif (idx := self.by_id.get(after)) is None:
            raise ValueError(f"Unknown message id: {after!r}")
        else:
            start = idx + 1
        return [
            e.message
            for pos, e in enumerate(self.entries[start:], start)
            if not e.deleted
            and (
                skip_author is None
                or pos < skip_from
                or e.message.author_id != skip_author
            )
        ]


class LogCache:
    """Bounded LRU cache of stat-validated `CachedLog` instances."""

    def __init__(self) -> None:
        self._items: OrderedDict[tuple[str, str], CachedLog] = OrderedDict()
        self._total_entries = 0

    def evict(self, key: tuple[str, str]) -> None:
        old = self._items.pop(key, None)
        if old is not None:
            self._total_entries -= len(old.entries)

    def _trim(self) -> None:
        while len(self._items) > LOG_CACHE_MAX_THREADS or (
            len(self._items) > 1 and self._total_entries > LOG_CACHE_MAX_ENTRIES
        ):
            _, old = self._items.popitem(last=False)
            self._total_entries -= len(old.entries)

    def _put(self, key: tuple[str, str], cached: CachedLog) -> None:
        self.evict(key)
        self._items[key] = cached
        self._total_entries += len(cached.entries)
        self._trim()

    def get(self, key: tuple[str, str], path: Path) -> CachedLog | None:
        try:
            sig = stat_sig(os.stat(path))
        except FileNotFoundError:
            self.evict(key)
            return None
        cached = self._items.get(key)
        if cached is not None and cached.sig == sig:
            self._items.move_to_end(key)
            return cached
        try:
            tlog = _log.read_log(path)
        except Exception:
            self.evict(key)
            raise
        entries = list(tlog.entries)
        by_id = {e.message.id: i for i, e in enumerate(entries)}
        user_count = sum(1 for e in entries if e.message.role == "user")
        cached = CachedLog(sig, entries, by_id, user_count, snapshot=tlog)
        self._put(key, cached)
        return cached

    def record_empty(self, key: tuple[str, str], path: Path) -> None:
        sig = stat_sig_or_none(path)
        if sig is not None:
            self._put(key, CachedLog(sig, [], {}, 0, snapshot=ThreadLog()))
        else:
            self.evict(key)

    def record_append(
        self,
        key: tuple[str, str],
        path: Path,
        cached: CachedLog | None,
        msg: Message,
        ext_id: str,
    ) -> None:
        sig = stat_sig_or_none(path)
        if sig is None or msg.role not in ("user", "agent"):
            self.evict(key)
            return
        entry = LogEntry(message=msg, deleted=False, ext_id=ext_id)
        if cached is None:
            self._put(
                key,
                CachedLog(sig, [entry], {msg.id: 0}, 1 if msg.role == "user" else 0),
            )
            return
        idx = len(cached.entries)
        cached.entries.append(entry)
        cached.by_id[msg.id] = idx
        if msg.role == "user":
            cached.user_count += 1
        cached.index_appended_ext(idx, ext_id)
        cached.snapshot = None
        cached.sig = sig
        self._total_entries += 1
        self._items.move_to_end(key)
        self._trim()

    def record_edit(
        self,
        key: tuple[str, str],
        path: Path,
        cached: CachedLog,
        idx: int,
        prev: LogEntry,
        text: str,
        ext_id: str | None,
    ) -> None:
        if (sig := stat_sig_or_none(path)) is None:
            self.evict(key)
            return
        new_ext = prev.ext_id if ext_id is None else ext_id
        msg = replace(prev.message, text=text)
        cached.entries[idx] = LogEntry(message=msg, deleted=False, ext_id=new_ext)
        cached.snapshot = None
        if new_ext != prev.ext_id:
            cached.clear_ext_index()
        cached.sig = sig

    def record_delete(
        self,
        key: tuple[str, str],
        path: Path,
        cached: CachedLog,
        idx: int,
        prev: LogEntry,
    ) -> None:
        if (sig := stat_sig_or_none(path)) is None:
            self.evict(key)
            return
        cached.entries[idx] = replace(prev, deleted=True)
        cached.snapshot = None
        if prev.ext_id:
            cached.clear_ext_index()
        cached.sig = sig
