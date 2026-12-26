"""Stat-validated metadata index and bounded LRU log cache for `ThreadStore`."""

from __future__ import annotations

import bisect
import dataclasses
import errno
import os
import stat
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.chat import _log
from agentkit.chat._types import LogEntry, Message, Thread, ThreadLog

LOG_CACHE_MAX_THREADS = 128
LOG_CACHE_MAX_ENTRIES = 50_000
StatSig = tuple[int, int, int, int, int]
_SCAN_ERRS = (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError)
_MISSING_DIR_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)
_ReadThreadFn = Callable[[Path], tuple[StatSig, Thread]]


def stat_sig(st: os.stat_result) -> StatSig:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def stat_sig_or_none(path: Path) -> StatSig | None:
    try:
        return stat_sig(os.stat(path))
    except OSError:
        return None


def clone_thread(t: Thread) -> Thread:
    return Thread(
        t.id,
        t.key,
        t.title,
        t.session_id,
        t.status,
        t.title_auto,
        t.title_prev,
        t.title_shown,
        t.adoption_floor,
        t.follow,
    )


@dataclass(slots=True)
class MetaEntry:
    sig: StatSig
    thread: Thread
    path_str: str


@dataclass(slots=True)
class ProjectMetaCache:
    """Per-project stat-validated thread metadata and key/exact-name indexes."""

    dir_sig: StatSig | None = None
    tids: list[str] = field(default_factory=list)
    tid_set: set[str] = field(default_factory=set)
    entries: dict[str, MetaEntry] = field(default_factory=dict)
    corrupt: set[str] = field(default_factory=set)
    by_key: dict[str, list[str]] = field(default_factory=dict)

    def _drop_valid(self, tid: str) -> None:
        old = self.entries.pop(tid, None)
        if old is None:
            return
        bucket = self.by_key.get(old.thread.key)
        if bucket is not None:
            idx = bisect.bisect_left(bucket, tid)
            if idx < len(bucket) and bucket[idx] == tid:
                del bucket[idx]
            if not bucket:
                del self.by_key[old.thread.key]

    def put_valid(self, tid: str, entry: MetaEntry) -> None:
        old = self.entries.get(tid)
        if old is not None and old.thread.key != entry.thread.key:
            self._drop_valid(tid)
            old = None
        self.entries[tid] = entry
        if old is None:
            bucket = self.by_key.setdefault(entry.thread.key, [])
            idx = bisect.bisect_left(bucket, tid)
            if idx == len(bucket) or bucket[idx] != tid:
                bucket.insert(idx, tid)
        self.corrupt.discard(tid)
        if tid not in self.tid_set:
            self.tid_set.add(tid)
            bisect.insort(self.tids, tid)

    def mark_corrupt(self, tid: str) -> None:
        self._drop_valid(tid)
        self.corrupt.add(tid)
        if tid not in self.tid_set:
            self.tid_set.add(tid)
            bisect.insort(self.tids, tid)

    def remove(self, tid: str) -> None:
        self._drop_valid(tid)
        self.corrupt.discard(tid)
        if tid in self.tid_set:
            self.tid_set.remove(tid)
            idx = bisect.bisect_left(self.tids, tid)
            if idx < len(self.tids) and self.tids[idx] == tid:
                del self.tids[idx]


class MetaCache:
    """Stat-validated per-project directory and thread metadata cache."""

    def __init__(self, read_thread: _ReadThreadFn) -> None:
        self._read = read_thread
        self._projects: dict[str, ProjectMetaCache] = {}

    def sync_dir(
        self, p: str, d: Path
    ) -> tuple[ProjectMetaCache | None, bool, dict[str, Exception]]:
        try:
            st = os.stat(d)
        except OSError as exc:
            self._projects.pop(p, None)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return None, False, {}
            raise
        if not stat.S_ISDIR(st.st_mode):
            self._projects.pop(p, None)
            return None, False, {}
        dsig = stat_sig(st)
        old = self._projects.get(p)
        if old is not None and old.dir_sig == dsig:
            return old, False, {}
        old_entries = old.entries if old is not None else {}
        tid_set: set[str] = set()
        entries: dict[str, MetaEntry] = {}
        corrupt: set[str] = set()
        errors: dict[str, Exception] = {}
        try:
            with os.scandir(d) as it:
                for de in it:
                    name = de.name
                    if not name.endswith(".json") or name[0] == ".":
                        continue
                    tid = name[:-5]
                    try:
                        fsig = stat_sig(de.stat(follow_symlinks=True))
                    except FileNotFoundError:
                        continue
                    except _SCAN_ERRS as exc:
                        tid_set.add(tid)
                        corrupt.add(tid)
                        errors[tid] = exc
                        continue
                    prev = old_entries.get(tid)
                    if prev is not None and prev.sig == fsig:
                        tid_set.add(tid)
                        entries[tid] = prev
                        continue
                    try:
                        rsig, thread = self._read(Path(de.path))
                    except FileNotFoundError:
                        continue
                    except _SCAN_ERRS as exc:
                        tid_set.add(tid)
                        corrupt.add(tid)
                        errors[tid] = exc
                        continue
                    tid_set.add(tid)
                    entries[tid] = MetaEntry(rsig, thread, de.path)
        except OSError as exc:
            self._projects.pop(p, None)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return None, False, {}
            raise
        tids = sorted(tid_set)
        by_key: dict[str, list[str]] = {}
        for tid in tids:
            entry = entries.get(tid)
            if entry is not None:
                by_key.setdefault(entry.thread.key, []).append(tid)
        proj = ProjectMetaCache(dsig, tids, tid_set, entries, corrupt, by_key)
        self._projects[p] = proj
        return proj, True, errors

    def validate_all(self, d: Path, proj: ProjectMetaCache) -> dict[str, Exception]:
        errors: dict[str, Exception] = {}
        entries = proj.entries
        stat_fn = os.stat
        d_str = str(d)
        stale: list[str] = []
        missing: list[str] = []
        for tid in proj.tids:
            entry = entries.get(tid)
            fpath = entry.path_str if entry is not None else f"{d_str}/{tid}.json"
            try:
                st = stat_fn(fpath)
            except FileNotFoundError:
                missing.append(tid)
                continue
            except _SCAN_ERRS as exc:
                proj.mark_corrupt(tid)
                errors[tid] = exc
                continue
            if entry is not None and entry.sig == (
                st.st_dev,
                st.st_ino,
                st.st_size,
                st.st_mtime_ns,
                st.st_ctime_ns,
            ):
                continue
            stale.append(tid)
        for tid in missing:
            proj.remove(tid)
            proj.dir_sig = None
        for tid in stale:
            fpath = f"{d_str}/{tid}.json"
            try:
                rsig, thread = self._read(Path(fpath))
            except FileNotFoundError:
                proj.remove(tid)
                proj.dir_sig = None
            except _SCAN_ERRS as exc:
                proj.mark_corrupt(tid)
                errors[tid] = exc
            else:
                proj.put_valid(tid, MetaEntry(rsig, thread, fpath))
        return errors

    def load(self, p: str, tid: str, path: Path) -> Thread | None:
        proj = self._projects.get(p)
        try:
            fsig = stat_sig(os.stat(path))
        except FileNotFoundError:
            if proj is not None and tid in proj.tid_set:
                proj.remove(tid)
                proj.dir_sig = None
            return None
        if proj is not None:
            prev = proj.entries.get(tid)
            if prev is not None and prev.sig == fsig:
                return clone_thread(prev.thread)
        try:
            rsig, thread = self._read(path)
        except FileNotFoundError:
            if proj is not None and tid in proj.tid_set:
                proj.remove(tid)
                proj.dir_sig = None
            return None
        except _SCAN_ERRS:
            if proj is not None and tid in proj.tid_set:
                proj.mark_corrupt(tid)
            raise
        if tid[0] != ".":
            if proj is None:
                proj = ProjectMetaCache()
                self._projects[p] = proj
            if tid not in proj.tid_set:
                proj.dir_sig = None
            proj.put_valid(tid, MetaEntry(rsig, thread, str(path)))
        return clone_thread(thread)

    def has_exact(self, p: str, tid: str, d: Path) -> bool:
        proj, _, _ = self.sync_dir(p, d)
        return proj is not None and tid in proj.tid_set

    def is_dir_synced(self, p: str, d: Path) -> bool:
        proj = self._projects.get(p)
        return (
            proj is not None
            and proj.dir_sig is not None
            and stat_sig_or_none(d) == proj.dir_sig
        )

    def refresh_dir_sig(self, p: str, d: Path) -> None:
        proj = self._projects.get(p)
        if proj is not None:
            proj.dir_sig = stat_sig_or_none(d)

    def record_save(
        self,
        p: str,
        tid: str,
        path: Path,
        snap: Thread | None,
        *,
        pre_synced: bool,
    ) -> None:
        proj = self._projects.get(p)
        post_fsig = stat_sig_or_none(path) if snap is not None else None
        if post_fsig is not None and snap is not None:
            if proj is None:
                proj = ProjectMetaCache()
                self._projects[p] = proj
            proj.put_valid(tid, MetaEntry(post_fsig, snap, str(path)))
            proj.dir_sig = stat_sig_or_none(path.parent) if pre_synced else None
        elif proj is not None:
            proj.remove(tid)
            proj.dir_sig = None

    def _validated(self, p: str, d: Path) -> ProjectMetaCache | None:
        pr, scanned, errs = self.sync_dir(p, d)
        if pr is None:
            return None
        if errs := errs if scanned else self.validate_all(d, pr):
            raise errs[min(errs)]
        return pr

    def list_all(self, p: str, d: Path) -> list[Thread]:
        if (pr := self._validated(p, d)) is None:
            return []
        return [clone_thread(pr.entries[tid].thread) for tid in pr.tids]

    def list_all_with_mtime(
        self, p: str, d: Path, status: str | None = None
    ) -> list[tuple[Thread, float]]:
        if (pr := self._validated(p, d)) is None:
            return []
        return [
            (clone_thread(e.thread), (e.sig[3] // 10**9) + (e.sig[3] % 10**9) * 1e-9)
            for tid in pr.tids
            for e in (pr.entries[tid],)
            if status is None or e.thread.status == status
        ]

    def scan(self, p: str, d: Path) -> list[tuple[str, Thread | Exception]]:
        proj, scanned, errors = self.sync_dir(p, d)
        if proj is None:
            return []
        if not scanned:
            errors = self.validate_all(d, proj)
        rows: list[tuple[str, Thread | Exception]] = []
        for tid in proj.tids:
            if tid in errors:
                rows.append((tid, errors[tid]))
            elif (entry := proj.entries.get(tid)) is not None:
                rows.append((tid, clone_thread(entry.thread)))
        return rows

    def find_by_key(self, p: str, d: Path, key: str) -> Thread | None:
        proj, _, errors = self.sync_dir(p, d)
        if proj is None:
            return None
        if errors:
            raise errors[min(errors)]
        if proj.corrupt:
            for ctid in sorted(proj.corrupt):
                cpath = d / f"{ctid}.json"
                try:
                    rsig, thread = self._read(cpath)
                except FileNotFoundError:
                    proj.remove(ctid)
                    proj.dir_sig = None
                else:
                    proj.put_valid(ctid, MetaEntry(rsig, thread, str(cpath)))
        checked_all = False
        while True:
            bucket = proj.by_key.get(key)
            if not bucket:
                return None
            tid = bucket[0]
            entry = proj.entries[tid]
            try:
                fsig = stat_sig(os.stat(entry.path_str))
            except FileNotFoundError:
                proj.remove(tid)
                proj.dir_sig = None
                continue
            if entry.sig == fsig:
                return clone_thread(entry.thread)
            try:
                rsig, thread = self._read(Path(entry.path_str))
            except FileNotFoundError:
                proj.remove(tid)
                proj.dir_sig = None
                continue
            except _SCAN_ERRS:
                proj.mark_corrupt(tid)
                raise
            proj.put_valid(tid, MetaEntry(rsig, thread, entry.path_str))
            if thread.key == key:
                return clone_thread(thread)
            if not checked_all:
                checked_all = True
                errs = self.validate_all(d, proj)
                if errs:
                    raise errs[min(errs)]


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
        self.ext_exact_any = None
        self.ext_chunk_any = None
        self.ext_exact_live = None
        self.ext_chunk_live = None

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
        self.ext_exact_any = ex_any
        self.ext_chunk_any = ch_any
        self.ext_exact_live = ex_live
        self.ext_chunk_live = ch_live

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
        sig = stat_sig_or_none(path)
        if sig is None:
            self.evict(key)
            return
        new_ext = prev.ext_id if ext_id is None else ext_id
        cached.entries[idx] = LogEntry(
            message=dataclasses.replace(prev.message, text=text),
            deleted=False,
            ext_id=new_ext,
        )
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
        sig = stat_sig_or_none(path)
        if sig is None:
            self.evict(key)
            return
        cached.entries[idx] = dataclasses.replace(prev, deleted=True)
        cached.snapshot = None
        if prev.ext_id:
            cached.clear_ext_index()
        cached.sig = sig
