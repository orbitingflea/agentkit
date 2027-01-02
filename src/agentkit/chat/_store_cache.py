"""Stat-validated metadata index cache for `ThreadStore`."""

from __future__ import annotations

import bisect
import errno
import os
import stat
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.chat._store_dir_watch import (
    DIR_MONITOR,
    StatSig,
    WatchToken,
    settled_dir_sig,
    sig_settled,
    stat_sig,
    stat_sig_or_none,
)
from agentkit.chat._types import Thread

_SCAN_ERRS = (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError)
_MISSING_DIR_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)
_ReadThreadFn = Callable[[Path], tuple[StatSig, Thread]]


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
    dir_watch: WatchToken | None = None
    dir_gen: int = 0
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

    def _add_tid(self, tid: str) -> None:
        if tid not in self.tid_set:
            self.tid_set.add(tid)
            bisect.insort(self.tids, tid)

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
        self._add_tid(tid)

    def mark_corrupt(self, tid: str) -> None:
        self._drop_valid(tid)
        self.corrupt.add(tid)
        self._add_tid(tid)

    def remove(self, tid: str) -> None:
        self._drop_valid(tid)
        self.corrupt.discard(tid)
        if tid in self.tid_set:
            self.tid_set.remove(tid)
            idx = bisect.bisect_left(self.tids, tid)
            if idx < len(self.tids) and self.tids[idx] == tid:
                del self.tids[idx]

    def prune_missing(self, names: set[str]) -> None:
        kept: list[str] = []
        for tid in self.tids:
            if f"{tid}.json" in names:
                kept.append(tid)
            else:
                self._drop_valid(tid)
                self.corrupt.discard(tid)
                self.tid_set.remove(tid)
        self.tids = kept


class MetaCache:
    """Stat-validated per-project directory and thread metadata cache."""

    def __init__(self, read_thread: _ReadThreadFn) -> None:
        self._read = read_thread
        self._projects: dict[str, ProjectMetaCache] = {}
        self._watches: dict[str, WatchToken] = {}
        weakref.finalize(self, DIR_MONITOR.release_all, self._watches)

    def _drop_project(self, p: str) -> None:
        self._projects.pop(p, None)
        if (token := self._watches.pop(p, None)) is not None:
            DIR_MONITOR.release(token)

    def _dir_fresh(self, proj: ProjectMetaCache, dsig: StatSig) -> bool:
        if proj.dir_sig != dsig:
            return False
        if proj.dir_watch is None:
            return True
        return DIR_MONITOR.gen(proj.dir_watch) == proj.dir_gen

    def sync_dir(
        self, p: str, d: Path
    ) -> tuple[ProjectMetaCache | None, bool, dict[str, Exception]]:
        scan_start_ns = time.time_ns()
        try:
            st = os.stat(d)
        except OSError as exc:
            self._drop_project(p)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return None, False, {}
            raise
        if not stat.S_ISDIR(st.st_mode):
            self._drop_project(p)
            return None, False, {}
        dsig = stat_sig(st)
        old = self._projects.get(p)
        if old is not None and self._dir_fresh(old, dsig):
            return old, False, {}
        watched = DIR_MONITOR.watch(d, (dsig[0], dsig[1]), self._watches.get(p))
        if watched is not None:
            watch_tok, watch_gen = watched
            self._watches[p] = watch_tok
        else:
            self._watches.pop(p, None)
            watch_tok, watch_gen = None, 0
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
                        fsig = stat_sig(de.stat())
                        prev = old_entries.get(tid)
                        if prev is not None and prev.sig == fsig:
                            entries[tid] = prev
                        else:
                            rsig, thread = self._read(Path(de.path))
                            entries[tid] = MetaEntry(rsig, thread, de.path)
                    except FileNotFoundError:
                        continue
                    except _SCAN_ERRS as exc:
                        corrupt.add(tid)
                        errors[tid] = exc
                    tid_set.add(tid)
        except OSError as exc:
            self._drop_project(p)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return None, False, {}
            raise
        tids = sorted(tid_set)
        by_key: dict[str, list[str]] = {}
        for tid in tids:
            entry = entries.get(tid)
            if entry is not None:
                by_key.setdefault(entry.thread.key, []).append(tid)
        cached_dsig = (
            dsig if watch_tok is not None or sig_settled(dsig, scan_start_ns) else None
        )
        proj = ProjectMetaCache(
            cached_dsig, watch_tok, watch_gen, tids, tid_set, entries, corrupt, by_key
        )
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
            if entry is not None and entry.sig == stat_sig(st):
                continue
            stale.append(tid)
        for tid in missing:
            proj.remove(tid)
        if missing:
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
            if proj is not None:
                prev = proj.entries.get(tid)
                if prev is not None and prev.sig == fsig:
                    return clone_thread(prev.thread)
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

    def has_exact(self, p: str, tid: str, d: str) -> bool:
        try:
            sig = stat_sig(os.stat(d))
            proj = self._projects.get(p)
            if proj is not None and self._dir_fresh(proj, sig):
                return tid in proj.tid_set
            names = set(os.listdir(d))
            if proj is not None:
                proj.dir_sig = None
                proj.prune_missing(names)
                if not proj.tids:
                    self._drop_project(p)
            return f"{tid}.json" in names
        except OSError as exc:
            self._drop_project(p)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return False
            raise

    def is_dir_synced(self, p: str, d: Path) -> bool:
        pr = self._projects.get(p)
        if pr is None or (dsig := stat_sig_or_none(d)) is None:
            return False
        return self._dir_fresh(pr, dsig)

    def _sync_own_write(self, pr: ProjectMetaCache, d: Path) -> None:
        if pr.dir_watch is not None:
            gen = DIR_MONITOR.gen(pr.dir_watch)
            dsig = stat_sig_or_none(d)
            if (
                dsig is not None
                and gen is not None
                and (dsig[0], dsig[1]) == pr.dir_watch[2]
            ):
                pr.dir_sig = dsig
                pr.dir_gen = gen
                return
            pr.dir_sig = None
            return
        pr.dir_sig = settled_dir_sig(d)

    def refresh_dir_sig(self, p: str, d: Path) -> None:
        if (pr := self._projects.get(p)) is not None:
            self._sync_own_write(pr, d)

    def record_save(
        self, p: str, tid: str, path: Path, snap: Thread | None, *, pre_synced: bool
    ) -> None:
        pr = self._projects.get(p)
        sig = stat_sig_or_none(path) if snap is not None else None
        if sig is not None and snap is not None:
            if pr is None:
                pr = self._projects[p] = ProjectMetaCache()
            pr.put_valid(tid, MetaEntry(sig, snap, str(path)))
            if pre_synced:
                self._sync_own_write(pr, path.parent)
            else:
                pr.dir_sig = None
        elif pr is not None:
            pr.remove(tid)
            pr.dir_sig = None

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
