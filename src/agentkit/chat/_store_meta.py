"""Stat-validated metadata and exact-name directory index for `ThreadStore`."""

from __future__ import annotations

import bisect
import errno
import os
import stat
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from agentkit.chat._store_cache import StatSig, file_mtime, stat_sig, stat_sig_or_none
from agentkit.chat._types import ListedThread, Thread
from agentkit.chat._validate import ThreadStatus, is_valid_segment, segment

_SCAN_ERRS = (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError)
_MISSING_DIR_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)
_ReadThreadFn = Callable[[Path], tuple[StatSig, Thread]]
TitleState = tuple[ThreadStatus, int | None, str]
_CLOCK_REALTIME_COARSE = 5
_DIR_SETTLE_NS = 20_000_000


def _dir_clock_ns() -> int:
    if sys.platform == "linux":
        try:
            return time.clock_gettime_ns(_CLOCK_REALTIME_COARSE)
        except OSError:
            pass
    return time.time_ns() - _DIR_SETTLE_NS


def _settled_dir_sig(st: os.stat_result, clock_ns: int) -> StatSig | None:
    return stat_sig(st) if max(st.st_mtime_ns, st.st_ctime_ns) < clock_ns else None


@dataclass(slots=True)
class MetaEntry:
    sig: StatSig
    thread: Thread
    path_str: str
    jsonl_path: str | None
    mtime: float


def _meta_entry(sig: StatSig, thread: Thread, path_str: str) -> MetaEntry:
    ns = sig[3]
    jp = f"{path_str}l" if is_valid_segment(thread.id) else None
    return MetaEntry(sig, thread, path_str, jp, (ns // 10**9) + (ns % 10**9) * 1e-9)


def _entry_mtime(entry: MetaEntry) -> float:
    jp = entry.jsonl_path
    if jp is None:
        segment(entry.thread.id, "thread_id")
        raise AssertionError("unreachable")
    return max(0.0, entry.mtime, file_mtime(jp))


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
        self.dir_sig = None
        if tid in self.tid_set:
            self.tid_set.remove(tid)
            idx = bisect.bisect_left(self.tids, tid)
            if idx < len(self.tids) and self.tids[idx] == tid:
                del self.tids[idx]

    def prune_missing(self, tids: set[str]) -> None:
        kept: list[str] = []
        for tid in self.tids:
            if tid in tids:
                kept.append(tid)
            else:
                self._drop_valid(tid)
                self.corrupt.discard(tid)
                self.tid_set.remove(tid)
        self.tids = kept


class MetaCache:
    """Stat-validated per-project directory and thread metadata cache."""

    def __init__(self, read_thread: _ReadThreadFn, root: Path) -> None:
        self._read = read_thread
        self._root_str = str(root)
        self._projects: dict[str, ProjectMetaCache] = {}
        self._exact: dict[str, tuple[StatSig | None, set[str]]] = {}
        self._root_sig: StatSig | None = None
        self._root_dirs: tuple[tuple[str, str], ...] = ()

    def _drop_project(self, p: str) -> None:
        self._projects.pop(p, None)
        self._exact.pop(p, None)

    def _clear_root(self) -> None:
        self._root_sig = None
        self._root_dirs = ()
        self._projects.clear()
        self._exact.clear()

    def _project_dirs(self) -> tuple[tuple[str, str], ...]:
        root_str = self._root_str
        try:
            st = os.stat(root_str)
            if not stat.S_ISDIR(st.st_mode):
                self._clear_root()
                return ()
            sig = stat_sig(st)
            if self._root_sig == sig:
                return self._root_dirs
            clock_ns = _dir_clock_ns()
            names = sorted(filter(is_valid_segment, os.listdir(root_str)))
        except OSError as exc:
            self._clear_root()
            if exc.errno in _MISSING_DIR_ERRNOS:
                return ()
            raise
        dirs = tuple((p, f"{root_str}/{p}/threads") for p in names)
        live = {p for p, _ in dirs}
        for p in [p for p in self._projects if p not in live]:
            self._projects.pop(p, None)
        for p in [p for p in self._exact if p not in live]:
            self._exact.pop(p, None)
        self._root_dirs = dirs
        self._root_sig = _settled_dir_sig(st, clock_ns)
        return dirs

    def _scan_exact(
        self, p: str, d: str, st: os.stat_result, proj: ProjectMetaCache | None
    ) -> set[str] | None:
        clock_ns = _dir_clock_ns()
        try:
            tids = {
                n[:-5] for n in os.listdir(d) if n.endswith(".json") and n[0] != "."
            }
        except OSError as exc:
            self._drop_project(p)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return None
            raise
        if proj is not None:
            proj.dir_sig = None
            proj.prune_missing(tids)
            if not proj.tids:
                self._projects.pop(p, None)
        self._exact[p] = (_settled_dir_sig(st, clock_ns), tids)
        return tids

    def sync_dir(
        self, p: str, d: Path
    ) -> tuple[ProjectMetaCache | None, bool, dict[str, Exception]]:
        try:
            st = os.stat(d)
            if not stat.S_ISDIR(st.st_mode):
                self._drop_project(p)
                return None, False, {}
            dsig = stat_sig(st)
            old = self._projects.get(p)
            if old is not None and old.dir_sig == dsig:
                return old, False, {}
            clock_ns = _dir_clock_ns()
            old_entries = old.entries if old is not None else {}
            tid_set: set[str] = set()
            entries: dict[str, MetaEntry] = {}
            corrupt: set[str] = set()
            errors: dict[str, Exception] = {}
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
                            entries[tid] = _meta_entry(rsig, thread, de.path)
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
        proj = ProjectMetaCache(
            _settled_dir_sig(st, clock_ns), tids, tid_set, entries, corrupt, by_key
        )
        self._projects[p] = proj
        self._exact.pop(p, None)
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
            if entry is not None:
                s = entry.sig
                if (
                    st.st_mtime_ns == s[3]
                    and st.st_ctime_ns == s[4]
                    and st.st_size == s[2]
                    and st.st_ino == s[1]
                    and st.st_dev == s[0]
                ):
                    continue
            stale.append(tid)
        for tid in missing:
            proj.remove(tid)
        for tid in stale:
            fpath = f"{d_str}/{tid}.json"
            try:
                rsig, thread = self._read(Path(fpath))
            except FileNotFoundError:
                proj.remove(tid)
            except _SCAN_ERRS as exc:
                proj.mark_corrupt(tid)
                errors[tid] = exc
            else:
                proj.put_valid(tid, _meta_entry(rsig, thread, fpath))
        return errors

    def load(self, p: str, tid: str, path: Path | str) -> Thread | None:
        proj = self._projects.get(p)
        path_str = path if isinstance(path, str) else str(path)
        try:
            fsig = stat_sig(os.stat(path_str))
            if proj is not None:
                prev = proj.entries.get(tid)
                if prev is not None and prev.sig == fsig:
                    return replace(prev.thread)
            rsig, thread = self._read(Path(path_str) if isinstance(path, str) else path)
        except FileNotFoundError:
            if proj is not None and tid in proj.tid_set:
                proj.remove(tid)
            self._exact.pop(p, None)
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
            proj.put_valid(tid, _meta_entry(rsig, thread, path_str))
            if (ex := self._exact.get(p)) is not None and tid not in ex[1]:
                self._exact.pop(p, None)
        return replace(thread)

    def has_exact(self, p: str, tid: str, d: str) -> bool:
        try:
            st = os.stat(d)
            if not stat.S_ISDIR(st.st_mode):
                self._drop_project(p)
                return False
            sig = stat_sig(st)
            if (proj := self._projects.get(p)) is not None and proj.dir_sig == sig:
                return tid in proj.tid_set
            if (ex := self._exact.get(p)) is not None and ex[0] == sig:
                return tid in ex[1]
            tids = self._scan_exact(p, d, st, proj)
            return tids is not None and tid in tids
        except OSError as exc:
            self._drop_project(p)
            if exc.errno in _MISSING_DIR_ERRNOS:
                return False
            raise

    def find_by_id(self, tid: str) -> list[tuple[str, Thread]]:
        dirs = self._project_dirs()
        if not dirs:
            return []
        out: list[tuple[str, Thread]] = []
        for p, d in dirs:
            if self.has_exact(p, tid, d):
                t = self.load(p, tid, f"{d}/{tid}.json")
                if t is not None:
                    out.append((p, t))
        return out

    def is_dir_synced(self, p: str, d: Path) -> bool:
        pr = self._projects.get(p)
        return (
            pr is not None
            and pr.dir_sig is not None
            and stat_sig_or_none(d) == pr.dir_sig
        )

    def refresh_dir_sig(self, p: str, d: Path) -> None:
        self._exact.pop(p, None)
        if (pr := self._projects.get(p)) is not None:
            pr.dir_sig = stat_sig_or_none(d)

    def record_save(
        self, p: str, tid: str, path: Path, snap: Thread | None, *, pre_synced: bool
    ) -> None:
        self._exact.pop(p, None)
        if self._root_sig is not None and not any(rp == p for rp, _ in self._root_dirs):
            self._root_sig = None
        pr = self._projects.get(p)
        sig = stat_sig_or_none(path) if snap is not None else None
        if sig is not None and snap is not None:
            if pr is None:
                pr = self._projects[p] = ProjectMetaCache()
            pr.put_valid(tid, _meta_entry(sig, snap, str(path)))
            pr.dir_sig = stat_sig_or_none(path.parent) if pre_synced else None
        elif pr is not None:
            pr.remove(tid)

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
        return [replace(pr.entries[tid].thread) for tid in pr.tids]

    def list_all_with_mtime(
        self, p: str, d: Path, status: str | None = None
    ) -> list[tuple[Thread, float]]:
        if (pr := self._validated(p, d)) is None:
            return []
        entries = pr.entries
        return [
            (replace(e.thread), _entry_mtime(e))
            for tid in pr.tids
            for e in (entries[tid],)
            if status is None or e.thread.status == status
        ]

    def list_listed_rows(
        self,
        projs: Sequence[str],
        labels: Mapping[str, str],
        status: str | None = None,
    ) -> list[ListedThread]:
        out: list[ListedThread] = []
        append = out.append
        stat_fn = os.stat
        lt = ListedThread
        root = self._root_str
        for p in projs:
            d = Path(f"{root}/{segment(p, 'project')}/threads")
            if (pr := self._validated(p, d)) is None:
                continue
            label = labels.get(p, "")
            entries = pr.entries
            for tid in pr.tids:
                e = entries[tid]
                t = e.thread
                if status is not None and t.status != status:
                    continue
                jp = e.jsonl_path
                if jp is None:
                    segment(t.id, "thread_id")
                    raise AssertionError("unreachable")
                try:
                    lm = stat_fn(jp).st_mtime
                except FileNotFoundError:
                    lm = 0.0
                append(
                    lt(p, label, t.id, t.key, t.status, t.title, max(0.0, e.mtime, lm))
                )
        return out

    def _scan_proj(
        self, p: str, d: Path
    ) -> tuple[ProjectMetaCache | None, dict[str, Exception]]:
        proj, scanned, errors = self.sync_dir(p, d)
        if proj is None:
            return None, {}
        if not scanned:
            errors = self.validate_all(d, proj)
        return proj, errors

    def scan(self, p: str, d: Path) -> list[tuple[str, Thread | Exception]]:
        proj, errors = self._scan_proj(p, d)
        if proj is None:
            return []
        entries = proj.entries
        return [
            (tid, errors[tid]) if tid in errors else (tid, replace(entries[tid].thread))
            for tid in proj.tids
            if tid in errors or tid in entries
        ]

    def scan_rows(self, p: str, d: Path) -> list[tuple[str, str, Thread | Exception]]:
        return [(p, tid, item) for tid, item in self.scan(p, d)]

    def scan_title_states(
        self, p: str, d: Path
    ) -> list[tuple[str, str, TitleState | Exception]]:
        proj, errors = self._scan_proj(p, d)
        if proj is None:
            return []
        entries = proj.entries
        if not errors:
            return [
                (p, tid, (t.status, t.title_auto, t.title))
                for tid in proj.tids
                if (e := entries.get(tid)) is not None
                for t in (e.thread,)
            ]
        rows: list[tuple[str, str, TitleState | Exception]] = []
        for tid in proj.tids:
            if tid in errors:
                rows.append((p, tid, errors[tid]))
            elif (e := entries.get(tid)) is not None:
                t = e.thread
                rows.append((p, tid, (t.status, t.title_auto, t.title)))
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
                else:
                    proj.put_valid(ctid, _meta_entry(rsig, thread, str(cpath)))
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
                continue
            if entry.sig == fsig:
                return replace(entry.thread)
            try:
                rsig, thread = self._read(Path(entry.path_str))
            except FileNotFoundError:
                proj.remove(tid)
                continue
            except _SCAN_ERRS:
                proj.mark_corrupt(tid)
                raise
            proj.put_valid(tid, _meta_entry(rsig, thread, entry.path_str))
            if thread.key == key:
                return replace(thread)
            if not checked_all:
                checked_all = True
                errs = self.validate_all(d, proj)
                if errs:
                    raise errs[min(errs)]
