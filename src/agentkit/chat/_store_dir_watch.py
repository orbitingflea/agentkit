"""Linux inotify directory monitor and racy-stat fallback for `MetaCache`."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

StatSig = tuple[int, int, int, int, int]
WatchToken = tuple[int, int, tuple[int, int]]

_NS_PER_SECOND = 1_000_000_000
_RACY_SUBSEC_WINDOW_NS = 100_000_000
_RACY_COARSE_WINDOW_NS = 2_000_000_000
_IN_MOVED_FROM = 0x00000040
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_DELETE = 0x00000200
_IN_DELETE_SELF = 0x00000400
_IN_MOVE_SELF = 0x00000800
_IN_UNMOUNT = 0x00002000
_IN_Q_OVERFLOW = 0x00004000
_IN_IGNORED = 0x00008000
_IN_ONLYDIR = 0x01000000
_IN_DIR_MASK = (
    _IN_MOVED_FROM
    | _IN_MOVED_TO
    | _IN_CREATE
    | _IN_DELETE
    | _IN_DELETE_SELF
    | _IN_MOVE_SELF
    | _IN_ONLYDIR
)
_IN_EVENT_HDR = struct.Struct("=iIII")


def stat_sig(st: os.stat_result) -> StatSig:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def stat_sig_or_none(path: Path) -> StatSig | None:
    try:
        return stat_sig(os.stat(path))
    except OSError:
        return None


def sig_settled(sig: StatSig, scan_start_ns: int) -> bool:
    latest_ns = max(sig[3], sig[4])
    window_ns = (
        _RACY_COARSE_WINDOW_NS
        if sig[3] % _NS_PER_SECOND == 0 or sig[4] % _NS_PER_SECOND == 0
        else _RACY_SUBSEC_WINDOW_NS
    )
    return scan_start_ns - latest_ns > window_ns


def settled_dir_sig(d: Path) -> StatSig | None:
    now_ns = time.time_ns()
    sig = stat_sig_or_none(d)
    return sig if sig is not None and sig_settled(sig, now_ns) else None


@dataclass(slots=True)
class _WatchEntry:
    epoch: int
    dev_ino: tuple[int, int]
    refs: int = 0
    gen: int = 0


class DirMonitor:
    """Process-wide Linux inotify tracker for directory entry mutations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._libc: ctypes.CDLL | None = None
        self._init_done = False
        self._fd = -1
        self._pid = -1
        self._next_epoch = 0
        self._entries: dict[int, _WatchEntry] = {}

    def _ensure_fd_locked(self) -> int:
        pid = os.getpid()
        if self._fd >= 0 and self._pid == pid:
            return self._fd
        if self._fd >= 0 and self._pid != pid:
            self._fd = -1
            self._entries.clear()
        if not self._init_done:
            self._init_done = True
            if sys.platform == "linux":
                try:
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.inotify_init1.argtypes = [ctypes.c_int]
                    libc.inotify_init1.restype = ctypes.c_int
                    libc.inotify_add_watch.argtypes = [
                        ctypes.c_int,
                        ctypes.c_char_p,
                        ctypes.c_uint32,
                    ]
                    libc.inotify_add_watch.restype = ctypes.c_int
                    libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
                    libc.inotify_rm_watch.restype = ctypes.c_int
                    self._libc = libc
                except (AttributeError, OSError):
                    self._libc = None
        if self._libc is None:
            return -1
        flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        fd = int(self._libc.inotify_init1(flags))
        if fd < 0:
            return -1
        self._fd = fd
        self._pid = pid
        return fd

    def _drain_locked(self) -> None:
        if self._fd < 0:
            return
        while True:
            try:
                buf = os.read(self._fd, 8192)
            except BlockingIOError:
                return
            except OSError:
                self._entries.clear()
                return
            if not buf:
                return
            pos = 0
            limit = len(buf)
            while pos + _IN_EVENT_HDR.size <= limit:
                wd, mask, _cookie, name_len = _IN_EVENT_HDR.unpack_from(buf, pos)
                pos += _IN_EVENT_HDR.size + name_len
                if mask & _IN_Q_OVERFLOW:
                    for entry in self._entries.values():
                        entry.gen += 1
                elif mask & (_IN_IGNORED | _IN_UNMOUNT):
                    self._entries.pop(wd, None)
                elif (entry := self._entries.get(wd)) is not None:
                    entry.gen += 1

    def _release_locked(self, token: WatchToken) -> None:
        wd, epoch, _ = token
        entry = self._entries.get(wd)
        if entry is None or entry.epoch != epoch:
            return
        entry.refs -= 1
        if entry.refs <= 0:
            del self._entries[wd]
            if self._fd >= 0 and self._libc is not None and self._pid == os.getpid():
                self._libc.inotify_rm_watch(self._fd, wd)

    def watch(
        self, d: Path, dev_ino: tuple[int, int], existing: WatchToken | None
    ) -> tuple[WatchToken, int] | None:
        with self._lock:
            fd = self._ensure_fd_locked()
            if fd < 0 or self._libc is None:
                if existing is not None:
                    self._release_locked(existing)
                return None
            self._drain_locked()
            if existing is not None:
                ewd, eepoch, edev_ino = existing
                entry = self._entries.get(ewd)
                if entry is not None and entry.epoch == eepoch and edev_ino == dev_ino:
                    return existing, entry.gen
                self._release_locked(existing)
            wd = int(self._libc.inotify_add_watch(fd, os.fsencode(d), _IN_DIR_MASK))
            if wd < 0:
                return None
            self._drain_locked()
            entry = self._entries.get(wd)
            if entry is None or entry.dev_ino != dev_ino:
                self._next_epoch += 1
                entry = _WatchEntry(self._next_epoch, dev_ino, refs=1, gen=0)
                self._entries[wd] = entry
            else:
                entry.refs += 1
            return (wd, entry.epoch, dev_ino), entry.gen

    def gen(self, token: WatchToken) -> int | None:
        with self._lock:
            if self._fd < 0 or self._pid != os.getpid():
                return None
            self._drain_locked()
            entry = self._entries.get(token[0])
            if entry is None or entry.epoch != token[1]:
                return None
            return entry.gen

    def release(self, token: WatchToken) -> None:
        with self._lock:
            self._release_locked(token)

    def release_all(self, watches: dict[str, WatchToken]) -> None:
        with self._lock:
            for token in watches.values():
                self._release_locked(token)
            watches.clear()


DIR_MONITOR = DirMonitor()
