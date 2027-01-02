"""Process-wide Linux inotify directory monitor for `MetaCache`."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

StatSig = tuple[int, int, int, int, int]
WatchToken = tuple[int, int, tuple[int, int]]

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


@dataclass(slots=True)
class _WatchEntry:
    epoch: int
    dev_ino: tuple[int, int]
    refs: int = 0
    gen: int = 0


class DirMonitor:
    """Process-wide Linux inotify tracker for directory entry mutations."""

    def __init__(self, *, register_fork: bool = False) -> None:
        self._lock = threading.Lock()
        self._libc: ctypes.CDLL | None = None
        self._init_done = False
        self._fd = -1
        self._pid = -1
        self._next_epoch = 0
        self._entries: dict[int, _WatchEntry] = {}
        self._dead: list[WatchToken] = []
        if register_fork and hasattr(os, "register_at_fork"):
            os.register_at_fork(
                before=self._before_fork,
                after_in_parent=self._after_fork_parent,
                after_in_child=self._after_fork_child,
            )

    def _before_fork(self) -> None:
        self._lock.acquire()

    def _after_fork_parent(self) -> None:
        self._lock.release()

    def _after_fork_child(self) -> None:
        fd = self._fd
        self._lock = threading.Lock()
        self._fd = -1
        self._pid = -1
        self._entries.clear()
        self._dead.clear()
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def _ensure_fd_locked(self) -> int:
        pid = os.getpid()
        if self._fd >= 0 and self._pid == pid:
            return self._fd
        if self._fd >= 0 and self._pid != pid:
            old_fd = self._fd
            self._fd = -1
            self._entries.clear()
            self._dead.clear()
            try:
                os.close(old_fd)
            except OSError:
                pass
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

    def _flush_dead_locked(self) -> None:
        while self._dead:
            self._release_locked(self._dead.pop())

    def watch(
        self, d: Path, dev_ino: tuple[int, int], existing: WatchToken | None
    ) -> tuple[WatchToken, int] | None:
        with self._lock:
            self._flush_dead_locked()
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
            self._flush_dead_locked()
            if self._fd < 0 or self._pid != os.getpid():
                return None
            self._drain_locked()
            entry = self._entries.get(token[0])
            if entry is None or entry.epoch != token[1]:
                return None
            return entry.gen

    def release(self, token: WatchToken) -> None:
        with self._lock:
            self._flush_dead_locked()
            self._release_locked(token)

    def schedule_release_all(self, watches: dict[str, WatchToken]) -> None:
        if watches:
            self._dead.extend(watches.values())
            watches.clear()


DIR_MONITOR = DirMonitor(register_fork=True)
