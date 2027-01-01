"""On-disk index of the sessions with queued events or recently saved helper state."""

from __future__ import annotations

import fcntl
import os
import stat
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from agentkit.helper._fs import open_regular, try_lock

RESERVED = frozenset(("active", "archive", "slots", "workers", "empty"))
_COMPLETE = ".all-sessions"
_HOLD_TRIES = 200
_HOLD_POLL_S = 0.01


def subdirs(parent: Path | str, skip: frozenset[str] = frozenset()) -> list[str]:
    try:
        with os.scandir(parent) as entries:
            return sorted(
                e.path
                for e in entries
                if e.name not in skip and e.is_dir(follow_symlinks=False)
            )
    except FileNotFoundError:
        return []


def helper_folders(session: str) -> list[str]:
    """List the helper folders of a session. A missing session or a link has none."""
    try:
        mode = os.lstat(session).st_mode
    except FileNotFoundError:
        return []
    return subdirs(session) if stat.S_ISDIR(mode) else []


class ActiveSessions:
    """One empty file for each active session folder, with the name of that folder.

    A worker holds the session while it saves state. The hook adds it after it queues an event.
    `.all-sessions` dates the last pass that added every active session.
    """

    __slots__ = ("_dir", "_state_root")

    def __init__(self, state_root: Path) -> None:
        self._state_root = state_root
        self._dir = state_root / "active"

    def _entry(self, session: str) -> Path:
        return self._dir / os.path.basename(session)

    def _open(self, entry: Path) -> int:
        self._dir.mkdir(parents=True, exist_ok=True)
        return open_regular(entry, os.O_WRONLY | os.O_CREAT)[0]

    def add(self, session: str) -> None:
        os.close(self._open(self._entry(session)))

    @contextmanager
    def hold(self, session: str) -> Generator[None]:
        """Add the session and keep it in the index for the whole block."""
        entry = self._entry(session)
        for _ in range(_HOLD_TRIES):
            self.add(session)
            with try_lock(entry, fcntl.LOCK_SH) as got:
                if got:
                    yield
                    return
            time.sleep(_HOLD_POLL_S)
        raise TimeoutError(f"cannot hold {entry}")

    def try_lock(self, session: str) -> AbstractContextManager[bool]:
        """Lock out every holder, if there is none."""
        return try_lock(self._entry(session), fcntl.LOCK_EX)

    def discard(self, session: str) -> None:
        self._entry(session).unlink(missing_ok=True)

    def sessions(self, now: float, max_age: float) -> list[str] | None:
        """List the indexed session folders, or None when some may be missing."""
        try:
            completed_at = os.lstat(self._dir / _COMPLETE).st_mtime
            if abs(now - completed_at) > max_age:
                return None
            names = os.listdir(self._dir)
        except OSError:
            return None
        skip = RESERVED | {_COMPLETE}
        return [str(self._state_root / n) for n in sorted(names) if n not in skip]

    def set_complete(self, now: float) -> None:
        fd = self._open(self._dir / _COMPLETE)
        try:
            os.utime(fd, (now, now))
        finally:
            os.close(fd)
