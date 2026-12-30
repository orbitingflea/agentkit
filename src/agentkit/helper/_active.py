"""On-disk index of the sessions with queued events or recently saved helper state."""

from __future__ import annotations

import os
import stat
from pathlib import Path

RESERVED = frozenset(("active", "archive", "slots", "empty"))
_COMPLETE = ".complete"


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

    A writer adds the session before it saves state and after it queues an event.
    `.complete` dates the last pass that added every active session.
    """

    __slots__ = ("_dir", "_state_root")

    def __init__(self, state_root: Path) -> None:
        self._state_root = state_root
        self._dir = state_root / "active"

    def _touch(self, name: str) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        (self._dir / name).touch(mode=0o600)

    def add(self, session: str) -> None:
        self._touch(os.path.basename(session))

    def discard(self, session: str) -> None:
        (self._dir / os.path.basename(session)).unlink(missing_ok=True)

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
        self._touch(_COMPLETE)
        os.utime(self._dir / _COMPLETE, (now, now))
