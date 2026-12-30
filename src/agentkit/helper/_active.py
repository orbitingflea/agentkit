"""On-disk index of the helper roots with queued events or recently saved state."""

from __future__ import annotations

import os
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


class ActiveRoots:
    """One empty file `<session>:<helper>` for each active root.

    A writer adds a root before it saves state and after it queues an event.
    `.complete` dates the last pass that added every active root.
    """

    __slots__ = ("_dir", "_state_root")

    def __init__(self, state_root: Path) -> None:
        self._state_root = state_root
        self._dir = state_root / "active"

    def _entry(self, root: Path) -> Path:
        return self._dir / f"{root.parent.name}:{root.name}"

    def _touch(self, entry: Path) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        entry.touch(mode=0o600)

    def add(self, root: Path) -> None:
        self._touch(self._entry(root))

    def discard(self, root: Path) -> None:
        self._entry(root).unlink(missing_ok=True)

    def roots(self) -> list[Path]:
        return [
            self._state_root.joinpath(*name.split(":", 1))
            for name in sorted(os.listdir(self._dir))
            if ":" in name
        ]

    def is_complete(self, now: float, max_age: float) -> bool:
        try:
            completed_at = os.lstat(self._dir / _COMPLETE).st_mtime
        except FileNotFoundError:
            return False
        return abs(now - completed_at) <= max_age

    def set_complete(self, now: float) -> None:
        stamp = self._dir / _COMPLETE
        self._touch(stamp)
        os.utime(stamp, (now, now))
