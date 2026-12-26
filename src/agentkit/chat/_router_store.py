"""The router's rows on disk: `subscriptions.json` version 2."""

from __future__ import annotations

import fcntl
import json
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from agentkit.chat._fsio import atomic_write_text

_FILE_KEYS = {"version", "next_sub_gen", "rows"}


class AmbiguousSaveError(OSError):
    """`subscriptions.json` may already hold the new rows after a failed save."""


def _file_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size


@dataclass(frozen=True, slots=True)
class Row:
    """One agent in one thread, or without a session the place for the first one."""

    thread_id: str
    session_id: str | None
    cur: int
    fresh: bool
    as_id: str
    sub_gen: int
    # Up to here, a message by `as_id` is from an older session.
    replay_until: int = -1

    def __post_init__(self) -> None:
        agent = (bool(self.session_id), bool(self.as_id), self.sub_gen > 0)
        if (
            min(self.cur, self.replay_until) < -1
            or agent != (self.session_id is not None,) * 3
        ):
            raise ValueError(f"impossible row: {self}")


_V2_KEYS = tuple(field.name for field in fields(Row))


def _item(row: Row) -> dict[str, Any]:
    item = asdict(row)
    if row.replay_until < 0:
        del item["replay_until"]
    return item


class RouterStore:
    """Persists the rows (`<data_dir>/router/subscriptions.json`)."""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir) / "router"
        self._path = self._dir / "subscriptions.json"
        self._mutex = threading.Lock()

    def load_v2(self) -> tuple[tuple[Row, ...], int]:
        with self._locked():
            if not self._path.exists():
                return (), 1
            return self._parse_v2(json.loads(self._path.read_text(encoding="utf-8")))

    def load(self, is_complete: bool) -> tuple[tuple[Row, ...], int, bool]:
        """Return the rows, the next number, and whether there is a file with them."""
        if self._path.exists():
            return *self.load_v2(), True
        if not is_complete:
            raise RuntimeError(f"Cannot begin {self._path}: incomplete scan")
        return (), 1, False

    def save(self, rows: Sequence[Row], next_sub_gen: int) -> None:
        data = {
            "version": 2,
            "next_sub_gen": next_sub_gen,
            "rows": [_item(row) for row in rows],
        }
        body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        replaced = False
        try:
            with self._locked():
                before = _file_identity(self._path)
                try:
                    atomic_write_text(self._path, body, prefix=".subscriptions.")
                except Exception:
                    try:
                        replaced = _file_identity(self._path) != before
                    except OSError:
                        replaced = True
                    raise
                replaced = True
        except Exception as exc:
            if replaced:
                args = exc.args if isinstance(exc, OSError) else (str(exc),)
                raise AmbiguousSaveError(*args) from exc
            raise

    @contextmanager
    def _locked(self) -> Generator[None]:
        self._dir.mkdir(parents=True, exist_ok=True)
        lock = self._dir / ".subscriptions.lock"
        with self._mutex, open(lock, "a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield

    def _check(self, is_right: bool) -> None:
        if not is_right:
            raise ValueError(
                f"Malformed subscriptions file, or not version 2: {self._path}"
            )

    def _parse_v2(self, raw: Any) -> tuple[tuple[Row, ...], int]:
        self._check(isinstance(raw, dict) and raw.keys() == _FILE_KEYS)
        version, number, items = raw["version"], raw["next_sub_gen"], raw["rows"]
        self._check(type(version) is int and version == 2)
        self._check(type(number) is int and number > 0)
        self._check(isinstance(items, list))
        rows = []
        for item in items:
            self._check(isinstance(item, dict))
            saved: dict[str, Any] = {"replay_until": -1, **item}
            self._check(saved.keys() == set(_V2_KEYS))
            row = [saved[key] for key in _V2_KEYS]
            sid_type = type(None) if row[1] is None else str
            types = (str, sid_type, int, bool, str, int, int)
            self._check(
                all(type(v) is t for v, t in zip(row, types, strict=True)) and row[0]
            )
            try:
                rows.append(Row(*row))
            except ValueError as exc:
                raise ValueError(f"Malformed row in {self._path}: {exc}") from None
        return tuple(rows), number
