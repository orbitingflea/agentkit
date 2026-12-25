"""The router's rows on disk: `subscriptions.json` version 2, and version 1 for one last read."""

from __future__ import annotations

import fcntl
import json
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from agentkit.chat._fsio import atomic_write_text
from agentkit.chat._types import ThreadLog, ThreadStatus

HISTORY_MESSAGES = 50
_V1_KEYS = {"thread_id", "session_id", "cursor_msg_id"}
Threads = Mapping[str, tuple[ThreadStatus, ThreadLog]]


def _is_version(raw: Any, number: int) -> bool:
    version = raw.get("version") if isinstance(raw, dict) else None
    return type(version) is int and version == number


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
        self._backup = self._dir / "subscriptions.v1.json"
        self._mutex = threading.Lock()

    def load_v2(self) -> tuple[tuple[Row, ...], int]:
        with self._locked():
            if not self._path.exists():
                return (), 1
            return self._parse_v2(json.loads(self._path.read_text(encoding="utf-8")))

    def load(
        self, threads: Threads, is_complete: bool
    ) -> tuple[tuple[Row, ...], int, bool]:
        """Return the rows, the next number, and whether the file has them in version 2.

        Keeps a copy of a version 1 file. The first `save` replaces the file itself.
        """
        with self._locked():
            is_there = self._path.exists()
            text = self._path.read_text(encoding="utf-8") if is_there else "null"
            raw = json.loads(text)
            if is_there and not _is_version(raw, 1):
                return *self._parse_v2(raw), True
            if not is_complete:
                raise RuntimeError("Cannot migrate v1 subscriptions: incomplete scan")
            if not is_there:
                return (), 1, False
            rows = self._parse_v1(raw, threads)
            atomic_write_text(self._backup, text, prefix=".subscriptions.v1.")
            return rows, len(rows) + 1, False

    def save(self, rows: Sequence[Row], next_sub_gen: int) -> None:
        data = {
            "version": 2,
            "next_sub_gen": next_sub_gen,
            "rows": [_item(row) for row in rows],
        }
        body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        with self._locked():
            atomic_write_text(self._path, body, prefix=".subscriptions.")

    @contextmanager
    def _locked(self) -> Generator[None]:
        self._dir.mkdir(parents=True, exist_ok=True)
        lock = self._dir / ".subscriptions.lock"
        with self._mutex, open(lock, "a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield

    def _check(self, is_right: bool) -> None:
        if not is_right:
            raise ValueError(f"Malformed subscriptions file: {self._path}")

    def _parse_v1(self, raw: dict[str, Any], threads: Threads) -> tuple[Row, ...]:
        items = raw.get("subscriptions")
        self._check(len(raw) == 2 and isinstance(items, list))
        rows: dict[tuple[str, str], Row] = {}
        for item in items or ():
            self._check(isinstance(item, dict) and item.keys() == _V1_KEYS)
            tid, sid, cursor = (
                item[k] for k in ("thread_id", "session_id", "cursor_msg_id")
            )
            self._check(all(isinstance(v, str) and v for v in (tid, sid)))
            self._check(isinstance(cursor, str | None))
            if tid not in threads or (tid, sid) in rows:
                continue
            status, log = threads[tid]
            pos, is_new = log.pos(cursor), False
            if pos is None and status == "done":
                pos = len(log.entries) - 1
            elif pos is None:
                live = [i for i, entry in enumerate(log.entries) if not entry.deleted]
                pos = (
                    live[-HISTORY_MESSAGES] - 1 if len(live) > HISTORY_MESSAGES else -1
                )
                is_new = True
            old = len(log.entries) - 1 if is_new else -1
            rows[tid, sid] = Row(tid, sid, pos, is_new, sid, len(rows) + 1, old)
        return tuple(rows.values())

    def _parse_v2(self, raw: Any) -> tuple[tuple[Row, ...], int]:
        self._check(_is_version(raw, 2) and len(raw) == 3)
        number, items = raw.get("next_sub_gen"), raw.get("rows")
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
