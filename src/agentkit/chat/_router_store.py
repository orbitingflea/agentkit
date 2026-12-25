"""Durable v2 `subscriptions.json` store with `flock`, `os.replace`, and v1 backup."""

from __future__ import annotations

import fcntl
import json
import logging
import threading
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentkit.chat._fsio import atomic_write_text
from agentkit.chat._router_automaton import RouterAutomaton, Row, migrate_v1_rows
from agentkit.chat._types import Thread, ThreadLog, ThreadStatus

logger = logging.getLogger(__name__)
_EMPTY = ThreadLog()
_READ_ERRS = (OSError, ValueError, TypeError, RuntimeError)
_V1_KEYS = frozenset({"thread_id", "session_id", "cursor_msg_id"})
_V2_KEYS = ("thread_id", "session_id", "cur", "fresh", "as_id", "sub_gen")
_V2_SET = frozenset(_V2_KEYS)
_V2_ALL = _V2_SET | frozenset({"replay_until"})
ThreadSnapshotFn = Callable[[], Mapping[str, tuple[ThreadStatus, ThreadLog]]]


class RouterStore:
    """Persists v2 router rows (`<data_dir>/router/subscriptions.json`)."""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir) / "router"
        self._path = self._dir / "subscriptions.json"
        self._backup = self._dir / "subscriptions.v1.json"
        self._lock_path = self._dir / ".subscriptions.lock"
        self._mutex = threading.Lock()

    def load_v2(self) -> tuple[tuple[Row, ...], int]:
        with self._locked():
            if not self._path.exists():
                return (), 1
            return _parse_v2(
                json.loads(self._path.read_text(encoding="utf-8")), self._path
            )

    def load_or_migrate(
        self,
        load_threads: ThreadSnapshotFn,
        *,
        check_complete: Callable[[], None] | None = None,
    ) -> tuple[tuple[Row, ...], int, bool]:
        """Load v2 rows, or migrate v1 `subscriptions.json` (backing up v1) into v2."""
        with self._locked():
            if not self._path.exists():
                threads = load_threads()
                if check_complete is not None:
                    check_complete()
                rows, gen = migrate_v1_rows((), threads)
                self._write_locked(rows, gen)
                return rows, gen, False
            text = self._path.read_text(encoding="utf-8")
            raw = json.loads(text)
            ver = raw.get("version") if isinstance(raw, dict) else None
            if type(ver) is int and ver == 2:
                return (*_parse_v2(raw, self._path), True)
            if type(ver) is int and ver == 1:
                assert isinstance(raw, dict)
                v1_subs = _parse_v1(raw, self._path)
                threads = load_threads()
                if check_complete is not None:
                    check_complete()
                atomic_write_text(self._backup, text, prefix=".subscriptions.v1.")
                rows, gen = migrate_v1_rows(v1_subs, threads)
                self._write_locked(rows, gen)
                return rows, gen, False
            raise ValueError(f"Malformed subscriptions file: {self._path}")

    def save(self, rows: Sequence[Row], next_sub_gen: int) -> None:
        with self._locked():
            self._write_locked(rows, next_sub_gen)

    @contextmanager
    def _locked(self) -> Generator[None]:
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._mutex, open(self._lock_path, "a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _write_locked(self, rows: Sequence[Row], gen: int) -> None:
        ser = []
        for r in rows:
            d = asdict(r)
            if r.replay_until < 0:
                del d["replay_until"]
            ser.append(d)
        data = {"version": 2, "next_sub_gen": gen, "rows": ser}
        body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(self._path, body, prefix=".subscriptions.")


def _parse_v1(raw: dict[str, Any], path: Path) -> list[tuple[str, str, str | None]]:
    items = raw.get("subscriptions")
    if raw.keys() != {"version", "subscriptions"} or not isinstance(items, list):
        raise ValueError(f"Malformed subscriptions file: {path}")
    out: list[tuple[str, str, str | None]] = []
    for it in items:
        if not isinstance(it, dict) or it.keys() != _V1_KEYS:
            raise ValueError(f"Malformed subscription in {path}")
        t, s, c = it["thread_id"], it["session_id"], it["cursor_msg_id"]
        if not (
            isinstance(t, str)
            and t
            and isinstance(s, str)
            and s
            and isinstance(c, str | None)
        ):
            raise ValueError(f"Malformed subscription in {path}")
        out.append((t, s, c))
    return out


def _parse_v2(raw: Any, path: Path) -> tuple[tuple[Row, ...], int]:
    ok = isinstance(raw, dict) and raw.keys() == {"version", "next_sub_gen", "rows"}
    if not (
        ok
        and type(raw["version"]) is int
        and raw["version"] == 2
        and type(raw["next_sub_gen"]) is int
        and raw["next_sub_gen"] >= 1
        and isinstance(raw["rows"], list)
    ):
        raise ValueError(f"Malformed subscriptions file: {path}")
    rows: list[Row] = []
    for it in raw["rows"]:
        if not isinstance(it, dict) or not (_V2_SET <= it.keys() <= _V2_ALL):
            raise ValueError(f"Malformed row in {path}")
        t, s, c, f, a, g = (it[k] for k in _V2_KEYS)
        ru = it.get("replay_until", -1)
        ok_r = isinstance(t, str) and t and isinstance(s, str | None) and type(c) is int
        if not (
            ok_r
            and isinstance(f, bool)
            and isinstance(a, str)
            and type(g) is int
            and type(ru) is int
        ):
            raise ValueError(f"Malformed row in {path}")
        try:
            rows.append(Row(t, s, c, f, a, g, ru))
        except ValueError as exc:
            raise ValueError(f"Malformed row in {path}: {exc}") from None
    return tuple(rows), raw["next_sub_gen"]


def load_automaton(
    store: RouterStore,
    scan_threads: Callable[[], Iterable[tuple[str, str, Thread | Exception]]],
    thread_log: Callable[[str, str], ThreadLog],
    *,
    max_turn_files: int = 0,
) -> tuple[RouterAutomaton, tuple[str, ...]]:
    ts: dict[str, tuple[ThreadStatus, ThreadLog]] = {}
    logs: dict[str, ThreadLog] = {}
    inc = False

    def _scan() -> dict[str, tuple[ThreadStatus, ThreadLog]]:
        nonlocal ts, logs, inc
        ts, logs, inc = {}, {}, False
        for p, tid, item in scan_threads():
            if not tid:
                inc = True
                logger.warning("Skipping unreadable project %s on startup: %s", p, item)
            elif isinstance(item, Exception):
                logger.warning("Skipping unreadable thread %s/%s: %s", p, tid, item)
                ts.setdefault(tid, ("done", _EMPTY))
            else:
                try:
                    log = thread_log(p, tid)
                    ts[tid], logs[tid] = (item.status, log), log
                except _READ_ERRS as exc:
                    logger.warning("Skipping unreadable log %s/%s: %s", p, tid, exc)
                    ts[tid] = (item.status, _EMPTY)
        return ts

    def _ok() -> None:
        if inc:
            raise RuntimeError("Cannot migrate v1 subscriptions: incomplete scan")

    rows, gen, existed = store.load_or_migrate(_scan, check_complete=_ok)
    auto = RouterAutomaton(rows, next_sub_gen=gen, max_turn_files=max_turn_files)
    if existed:
        _scan()
        if auto.reset_and_repair(ts, prune_missing=not inc):
            store.save(auto.all_rows(), auto.next_sub_gen)
    return auto, auto.due_threads(logs)
