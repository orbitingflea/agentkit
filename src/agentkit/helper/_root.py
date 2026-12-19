"""Per-(session, helper) state root owning locking, state I/O, queue scan, and pruning."""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import stat
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentkit.helper import HandledTx, HookEvent, Mark, PartialTurn, State, Talk
from agentkit.helper._config import (
    DEAD_PRUNE_S,
    IDLE_STATE_PRUNE_S,
    MAX_TRIES,
    RETRY_S,
    TMP_PRUNE_S,
)
from agentkit.helper._fs import (
    atomic_write_json,
    clamp_deadline_ts,
    clamp_past_ts,
    home,
    is_int,
    is_num,
    open_regular,
    read_regular_text,
)


def _str_int_map(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and is_int(v)}


def _str_ts_map(raw: Any, now: float) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {
        k: clamp_past_ts(v, now)
        for k, v in raw.items()
        if isinstance(k, str) and is_num(v)
    }


def _str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return list(dict.fromkeys(k for k in raw if isinstance(k, str)))


def _parse_talk(raw_talk: Any, now: float) -> Talk | None:
    if not (
        isinstance(raw_talk, dict)
        and isinstance(raw_talk.get("fingerprint"), str)
        and isinstance(raw_talk.get("resume_id"), str)
        and is_int(raw_talk.get("turns"))
        and is_num(raw_talk.get("at"))
    ):
        return None
    talk = Talk(
        fingerprint=raw_talk["fingerprint"],
        resume_id=raw_talk["resume_id"],
        turns=raw_talk["turns"],
        at=clamp_past_ts(raw_talk["at"], now),
    )
    raw_ctx = raw_talk.get("context_tokens")
    if is_int(raw_ctx) and 0 <= raw_ctx < 2**63:
        talk["context_tokens"] = raw_ctx
    raw_launch = raw_talk.get("launch")
    if (
        isinstance(raw_launch, dict)
        and raw_launch
        and all(isinstance(k, str) for k in raw_launch)
    ):
        talk["launch"] = raw_launch
    return talk


def _parse_handled_tx(raw: Any) -> HandledTx | None:
    if (
        isinstance(raw, dict)
        and isinstance(raw.get("path"), str)
        and is_int(raw.get("ino"))
        and is_int(raw.get("lines"))
        and is_int(raw.get("size_bytes"))
    ):
        return HandledTx(
            path=raw["path"],
            ino=raw["ino"],
            lines=raw["lines"],
            size_bytes=raw["size_bytes"],
        )
    return None


def _parse_partial_turn(raw: Any, now: float) -> PartialTurn | None:
    if not (
        isinstance(raw, dict) and is_num(raw.get("ran_at")) and is_int(raw.get("line"))
    ):
        return None
    pt = PartialTurn(
        ran_at=clamp_deadline_ts(raw["ran_at"], now, 0.0),
        talk=_parse_talk(raw.get("talk"), now),
        line=raw["line"],
    )
    if isinstance(raw.get("path"), str):
        pt["path"] = raw["path"]
    if is_int(raw.get("ino")):
        pt["ino"] = raw["ino"]
    return pt


def copy_talk(talk: Talk | None) -> Talk | None:
    if talk is None:
        return None
    cp = Talk(
        fingerprint=talk["fingerprint"],
        resume_id=talk["resume_id"],
        turns=talk["turns"],
        at=talk["at"],
    )
    if "context_tokens" in talk:
        cp["context_tokens"] = talk["context_tokens"]
    if "launch" in talk:
        cp["launch"] = dict(talk["launch"])
    return cp


def copy_partial_turn(pt: PartialTurn) -> PartialTurn:
    cp = PartialTurn(ran_at=pt["ran_at"], talk=copy_talk(pt["talk"]), line=pt["line"])
    if "path" in pt:
        cp["path"] = pt["path"]
    if "ino" in pt:
        cp["ino"] = pt["ino"]
    return cp


def _copy_handled_tx(tx: HandledTx) -> HandledTx:
    return HandledTx(
        path=tx["path"],
        ino=tx["ino"],
        lines=tx["lines"],
        size_bytes=tx["size_bytes"],
    )


def clear_partial(state: State) -> None:
    state.pop("handled_plugins", None)
    state.pop("partial_tries", None)
    state.pop("handled_for", None)
    state.pop("handled_tx", None)
    state.pop("partial_turn", None)


def set_partial(
    state: State,
    handled: list[str],
    tries: int,
    scope: list[str],
    handled_tx: HandledTx | None,
    partial_turn: PartialTurn | None,
) -> None:
    if handled or tries > 0:
        state["handled_plugins"] = list(handled)
        state["partial_tries"] = tries
        state["handled_for"] = list(scope)
        if handled_tx is not None:
            state["handled_tx"] = _copy_handled_tx(handled_tx)
        else:
            state.pop("handled_tx", None)
        if partial_turn is not None:
            state["partial_turn"] = copy_partial_turn(partial_turn)
        else:
            state.pop("partial_turn", None)
    else:
        clear_partial(state)


def prepare_partial(
    state: State, fset: set[str]
) -> tuple[list[str], int, list[str], HandledTx | None, PartialTurn | None]:
    prev_hp = list(state.get("handled_plugins") or ())
    prev_pt = state.get("partial_tries", 0)
    prev_h = list(state.get("handled_for") or ())
    prev_tx = state.get("handled_tx")
    prev_turn = state.get("partial_turn")
    if (prev_hp or prev_pt > 0) and (set(prev_h) & fset):
        p_turn = copy_partial_turn(prev_turn) if prev_turn is not None else None
        if fset <= set(prev_h):
            h_tx = _copy_handled_tx(prev_tx) if prev_tx is not None else None
            return prev_hp, prev_pt, prev_h, h_tx, p_turn
        return [], prev_pt, prev_h, None, p_turn
    return [], 0, [], None, None


def make_partial_turn(
    ran_at: float,
    talk: Talk | None,
    line: int,
    tx_sig: HandledTx | None,
) -> PartialTurn:
    pt = PartialTurn(
        ran_at=ran_at,
        talk=copy_talk(talk),
        line=line if talk is not None else 0,
    )
    if tx_sig is not None:
        pt["path"] = tx_sig["path"]
        pt["ino"] = tx_sig["ino"]
    return pt


def partial_commit_fields(
    pt: PartialTurn | None,
    talk: Talk | None,
    tx_sig: HandledTx | None,
) -> tuple[float | None, int | None]:
    if pt is None:
        return None, None
    ran_at = pt["ran_at"]
    if talk is None:
        return ran_at, None
    if (
        tx_sig is not None
        and pt.get("path") == tx_sig["path"]
        and pt.get("ino") == tx_sig["ino"]
        and 0 <= pt["line"] <= tx_sig["lines"]
    ):
        return ran_at, pt["line"]
    return ran_at, 0


def _has_partial(state: State) -> bool:
    return (
        "handled_plugins" in state
        or "partial_tries" in state
        or "handled_for" in state
        or "handled_tx" in state
        or "partial_turn" in state
    )


def _archive_file(src: Path, archive_dir: Path) -> None:
    try:
        st = os.lstat(src)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        src.unlink(missing_ok=True)
        return
    archive_dir.mkdir(parents=True, exist_ok=True)
    os.replace(src, archive_dir / src.name)


@dataclass(slots=True)
class _Sweep:
    queued: bool = False
    archive: bool = False
    remove: list[Path] = field(default_factory=list)
    dead: list[Path] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Root:
    path: Path

    @property
    def helper(self) -> str:
        return self.path.name

    @property
    def state_root(self) -> Path:
        return (
            self.path.parents[1]
            if len(self.path.parents) >= 2
            else home("XDG_STATE_HOME", ".local/state")
        )

    @property
    def queue(self) -> Path:
        return self.path / "queue"

    @property
    def state_path(self) -> Path:
        return self.path / "state.json"

    @property
    def lock_path(self) -> Path:
        return self.path / "lock"

    @property
    def worker_log(self) -> Path:
        return self.path / "worker.log"

    @contextmanager
    def lock(self) -> Generator[bool]:
        fd = -1
        try:
            try:
                fd, st_fd = open_regular(
                    self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                )
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                st_path = os.lstat(self.lock_path)
                got = (
                    stat.S_ISREG(st_path.st_mode)
                    and st_path.st_ino == st_fd.st_ino
                    and st_path.st_dev == st_fd.st_dev
                )
            except OSError:
                got = False
            yield got
        finally:
            if fd >= 0:
                os.close(fd)

    def save(self, state: State) -> None:
        posted = state.get("posted")
        if isinstance(posted, dict) and posted:
            cutoff = time.time() - IDLE_STATE_PRUNE_S
            kept: dict[str, float] = {}
            for k, v in posted.items():
                if not isinstance(k, str) or not is_num(v):
                    continue
                try:
                    ts = float(v)
                except OverflowError:
                    continue
                if math.isfinite(ts) and ts >= cutoff:
                    kept[k] = v
            state["posted"] = kept
        atomic_write_json(self.state_path, state)

    def load(self) -> State:
        now = time.time()
        try:
            raw = json.loads(read_regular_text(self.state_path))
            if not isinstance(raw, dict):
                raw = {}
        except (OSError, ValueError):
            raw = {}
        talk = _parse_talk(raw.get("talk"), now)
        raw_mark = raw.get("mark")
        mark: Mark = {}
        if isinstance(raw_mark, dict):
            if is_num(raw_mark.get("ran_at")):
                mark["ran_at"] = clamp_deadline_ts(raw_mark["ran_at"], now, 0.0)
            if is_int(raw_mark.get("size_bytes")):
                mark["size_bytes"] = raw_mark["size_bytes"]
            if is_int(raw_mark.get("line")):
                mark["line"] = raw_mark["line"]
            if is_int(raw_mark.get("committed_line")):
                mark["committed_line"] = raw_mark["committed_line"]
            if isinstance(raw_mark.get("path"), str):
                mark["path"] = raw_mark["path"]
            if is_int(raw_mark.get("ino")):
                mark["ino"] = raw_mark["ino"]
        raw_delivered = raw.get("delivered")
        delivered = (
            [k for k in raw_delivered if isinstance(k, str)]
            if isinstance(raw_delivered, list)
            else []
        )
        raw_delivered_for = raw.get("delivered_for")
        delivered_for = (
            [k for k in raw_delivered_for if isinstance(k, str)]
            if isinstance(raw_delivered_for, list)
            else []
        )
        state: State = {
            "talk": talk,
            "mark": mark,
            "posted": _str_ts_map(raw.get("posted"), now),
            "delivered": delivered,
            "delivered_for": delivered_for,
            "crashes": _str_int_map(raw.get("crashes")),
            "first_fail": _str_ts_map(raw.get("first_fail"), now),
            "retry_at": clamp_deadline_ts(raw.get("retry_at"), now, RETRY_S),
        }
        hp = _str_list(raw.get("handled_plugins"))
        raw_pt = raw.get("partial_tries")
        pt = raw_pt if is_int(raw_pt) and raw_pt > 0 else 0
        h_for = _str_list(raw.get("handled_for"))
        h_tx = _parse_handled_tx(raw.get("handled_tx"))
        p_turn = _parse_partial_turn(raw.get("partial_turn"), now)
        if hp:
            state["handled_plugins"] = hp
        if pt > 0:
            state["partial_tries"] = pt
        if h_for:
            state["handled_for"] = h_for
        if h_tx is not None:
            state["handled_tx"] = h_tx
        if p_turn is not None:
            state["partial_turn"] = p_turn
        return state

    def enqueue(self, ev: HookEvent) -> Path:
        for attempt in range(2):
            self.queue.mkdir(parents=True, exist_ok=True)
            dest = (
                self.queue
                / f"{time.time_ns()}.{os.getpid()}.{os.urandom(4).hex()}.json"
            )
            try:
                atomic_write_json(dest, ev)
                return dest
            except FileNotFoundError:
                if attempt == 1:
                    raise
        raise RuntimeError("enqueue retry exhausted")

    def queued(self) -> list[Path]:
        if not self.queue.is_dir():
            return []
        return sorted(self.queue.glob("*.json"))

    def scan(
        self, log: logging.Logger | None = None
    ) -> tuple[State, list[Path], tuple[HookEvent, ...]] | None:
        logger = logging.getLogger(__name__) if log is None else log
        state = self.load()
        crashes = state["crashes"]
        files: list[Path] = []
        evs_list: list[HookEvent] = []
        quarantined = False

        def _dead(path: Path, reason: str) -> None:
            nonlocal quarantined
            try:
                path.rename(path.with_suffix(".dead"))
            except FileNotFoundError:
                return
            logger.warning("dead-letter %s: reason=%s", path, reason)
            quarantined = True

        for f in self.queued():
            if crashes.get(f.name, 0) >= MAX_TRIES:
                _dead(f, "max_crashes")
                continue
            try:
                ev = json.loads(read_regular_text(f))
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                _dead(f, "malformed")
                continue
            if (
                not isinstance(ev, dict)
                or not isinstance(ev.get("session_id"), str)
                or not ev["session_id"]
                or "\x00" in ev["session_id"]
                or not isinstance(
                    tp_raw := ev.get("transcript_path"), (str, type(None))
                )
                or (isinstance(tp_raw, str) and "\x00" in tp_raw)
            ):
                _dead(f, "malformed")
                continue
            files.append(f)
            evs_list.append(ev)

        evs = tuple(evs_list)
        if not evs:
            if (
                quarantined
                or state["crashes"]
                or state["first_fail"]
                or state["delivered"]
                or state.get("delivered_for")
                or state["retry_at"]
                or _has_partial(state)
            ):
                state["crashes"] = {}
                state["first_fail"] = {}
                state["delivered"] = []
                state["delivered_for"] = []
                state["retry_at"] = 0.0
                clear_partial(state)
                self.save(state)
            return None

        if time.time() < state["retry_at"]:
            return None
        return state, files, evs

    def _inspect(self, now: float, root_mtime: float | None = None) -> _Sweep | None:
        result = _Sweep()
        fresh_dead = False
        state = queue = None

        def expired(entry: os.DirEntry[str], ttl: int) -> bool:
            try:
                return now - entry.stat(follow_symlinks=False).st_mtime > ttl
            except FileNotFoundError:
                return False

        try:
            with os.scandir(self.path) as entries:
                for entry in entries:
                    if entry.name == "state.json":
                        state = entry
                    elif entry.name == "queue":
                        if not entry.is_dir(follow_symlinks=False):
                            return None
                        queue = entry
                    elif entry.name.endswith(".tmp") and expired(entry, TMP_PRUNE_S):
                        result.remove.append(Path(entry.path))
            if queue:
                with os.scandir(queue.path) as entries:
                    for entry in entries:
                        if entry.name.endswith(".json"):
                            result.queued = True
                        elif entry.name.endswith(".dead"):
                            if expired(entry, DEAD_PRUNE_S):
                                result.dead.append(Path(entry.path))
                            else:
                                fresh_dead = True
                        elif entry.name.endswith(".tmp") and expired(
                            entry, TMP_PRUNE_S
                        ):
                            result.remove.append(Path(entry.path))
            if not result.queued and not fresh_dead:
                if state:
                    root_mtime = state.stat(follow_symlinks=False).st_mtime
                elif root_mtime is None:
                    root_mtime = os.lstat(self.path).st_mtime
                result.archive = now - root_mtime > IDLE_STATE_PRUNE_S
        except OSError:
            return None
        return result

    def sweep(self, now: float) -> bool:
        """Report pending work. Only cleanup candidates need a locked second look."""
        found = self._inspect(now)
        if found is None:
            return False
        if found.archive or found.remove or found.dead:
            self.prune(now)
        return found.queued

    def prune(self, now: float) -> None:
        if not math.isfinite(now):
            return
        try:
            root_st = os.lstat(self.path)
        except OSError:
            return
        if not stat.S_ISDIR(root_st.st_mode):
            return

        with self.lock() as got:
            if not got:
                return
            found = self._inspect(now, root_st.st_mtime)
            if found is None:
                return
            if not found.archive:
                found.remove.extend(found.dead)
            for path in found.remove:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            if not found.archive:
                return

            day = datetime.fromtimestamp(now, tz=UTC).date().isoformat()
            archive_dir = (
                self.state_root / "archive" / day / self.path.parent.name / self.helper
            )
            with suppress(OSError):
                for entry in found.dead:
                    _archive_file(entry, archive_dir)
                with suppress(FileNotFoundError):
                    os.rmdir(self.queue)
                _archive_file(self.state_path, archive_dir)
                _archive_file(self.worker_log, archive_dir)
                self.lock_path.unlink(missing_ok=True)
                os.rmdir(self.path)
                if self.path.parent != self.state_root:
                    os.rmdir(self.path.parent)
