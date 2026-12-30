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
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any

from agentkit.helper import Checkpoint, HookEvent, Mark, PartialTurn, State, Talk
from agentkit.helper._active import ActiveSessions, helper_folders
from agentkit.helper._config import (
    ACTIVE_S,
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


def _parse_checkpoint(raw: Any) -> Checkpoint | None:
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("target"), dict)
        and isinstance(raw.get("cursor"), dict)
        and is_int(raw.get("committed_line"))
        and raw["committed_line"] >= 0
    ):
        return None
    from agentkit.agent import parse_session_cursor, parse_session_target

    target = parse_session_target(raw["target"])
    cursor = parse_session_cursor(raw["cursor"])
    if target is None or cursor is None or cursor.kind != target.kind:
        return None
    return Checkpoint(
        target=target,
        cursor=cursor,
        committed_line=raw["committed_line"],
    )


def _parse_partial_turn(raw: Any, now: float) -> PartialTurn | None:
    if not isinstance(raw, dict) or not is_num(raw.get("ran_at")):
        return None
    return PartialTurn(
        ran_at=clamp_deadline_ts(raw["ran_at"], now, 0.0),
        talk=_parse_talk(raw.get("talk"), now),
        seen=_parse_checkpoint(raw.get("seen")),
    )


def clear_partial(state: State) -> None:
    state.pop("handled_plugins", None)
    state.pop("partial_tries", None)
    state.pop("handled_for", None)
    state.pop("handled_tx", None)
    state.pop("partial_turn", None)


def prepare_partial(state: State, files: set[str]) -> None:
    previous = set(state.get("handled_for", ()))
    if not files.intersection(previous) or not (
        state.get("handled_plugins") or state.get("partial_tries")
    ):
        clear_partial(state)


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


def _restore_missing_file(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        return
    with suppress(OSError):
        src.unlink(missing_ok=True)


class _Sweep:
    __slots__ = ("active", "archive", "dead", "queued", "remove")

    def __init__(self, *, active: bool = False) -> None:
        self.queued = False
        self.active = active
        self.archive = False
        self.remove: list[Path] = []
        self.dead: list[Path] = []


def _inspect_path(
    path: Path | str, now: float, root_mtime: float | None = None
) -> _Sweep:
    """Classify a helper folder. One that cannot be read is active and has nothing to clean."""
    result = _Sweep()
    keep = False
    state = queue = None

    def expired(entry: os.DirEntry[str], ttl: int) -> bool:
        try:
            return now - entry.stat(follow_symlinks=False).st_mtime > ttl
        except FileNotFoundError:
            return False

    try:
        with os.scandir(path) as entries:
            for entry in entries:
                name = entry.name
                folder = entry.is_dir(follow_symlinks=False)
                if name == "queue":
                    if not folder:
                        return _Sweep(active=True)
                    queue = entry
                    continue
                keep |= folder
                if name == "state.json":
                    state = entry
                elif name in ("lock", ".lock", "worker.log"):
                    continue
                elif name.endswith(".tmp"):
                    if expired(entry, TMP_PRUNE_S):
                        result.remove.append(Path(entry.path))
                    else:
                        keep = True
                else:
                    keep = True
        if queue:
            with os.scandir(queue.path) as entries:
                for entry in entries:
                    name = entry.name
                    if name.endswith(".json"):
                        result.queued = True
                    elif name.endswith(".dead"):
                        if expired(entry, DEAD_PRUNE_S):
                            result.dead.append(Path(entry.path))
                        else:
                            keep = True
                    elif name.endswith(".tmp"):
                        if expired(entry, TMP_PRUNE_S):
                            result.remove.append(Path(entry.path))
                        else:
                            keep = True
                    else:
                        keep = True
        result.active = result.queued
        if state:
            root_mtime = state.stat(follow_symlinks=False).st_mtime
            result.active |= now - root_mtime <= ACTIVE_S
        if not result.queued and not keep:
            if root_mtime is None:
                root_mtime = os.lstat(path).st_mtime
            result.archive = now - root_mtime > IDLE_STATE_PRUNE_S
    except OSError:
        return _Sweep(active=True)
    return result


def sweep_path(path: Path | str, now: float) -> tuple[bool, bool]:
    """Report pending work and activity. Only cleanup candidates need a locked second look."""
    found = _inspect_path(path, now)
    if found.archive or found.remove or found.dead:
        Root(path if isinstance(path, Path) else Path(path)).prune(now)
    return found.queued, found.active


def _session_active(session: str, now: float) -> bool:
    try:
        folders = helper_folders(session)
    except OSError:
        return True
    return any(_inspect_path(path, now).active for path in folders)


def retire_session(session: str, now: float) -> None:
    """Drop an idle session from the index. The last check catches an event queued meanwhile."""
    index = ActiveSessions(Path(session).parent)
    with ExitStack() as locks:
        for path in helper_folders(session):
            if not locks.enter_context(Root(Path(path)).lock()):
                return
        if _session_active(session, now):
            return
        index.discard(session)
        if _session_active(session, now):
            index.add(session)


class Root:
    __slots__ = ("_path",)

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Root) and self._path == other._path

    def __hash__(self) -> int:
        return hash(self._path)

    def __repr__(self) -> str:
        return f"Root(path={self._path!r})"

    @property
    def helper(self) -> str:
        return self.path.name

    @property
    def state_root(self) -> Path:
        return self.path.parents[1]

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
        if posted := state.get("posted"):
            cutoff = time.time() - IDLE_STATE_PRUNE_S
            state["posted"] = {
                k: v for k, v in posted.items() if math.isfinite(v) and v >= cutoff
            }
        ActiveSessions(self.state_root).add(str(self._path.parent))
        atomic_write_json(self.state_path, state)

    def _read_raw_state(self) -> dict[str, Any]:
        try:
            raw = json.loads(read_regular_text(self.state_path))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def retry_at(self) -> float:
        raw = self._read_raw_state()
        return clamp_deadline_ts(raw.get("retry_at"), time.time(), RETRY_S)

    def load(self) -> State:
        now = time.time()
        raw = self._read_raw_state()
        talk = _parse_talk(raw.get("talk"), now)
        raw_mark = raw.get("mark")
        mark: Mark = {}
        if isinstance(raw_mark, dict):
            if is_num(raw_mark.get("ran_at")):
                mark["ran_at"] = clamp_deadline_ts(raw_mark["ran_at"], now, 0.0)
            if (checkpoint := _parse_checkpoint(raw_mark)) is not None:
                mark.update(**checkpoint)
            if is_int(raw_mark.get("size_bytes")):
                mark["size_bytes"] = raw_mark["size_bytes"]
            if (
                isinstance(raw_mark.get("size_session"), str)
                and raw_mark["size_session"]
            ):
                mark["size_session"] = raw_mark["size_session"]
            if is_int(raw_mark.get("line")) and raw_mark["line"] >= 0:
                mark["line"] = raw_mark["line"]
        state: State = {
            "talk": talk,
            "mark": mark,
            "posted": _str_ts_map(raw.get("posted"), now),
            "delivered": _str_list(raw.get("delivered")),
            "delivered_for": _str_list(raw.get("delivered_for")),
            "crashes": _str_int_map(raw.get("crashes")),
            "first_fail": _str_ts_map(raw.get("first_fail"), now),
            "retry_at": clamp_deadline_ts(raw.get("retry_at"), now, RETRY_S),
        }
        hp = _str_list(raw.get("handled_plugins"))
        raw_pt = raw.get("partial_tries")
        pt = raw_pt if is_int(raw_pt) and raw_pt > 0 else 0
        h_for = _str_list(raw.get("handled_for"))
        h_tx = _parse_checkpoint(raw.get("handled_tx"))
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
            except OSError as exc:
                logger.warning(
                    "dead-letter %s rename failed (%s): %s; unlinking",
                    path,
                    reason,
                    exc,
                )
                with suppress(OSError):
                    path.unlink()
                quarantined = True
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

    def _inspect(self, now: float, root_mtime: float | None = None) -> _Sweep:
        return _inspect_path(self._path, now, root_mtime)

    def _restore_staging(self, staging: Path) -> None:
        try:
            os.rename(staging, self.path)
            return
        except OSError:
            pass
        staging_queue = staging / "queue"
        if staging_queue.is_dir() and not staging_queue.is_symlink():
            with suppress(OSError):
                self.queue.mkdir(parents=True, exist_ok=True)
                with os.scandir(staging_queue) as entries:
                    for entry in entries:
                        with suppress(OSError):
                            os.replace(entry.path, self.queue / entry.name)
                os.rmdir(staging_queue)
        for name in ("state.json", "worker.log"):
            _restore_missing_file(staging / name, self.path / name)
        with suppress(OSError):
            (staging / "lock").unlink(missing_ok=True)
            (staging / ".lock").unlink(missing_ok=True)
            os.rmdir(staging)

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
            if not found.archive:
                found.remove.extend(found.dead)
            for path in found.remove:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            if not found.archive:
                return

            import secrets
            from datetime import UTC, datetime

            day = datetime.fromtimestamp(now, tz=UTC).date().isoformat()
            archive_dir = (
                self.state_root / "archive" / day / self.path.parent.name / self.helper
            )
            staging = (
                self.path.parent
                / f".{self.helper}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
            )
            with suppress(OSError):
                for entry in found.dead:
                    _archive_file(entry, archive_dir)
                with suppress(FileNotFoundError):
                    os.rmdir(self.queue)
                os.rename(self.path, staging)
                try:
                    with os.scandir(staging) as entries:
                        unexpected = any(
                            e.name not in ("state.json", "worker.log", "lock", ".lock")
                            for e in entries
                        )
                except OSError:
                    self._restore_staging(staging)
                    return
                if unexpected:
                    self._restore_staging(staging)
                    return
                _archive_file(staging / "state.json", archive_dir)
                _archive_file(staging / "worker.log", archive_dir)
                (staging / "lock").unlink(missing_ok=True)
                (staging / ".lock").unlink(missing_ok=True)
                os.rmdir(staging)
                os.rmdir(self.path.parent)
