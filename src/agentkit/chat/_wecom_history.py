"""WeCom group history: store each group message once, and time the active-window polls.

A group message can reach the bridge twice: as a gateway callback when it mentions
the bot, and as a history copy. The two share no id and name the sender
differently, so `reconcile` pairs them by type, text and time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from agentkit.chat._bounded import KeyedLocks
from agentkit.chat._core_outbox import DuplicateMessage
from agentkit.chat._fsio import atomic_write_text
from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    HistoryPageLimitError,
    WeComMsgMcpClient,
    format_history_text,
    save_history_media,
)
from agentkit.chat._wecom_wire import WeComHistoryPollConfig

logger = logging.getLogger("agentkit.chat.wecom")

_CLOCK_BUFFER_SECONDS = 60
_PAIR_SECONDS = 30
_CLOCK_SKEW_SECONDS = 2
_SETTLE_SECONDS = 180

_LIVE = "live"
_PASSIVE = "passive"
_ADDRESSED = "addressed"


class Store(Protocol):
    def __call__(
        self, text: str, ext_id: str, addressed: bool, *, require_new: bool = False
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class ActiveWindow:
    start: int
    end: int


class Unpaired(NamedTuple):
    """One side of a message whose other side has not been seen."""

    ts: int
    key: str
    source: str


class Fresh(NamedTuple):
    """A history copy to store; `known` equal copies were handled before it."""

    msg: HistoryMessage
    addressed: bool
    known: int


@dataclass(frozen=True, slots=True)
class GroupState:
    """What is settled in one group: all up to `cursor_ts`, and `handled` after it."""

    cursor_ts: int | None = None
    handled: Mapping[tuple[int, str], int] = field(default_factory=dict)
    unpaired: tuple[Unpaired, ...] = ()
    matched_ids: frozenset[str] = frozenset()

    def to_json(self) -> dict[str, Any]:
        """Return the state as JSON data for `from_json`."""
        return {
            "cursor_ts": self.cursor_ts,
            "matched_ids": sorted(self.matched_ids),
            "handled": [[ts, fp, count] for (ts, fp), count in self.handled.items()],
            "unpaired": [list(entry) for entry in self.unpaired],
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> GroupState:
        """Read a saved state; a state from an older release holds only the cursor."""
        cursor = raw["cursor_ts"]
        return cls(
            cursor_ts=None if cursor is None else int(cursor),
            matched_ids=frozenset(raw.get("matched_ids", ())),
            handled={
                (int(ts), str(fp)): int(count)
                for ts, fp, count in raw.get("handled", ())
            },
            unpaired=tuple(
                Unpaired(int(ts), str(key), str(source))
                for ts, key, source in raw.get("unpaired", ())
            ),
        )


def _pair_key(msg_type: str, text: str) -> str:
    compact = "".join(text.split())
    if not compact:
        return ""
    return hashlib.sha256(f"{msg_type}\0{compact}".encode()).hexdigest()[:16]


def _take(
    unpaired: list[Unpaired], ts: int, key: str, sources: Collection[str]
) -> Unpaired | None:
    """Remove and return the other side of a message, preferring nearly equal times."""
    matches = [
        entry
        for entry in unpaired
        if key
        and entry.key == key
        and entry.source in sources
        and abs(entry.ts - ts) <= _PAIR_SECONDS
    ]
    if not matches:
        return None
    best = min(
        matches, key=lambda entry: (abs(entry.ts - ts) > _CLOCK_SKEW_SECONDS, entry.ts)
    )
    unpaired.remove(best)
    return best


def reconcile(
    state: GroupState,
    fetched: Sequence[HistoryMessage],
    *,
    allowed: Collection[str] | None,
    window: ActiveWindow | None,
    now: int,
    oldest: int,
) -> tuple[list[Fresh], GroupState]:
    """Return the fetched copies to store, oldest first, and the state once they are stored.

    A copy inside `window` is addressed to the bot. Files have no stable id, so a
    group of same-second files is returned again as a whole when it grows.
    """
    groups: dict[tuple[int, str], list[HistoryMessage]] = {}
    for msg in sorted(fetched, key=lambda item: item.ts):
        if allowed is None or msg.userid in allowed:
            groups.setdefault((msg.ts, msg.fingerprint()), []).append(msg)
    unpaired = list(state.unpaired)
    handled = dict(state.handled)
    fresh: list[Fresh] = []
    for group, copies in groups.items():
        seen = handled.get(group, 0)
        if len(copies) <= seen:
            continue
        handled[group] = len(copies)
        known = 0 if copies[0].media_ids else seen
        for msg in copies[known:]:
            key = _pair_key(msg.msg_type, msg.text)
            if _take(unpaired, msg.ts, key, (_LIVE,)):
                continue
            addressed = window is not None and window.start <= msg.ts <= window.end
            if key:
                source = _ADDRESSED if addressed else _PASSIVE
                unpaired.append(Unpaired(msg.ts, key, source))
            fresh.append(Fresh(msg, addressed, known))
    settled = [msg.ts for msg in fetched if msg.ts <= now - _SETTLE_SECONDS]
    if state.cursor_ts is not None:
        settled.append(state.cursor_ts)
    cursor = max(settled, default=None)
    closed = oldest - 1 if cursor is None else max(cursor, oldest - 1)
    return fresh, replace(
        state,
        cursor_ts=cursor,
        handled={key: count for key, count in handled.items() if key[0] > closed},
        unpaired=tuple(item for item in unpaired if item.ts + _PAIR_SECONDS > closed),
    )


@dataclass(slots=True)
class _Window:
    active: ActiveWindow
    since: float
    next_poll: float


class WeComHistoryTracker:
    """Stores group callbacks and history once each, and schedules active-window polls."""

    def __init__(
        self,
        *,
        client: WeComMsgMcpClient,
        state_path: Path,
        media_dir: Path,
        config: WeComHistoryPollConfig,
        allowed_user_ids: Collection[str] | None = None,
        wall_clock: Callable[[], float] = time.time,
        mono_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._state_path = state_path
        self._media_dir = media_dir
        self._config = config
        self._total_window = config.fast_window + config.slow_window
        self._allowed = allowed_user_ids
        self._wall = wall_clock
        self._mono = mono_clock
        self._chat_locks: KeyedLocks[str] = KeyedLocks()
        self._cond = threading.Condition()
        self._windows: dict[str, _Window] = {}
        self._groups = self._load_groups()

    @property
    def polling_enabled(self) -> bool:
        """Return whether the active-window poller has a positive total window."""
        return self._total_window > 0

    def _load_groups(self) -> dict[str, GroupState]:
        if not self._state_path.exists():
            return {}
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            return {
                chat_id: GroupState.from_json(entry)
                for chat_id, entry in raw["groups"].items()
            }
        except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt WeCom history state: %r", exc)
            return {}

    def _state(self, chat_id: str) -> GroupState:
        with self._cond:
            return self._groups.get(chat_id, GroupState())

    def _commit(self, chat_id: str, state: GroupState) -> None:
        with self._cond:
            if state == self._groups.get(chat_id, GroupState()):
                return
            self._groups[chat_id] = state
            payload = {
                "groups": {key: item.to_json() for key, item in self._groups.items()}
            }
            try:
                atomic_write_text(self._state_path, json.dumps(payload))
            except OSError as exc:
                logger.warning("Failed to persist WeCom history state: %s", exc)

    def _read(self, chat_id: str, begin: int, end: int) -> list[HistoryMessage]:
        if begin > end:
            return []
        try:
            return self._client.list_messages(chat_id, begin, end)
        except HistoryPageLimitError:
            if begin == end:
                raise
        middle = (begin + end) // 2
        return [
            *self._read(chat_id, begin, middle),
            *self._read(chat_id, middle + 1, end),
        ]

    def _sync(
        self,
        chat_id: str,
        state: GroupState,
        store: Store,
        *,
        until: int,
        window: ActiveWindow | None,
    ) -> tuple[GroupState, str | None]:
        now = int(self._wall())
        oldest = max(0, until - self._config.lookback_days * 86400)
        begin = oldest if state.cursor_ts is None else max(oldest, state.cursor_ts + 1)
        fetched = self._read(chat_id, begin, until)
        fresh, state = reconcile(
            state, fetched, allowed=self._allowed, window=window, now=now, oldest=oldest
        )
        stored: Counter[str] = Counter()
        wake: str | None = None
        for msg, addressed, known in fresh:
            saved = save_history_media(self._client, msg, media_dir=self._media_dir)
            text = format_history_text(msg, saved)
            digest = hashlib.sha256(
                f"{msg.send_time}\0{msg.userid}\0{msg.msg_type}\0{text}".encode()
            ).hexdigest()[:24]
            thread_id = store(text, f"mcp:{digest}#{known + stored[digest]}", addressed)
            stored[digest] += 1
            if addressed:
                wake = thread_id
        return state, wake

    def receive(
        self,
        chat_id: str,
        msg_type: str,
        raw_text: str,
        ts: int,
        *,
        text: str,
        ext_id: str,
        known: Callable[[str], bool],
        store: Store,
    ) -> str | None:
        """Store missed history up to `ts`, then the callback; return the thread to wake.

        Return None when the callback or its addressed history copy was already stored.
        The state is saved last, so a failed or stopped call is repeated, not skipped.
        """
        key = _pair_key(msg_type, raw_text)
        with self._chat_locks.acquire(chat_id):
            state = self._state(chat_id)
            if ext_id in state.matched_ids or known(ext_id):
                return None
            unpaired = list(state.unpaired)
            copy = _take(unpaired, ts, key, (_ADDRESSED, _PASSIVE))
            if copy is None and key:
                unpaired.append(Unpaired(ts, key, _LIVE))
            state = replace(state, unpaired=tuple(unpaired))
            thread_id: str | None = None
            if copy is not None and copy.source == _ADDRESSED:
                state = replace(state, matched_ids=state.matched_ids | {ext_id})
            else:
                try:
                    state, _ = self._sync(chat_id, state, store, until=ts, window=None)
                except Exception:
                    logger.exception("WeCom group backfill failed for %s", chat_id)
                try:
                    thread_id = store(text, ext_id, True, require_new=True)
                except DuplicateMessage:
                    return None
            self._commit(chat_id, state)
        self.touch_active(chat_id, wall_ts=ts)
        return thread_id

    def poll(self, chat_id: str, window: ActiveWindow, store: Store) -> str | None:
        """Store new history; return the thread to wake for copies inside `window`."""
        with self._chat_locks.acquire(chat_id):
            state, thread_id = self._sync(
                chat_id,
                self._state(chat_id),
                store,
                until=min(window.end, int(self._wall()) + _CLOCK_BUFFER_SECONDS),
                window=window,
            )
            self._commit(chat_id, state)
        return thread_id

    def touch_active(self, chat_id: str, *, wall_ts: int | None = None) -> None:
        """Start or extend the active window; messages from `wall_ts` on wake the bot."""
        if not self.polling_enabled:
            return
        now = self._mono()
        floor = int(self._wall()) if wall_ts is None else wall_ts
        end = int(floor + self._total_window)
        first = (
            self._config.fast_interval
            if self._config.fast_window > 0
            else self._config.slow_interval
        )
        with self._cond:
            window = self._windows.get(chat_id)
            if (
                window is not None
                and now < window.since + self._total_window
                and floor <= window.active.end
                and window.active.start <= end
            ):
                floor = min(floor, window.active.start)
                end = max(end, window.active.end)
            active = ActiveWindow(floor, end)
            self._windows[chat_id] = _Window(active, now, now + first)
            self._cond.notify_all()

    def notify(self) -> None:
        """Wake the poller when a callback finishes or the adapter stops."""
        with self._cond:
            self._cond.notify_all()

    def wait_for_due_poll(
        self, stopped: threading.Event, *, busy: Callable[[str], bool] | None = None
    ) -> tuple[str, ActiveWindow] | None:
        """Block until a group is due; return it and its active window, or None once `stopped`.

        The last poll of a window runs when the window ends.
        """
        with self._cond:
            while not stopped.is_set():
                now = self._mono()
                chat_id = min(
                    (key for key in self._windows if busy is None or not busy(key)),
                    key=lambda key: self._windows[key].next_poll,
                    default=None,
                )
                if chat_id is None:
                    self._cond.wait()
                    continue
                window = self._windows[chat_id]
                if window.next_poll > now:
                    self._cond.wait(timeout=window.next_poll - now)
                    continue
                end = window.since + self._total_window
                if now >= end:
                    del self._windows[chat_id]
                else:
                    interval = (
                        self._config.fast_interval
                        if now - window.since < self._config.fast_window
                        else self._config.slow_interval
                    )
                    window.next_poll = min(now + interval, end)
                return chat_id, window.active
        return None
