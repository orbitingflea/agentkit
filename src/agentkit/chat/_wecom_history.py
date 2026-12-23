"""WeCom group history cursor persistence, WS deduplication, and active-window scheduler."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    HistoryPageLimitError,
    WeComMsgMcpClient,
)
from agentkit.chat._wecom_wire import WeComHistoryPollConfig

logger = logging.getLogger("agentkit.chat.wecom")

_OVERLAP_SECONDS = 2
_CLOCK_BUFFER_SECONDS = 60
_MIN_FALLBACK_WINDOW_SECONDS = 60
_SEEN_CAP = 512
_WS_DEDUP_WINDOW_SECONDS = 30
_MEDIA_WS_DEDUP_WINDOW_SECONDS = 3
_WS_RETAIN_SECONDS = 180

_DedupEntry = tuple[int, str, str]


def _norm_text(text: str) -> str:
    return "".join(text.split())


def _entries_match(ts: int, msg_type: str, norm_text: str, entry: _DedupEntry) -> bool:
    other_ts, other_type, other_norm = entry
    if other_type != msg_type:
        return False
    delta = abs(ts - other_ts)
    if msg_type == "text":
        return (
            delta <= _WS_DEDUP_WINDOW_SECONDS
            and bool(norm_text)
            and other_norm == norm_text
        )
    if msg_type == "mixed" and other_norm and norm_text:
        return delta <= _WS_DEDUP_WINDOW_SECONDS and other_norm == norm_text
    return delta <= _MEDIA_WS_DEDUP_WINDOW_SECONDS


def _consume_match(
    entries: list[_DedupEntry], ts: int, msg_type: str, text: str
) -> bool:
    norm = _norm_text(text)
    best_idx = -1
    best_delta = _WS_DEDUP_WINDOW_SECONDS + 1
    for idx, entry in enumerate(entries):
        if _entries_match(ts, msg_type, norm, entry):
            delta = abs(ts - entry[0])
            if delta < best_delta:
                best_idx = idx
                best_delta = delta
    if best_idx >= 0:
        entries.pop(best_idx)
        return True
    return False


def _match_recent_ws(
    candidates: list[HistoryMessage], recent_ws: list[_DedupEntry]
) -> set[int]:
    pairs: list[tuple[int, int, int]] = []
    for msg_idx, msg in enumerate(candidates):
        norm = _norm_text(msg.text)
        for ws_idx, entry in enumerate(recent_ws):
            if _entries_match(msg.ts, msg.msg_type, norm, entry):
                pairs.append((abs(msg.ts - entry[0]), msg_idx, ws_idx))
    pairs.sort()
    matched_msgs: set[int] = set()
    consumed_ws: set[int] = set()
    for _, msg_idx, ws_idx in pairs:
        if msg_idx in matched_msgs or ws_idx in consumed_ws:
            continue
        matched_msgs.add(msg_idx)
        consumed_ws.add(ws_idx)
    if consumed_ws:
        recent_ws[:] = [
            entry for idx, entry in enumerate(recent_ws) if idx not in consumed_ws
        ]
    return matched_msgs


@dataclass(slots=True)
class _GroupState:
    cursor_ts: int | None = None
    seen_fps: BoundedDict[str, bool] = field(
        default_factory=lambda: BoundedDict(_SEEN_CAP)
    )
    active_since: float | None = None
    active_since_wall: int | None = None
    next_poll_at: float | None = None
    recent_ws: list[_DedupEntry] = field(default_factory=list)
    recent_history: list[_DedupEntry] = field(default_factory=list)


class WeComHistoryTracker:
    """Tracks per-group history cursors, WS deduplication, and two-stage active windows."""

    def __init__(
        self,
        *,
        client: WeComMsgMcpClient,
        state_path: Path,
        config: WeComHistoryPollConfig,
        wall_clock: Callable[[], float] = time.time,
        mono_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._state_path = state_path
        self._config = config
        self._wall = wall_clock
        self._mono = mono_clock
        self._cond = threading.Condition()
        self._groups: dict[str, _GroupState] = {}
        self._load_state()

    @property
    def client(self) -> WeComMsgMcpClient:
        """Underlying WeCom Message MCP client."""
        return self._client

    @property
    def polling_enabled(self) -> bool:
        """Return whether the active-window poller has a positive total window."""
        return (self._config.fast_window + self._config.slow_window) > 0

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring corrupt WeCom history state: %s", exc)
            return
        groups = raw.get("groups") if isinstance(raw, dict) else None
        if not isinstance(groups, dict):
            return
        for chat_id, entry in groups.items():
            if not isinstance(chat_id, str) or not isinstance(entry, dict):
                continue
            state = self._group_locked(chat_id)
            ts = entry.get("cursor_ts")
            if isinstance(ts, int) and not isinstance(ts, bool):
                state.cursor_ts = ts
            fps = entry.get("seen_fps")
            if isinstance(fps, list):
                for fp in fps[-_SEEN_CAP:]:
                    if isinstance(fp, str):
                        state.seen_fps[fp] = True

    def _save_state_locked(self) -> None:
        payload = {
            "groups": {
                chat_id: {
                    "cursor_ts": state.cursor_ts,
                    "seen_fps": list(state.seen_fps),
                }
                for chat_id, state in self._groups.items()
                if state.cursor_ts is not None or state.seen_fps
            }
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def _group_locked(self, chat_id: str) -> _GroupState:
        state = self._groups.get(chat_id)
        if state is None:
            state = _GroupState()
            self._groups[chat_id] = state
        return state

    def record_ws_group_message(
        self, chat_id: str, msgtype: str, text: str, ts: int
    ) -> None:
        """Record a WebSocket group message at arrival so history queries skip duplicating it."""
        now = int(self._wall())
        norm = _norm_text(text)
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            state.recent_ws.append((ts, msgtype, norm))

    def consume_recent_history_match(
        self, chat_id: str, msgtype: str, text: str, ts: int
    ) -> bool:
        """Return True if a WS callback matches a message already ingested via polling."""
        now = int(self._wall())
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_history = [
                item for item in state.recent_history if item[0] >= cutoff
            ]
            matched = _consume_match(state.recent_history, ts, msgtype, text)
            if matched:
                _consume_match(state.recent_ws, ts, msgtype, text)
            return matched

    def touch_active(self, chat_id: str, *, wall_ts: int | None = None) -> None:
        """Start or reset the two-stage active polling window for `chat_id`."""
        if not self.polling_enabled:
            return
        now_mono = self._mono()
        now_wall = int(self._wall()) if wall_ts is None else wall_ts
        first_interval = (
            self._config.fast_interval
            if self._config.fast_window > 0
            else self._config.slow_interval
        )
        total_window = self._config.fast_window + self._config.slow_window
        with self._cond:
            state = self._group_locked(chat_id)
            if (
                state.active_since is None
                or now_mono - state.active_since >= total_window
            ):
                state.active_since_wall = now_wall
            state.active_since = now_mono
            state.next_poll_at = now_mono + first_interval
            self._cond.notify_all()

    def active_since_wall(self, chat_id: str) -> int | None:
        """Return the wall-clock start of the active window for `chat_id`, if any."""
        with self._cond:
            state = self._groups.get(chat_id)
            return None if state is None else state.active_since_wall

    def notify(self) -> None:
        """Wake a sleeping poll waiter during adapter shutdown."""
        with self._cond:
            self._cond.notify_all()

    def wait_for_due_group(self, stopped: threading.Event) -> str | None:
        """Block until an active group is due for polling or `stopped` is set."""
        total_window = self._config.fast_window + self._config.slow_window
        with self._cond:
            while not stopped.is_set():
                now = self._mono()
                due_chat: str | None = None
                due_at: float | None = None
                earliest: float | None = None
                for chat_id, state in self._groups.items():
                    if state.active_since is None or state.next_poll_at is None:
                        continue
                    if now - state.active_since >= total_window:
                        state.active_since = None
                        state.active_since_wall = None
                        state.next_poll_at = None
                        continue
                    if state.next_poll_at <= now:
                        if due_at is None or state.next_poll_at < due_at:
                            due_chat = chat_id
                            due_at = state.next_poll_at
                    elif earliest is None or state.next_poll_at < earliest:
                        earliest = state.next_poll_at
                if due_chat is not None:
                    state = self._groups[due_chat]
                    assert state.active_since is not None
                    elapsed = now - state.active_since
                    interval = (
                        self._config.fast_interval
                        if elapsed < self._config.fast_window
                        else self._config.slow_interval
                    )
                    next_at = now + interval
                    if next_at - state.active_since >= total_window:
                        state.active_since = None
                        state.active_since_wall = None
                        state.next_poll_at = None
                    else:
                        state.next_poll_at = next_at
                    return due_chat
                timeout = None if earliest is None else max(0.0, earliest - now)
                self._cond.wait(timeout=timeout)
        return None

    def _list_bounded(
        self, chat_id: str, begin_ts: int, end_ts: int
    ) -> list[HistoryMessage]:
        cur_begin = begin_ts
        while True:
            try:
                return self._client.list_messages(chat_id, cur_begin, end_ts)
            except HistoryPageLimitError:
                span = end_ts - cur_begin
                if span <= _MIN_FALLBACK_WINDOW_SECONDS:
                    raise
                cur_begin = end_ts - max(_MIN_FALLBACK_WINDOW_SECONDS, span // 2)
                logger.warning(
                    "WeCom history for %s exceeded page limit; narrowing lookback window to %ds",
                    chat_id,
                    end_ts - cur_begin,
                )

    def fetch_new(
        self,
        chat_id: str,
        *,
        allowed_user_ids: Collection[str] | None = None,
    ) -> tuple[list[HistoryMessage], int | None]:
        """Pull unseen messages since the persisted cursor without advancing it yet."""
        now = int(self._wall())
        end_ts = now + _CLOCK_BUFFER_SECONDS
        lookback_floor = max(0, end_ts - self._config.lookback_days * 86400)
        with self._cond:
            state = self._group_locked(chat_id)
            had_cursor = state.cursor_ts is not None
            begin_ts = (
                max(lookback_floor, state.cursor_ts - _OVERLAP_SECONDS)
                if state.cursor_ts is not None
                else lookback_floor
            )
        fetched = self._list_bounded(chat_id, begin_ts, end_ts)
        fresh: list[HistoryMessage] = []
        max_ts: int | None = None
        with self._cond:
            state = self._group_locked(chat_id)
            unseen: list[HistoryMessage] = []
            for msg in fetched:
                if max_ts is None or msg.ts > max_ts:
                    max_ts = msg.ts
                fp = msg.fingerprint()
                if fp in state.seen_fps:
                    continue
                if allowed_user_ids is not None and msg.userid not in allowed_user_ids:
                    state.seen_fps[fp] = True
                    continue
                unseen.append(msg)
            matched_idxs = _match_recent_ws(unseen, state.recent_ws)
            for idx, msg in enumerate(unseen):
                if idx in matched_idxs:
                    state.seen_fps[msg.fingerprint()] = True
                else:
                    fresh.append(msg)
        next_cursor = (
            max_ts
            if max_ts is not None
            else (None if had_cursor else max(0, now - _OVERLAP_SECONDS))
        )
        return fresh, next_cursor

    def mark_delivered(self, chat_id: str, msg: HistoryMessage) -> None:
        """Record `msg` after ingestion for dedup and attachment skipping."""
        now = int(self._wall())
        with self._cond:
            state = self._group_locked(chat_id)
            state.seen_fps[msg.fingerprint()] = True
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_history = [
                item for item in state.recent_history if item[0] >= cutoff
            ]
            state.recent_history.append((msg.ts, msg.msg_type, _norm_text(msg.text)))

    def advance_cursor(self, chat_id: str, cursor_ts: int | None) -> None:
        """Persist `cursor_ts` and `seen_fps` after a fetched batch has been delivered."""
        now = int(self._wall())
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            state.recent_history = [
                item for item in state.recent_history if item[0] >= cutoff
            ]
            if cursor_ts is not None:
                state.cursor_ts = (
                    cursor_ts
                    if state.cursor_ts is None
                    else max(state.cursor_ts, cursor_ts)
                )
            if state.cursor_ts is not None or state.seen_fps:
                try:
                    self._save_state_locked()
                except OSError as exc:
                    logger.warning("Failed to persist WeCom history state: %s", exc)
