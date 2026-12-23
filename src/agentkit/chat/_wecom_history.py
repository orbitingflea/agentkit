"""WeCom group history cursor persistence, WS deduplication, and active-window scheduler."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._wecom_mcp import HistoryMessage, WeComMsgMcpClient
from agentkit.chat._wecom_wire import WeComHistoryPollConfig

logger = logging.getLogger("agentkit.chat.wecom")

_OVERLAP_SECONDS = 2
_CLOCK_BUFFER_SECONDS = 60
_SEEN_CAP = 512
_WS_DEDUP_WINDOW_SECONDS = 30
_WS_RETAIN_SECONDS = 180


def _norm_text(text: str) -> str:
    return "".join(text.split())


@dataclass(slots=True)
class _GroupState:
    cursor_ts: int | None = None
    seen_fps: BoundedDict[str, bool] = field(
        default_factory=lambda: BoundedDict(_SEEN_CAP)
    )
    active_since: float | None = None
    next_poll_at: float | None = None
    recent_ws: list[tuple[int, str, str, str]] = field(default_factory=list)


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
        self._load_cursors()

    @property
    def client(self) -> WeComMsgMcpClient:
        """Underlying WeCom Message MCP client."""
        return self._client

    @property
    def polling_enabled(self) -> bool:
        """Return whether the active-window poller has a positive total window."""
        return (self._config.fast_window + self._config.slow_window) > 0

    def _load_cursors(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring corrupt WeCom history state: %s", exc)
            return
        cursors = raw.get("cursors") if isinstance(raw, dict) else None
        if not isinstance(cursors, dict):
            return
        for chat_id, ts in cursors.items():
            if (
                isinstance(chat_id, str)
                and isinstance(ts, int)
                and not isinstance(ts, bool)
            ):
                self._groups[chat_id] = _GroupState(cursor_ts=ts)

    def _save_cursors_locked(self) -> None:
        payload = {
            "cursors": {
                chat_id: state.cursor_ts
                for chat_id, state in self._groups.items()
                if state.cursor_ts is not None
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
        self, chat_id: str, userid: str, msgtype: str, text: str, ts: int
    ) -> None:
        """Record a WebSocket group message at arrival so history queries skip duplicating it."""
        now = int(self._wall())
        norm = _norm_text(text)
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            state.recent_ws.append((ts, userid, msgtype, norm))

    def touch_active(self, chat_id: str) -> None:
        """Start or reset the two-stage active polling window for `chat_id`."""
        if not self.polling_enabled:
            return
        now = self._mono()
        first_interval = (
            self._config.fast_interval
            if self._config.fast_window > 0
            else self._config.slow_interval
        )
        with self._cond:
            state = self._group_locked(chat_id)
            state.active_since = now
            state.next_poll_at = now + first_interval
            self._cond.notify_all()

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
                        state.next_poll_at = None
                    else:
                        state.next_poll_at = next_at
                    return due_chat
                timeout = None if earliest is None else max(0.0, earliest - now)
                self._cond.wait(timeout=timeout)
        return None

    def fetch_new(self, chat_id: str) -> tuple[list[HistoryMessage], int | None]:
        """Pull unseen messages since the persisted cursor without advancing it yet."""
        now = int(self._wall())
        lookback_floor = max(0, now - self._config.lookback_days * 86400)
        with self._cond:
            state = self._group_locked(chat_id)
            had_cursor = state.cursor_ts is not None
            begin_ts = (
                max(lookback_floor, state.cursor_ts - _OVERLAP_SECONDS)
                if state.cursor_ts is not None
                else lookback_floor
            )
        fetched = self._client.list_messages(
            chat_id, begin_ts, now + _CLOCK_BUFFER_SECONDS
        )
        with self._cond:
            state = self._group_locked(chat_id)
            seen = set(state.seen_fps)
            recent_ws = list(state.recent_ws)
        fresh: list[HistoryMessage] = []
        max_ts: int | None = None
        for msg in fetched:
            if max_ts is None or msg.ts > max_ts:
                max_ts = msg.ts
            fp = msg.fingerprint()
            if fp in seen:
                continue
            seen.add(fp)
            if self._consume_matching_ws(msg, recent_ws):
                with self._cond:
                    self._group_locked(chat_id).seen_fps[fp] = True
                continue
            fresh.append(msg)
        next_cursor = (
            max_ts
            if max_ts is not None
            else (None if had_cursor else max(0, now - _OVERLAP_SECONDS))
        )
        return fresh, next_cursor

    def mark_delivered(self, chat_id: str, msg: HistoryMessage) -> None:
        """Cache `msg` in memory after ingestion to avoid re-downloading attachments."""
        with self._cond:
            self._group_locked(chat_id).seen_fps[msg.fingerprint()] = True

    def advance_cursor(self, chat_id: str, cursor_ts: int | None) -> None:
        """Persist `cursor_ts` after a fetched batch has been delivered."""
        now = int(self._wall())
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            if cursor_ts is None:
                return
            updated = (
                cursor_ts
                if state.cursor_ts is None
                else max(state.cursor_ts, cursor_ts)
            )
            if updated != state.cursor_ts:
                state.cursor_ts = updated
                self._save_cursors_locked()

    @staticmethod
    def _consume_matching_ws(
        msg: HistoryMessage, recent_ws: list[tuple[int, str, str, str]]
    ) -> bool:
        norm = _norm_text(msg.text)
        for idx, (ws_ts, ws_user, ws_type, ws_norm) in enumerate(recent_ws):
            if ws_user != msg.userid or abs(msg.ts - ws_ts) > _WS_DEDUP_WINDOW_SECONDS:
                continue
            if msg.msg_type == "text":
                matched = ws_type == "text" and bool(norm) and ws_norm == norm
            elif msg.msg_type == "mixed":
                matched = ws_type == "mixed" and (
                    ws_norm == norm if (ws_norm and norm) else True
                )
            else:
                matched = ws_type == msg.msg_type
            if matched:
                recent_ws.pop(idx)
                return True
        return False
