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

from agentkit.chat._wecom_mcp import HistoryMessage, WeComMsgMcpClient
from agentkit.chat._wecom_wire import WeComHistoryPollConfig

logger = logging.getLogger("agentkit.chat.wecom")

_OVERLAP_SECONDS = 2
_CLOCK_BUFFER_SECONDS = 60
_MAX_SEEN_FPS = 512
_WS_DEDUP_WINDOW_SECONDS = 30
_WS_RETAIN_SECONDS = 180


def _norm_text(text: str) -> str:
    return "".join(text.split())


@dataclass(slots=True)
class _GroupState:
    cursor_ts: int | None = None
    seen_fps: list[str] = field(default_factory=list)
    active_since: float | None = None
    next_poll_at: float | None = None
    recent_ws: list[tuple[int, str, str]] = field(default_factory=list)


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
            cursor_ts = entry.get("cursor_ts")
            fps = entry.get("seen_fps")
            self._groups[chat_id] = _GroupState(
                cursor_ts=cursor_ts if isinstance(cursor_ts, int) else None,
                seen_fps=(
                    [x for x in fps if isinstance(x, str)][-_MAX_SEEN_FPS:]
                    if isinstance(fps, list)
                    else []
                ),
            )

    def _save_state_locked(self) -> None:
        payload = {
            "groups": {
                chat_id: {
                    "cursor_ts": state.cursor_ts,
                    "seen_fps": state.seen_fps[-_MAX_SEEN_FPS:],
                }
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
        self, chat_id: str, userid: str, text: str, ts: int
    ) -> None:
        """Record a WebSocket `@` message so history queries skip duplicating it."""
        now = int(self._wall())
        norm = _norm_text(text)
        with self._cond:
            state = self._group_locked(chat_id)
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            state.recent_ws.append((ts, userid, norm))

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
        """Wake a sleeping poll waiter (used during adapter shutdown)."""
        with self._cond:
            self._cond.notify_all()

    def wait_for_due_group(self, stopped: threading.Event) -> str | None:
        """Block until an active group is due for polling or `stopped` is set."""
        total_window = self._config.fast_window + self._config.slow_window
        with self._cond:
            while not stopped.is_set():
                now = self._mono()
                due_chat: str | None = None
                earliest: float | None = None
                for chat_id, state in self._groups.items():
                    if state.active_since is None or state.next_poll_at is None:
                        continue
                    elapsed = now - state.active_since
                    if elapsed >= total_window:
                        state.active_since = None
                        state.next_poll_at = None
                        continue
                    if state.next_poll_at <= now:
                        due_chat = chat_id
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
                        break
                    if earliest is None or state.next_poll_at < earliest:
                        earliest = state.next_poll_at
                if due_chat is not None:
                    return due_chat
                timeout = None if earliest is None else max(0.0, earliest - now)
                self._cond.wait(timeout=timeout)
        return None

    def fetch_new(self, chat_id: str) -> list[HistoryMessage]:
        """Pull unseen messages for `chat_id` since the persisted cursor and advance it."""
        now = int(self._wall())
        with self._cond:
            state = self._group_locked(chat_id)
            if state.cursor_ts is not None:
                begin_ts = max(0, state.cursor_ts - _OVERLAP_SECONDS)
            else:
                begin_ts = max(0, now - self._config.lookback_days * 86400)
            seen_set = set(state.seen_fps)
            recent_ws = list(state.recent_ws)
        end_ts = now + _CLOCK_BUFFER_SECONDS
        fetched = self._client.list_messages(chat_id, begin_ts, end_ts)
        fresh: list[HistoryMessage] = []
        new_fps: list[str] = []
        max_ts: int | None = None
        for msg in fetched:
            if max_ts is None or msg.ts > max_ts:
                max_ts = msg.ts
            fp = msg.fingerprint()
            if fp in seen_set:
                continue
            seen_set.add(fp)
            new_fps.append(fp)
            if self._matches_recent_ws(msg, recent_ws):
                continue
            fresh.append(msg)
        with self._cond:
            state = self._group_locked(chat_id)
            if max_ts is not None:
                state.cursor_ts = (
                    max_ts if state.cursor_ts is None else max(state.cursor_ts, max_ts)
                )
            elif state.cursor_ts is None:
                state.cursor_ts = max(0, now - _OVERLAP_SECONDS)
            if new_fps:
                state.seen_fps = (state.seen_fps + new_fps)[-_MAX_SEEN_FPS:]
            cutoff = now - _WS_RETAIN_SECONDS
            state.recent_ws = [item for item in state.recent_ws if item[0] >= cutoff]
            self._save_state_locked()
        return fresh

    @staticmethod
    def _matches_recent_ws(
        msg: HistoryMessage, recent_ws: list[tuple[int, str, str]]
    ) -> bool:
        if msg.msg_type != "text" or not msg.text:
            return False
        norm = _norm_text(msg.text)
        for ws_ts, ws_user, ws_norm in recent_ws:
            if (
                ws_user == msg.userid
                and ws_norm == norm
                and abs(msg.ts - ws_ts) <= _WS_DEDUP_WINDOW_SECONDS
            ):
                return True
        return False
