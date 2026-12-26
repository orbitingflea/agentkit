"""Single-thread best-effort Zulip typing heartbeat with follow-mode suppression."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Generator
from typing import Literal

from agentkit.chat._zulip_events import RealmState
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient, ZulipTransportError
from agentkit.chat._zulip_wire import topic_fold

logger = logging.getLogger("agentkit.chat.zulip")

_Slot = tuple[int, str]
_Mode = Literal["suppressed", "allowed"]
_POST_SEND_RESUME_DELAY = 3.0

__all__ = ["TypingManager"]


class TypingManager:
    """Single-thread best-effort Zulip typing heartbeat with follow-mode suppression."""

    def __init__(self, client: ZulipClient, state: RealmState) -> None:
        self._client = client
        self._state = state
        self._cond = threading.Condition()
        self._busy: dict[_Slot, str] = {}
        self._active: dict[_Slot, tuple[str, float, bool]] = {}
        self._stops: list[tuple[int, str]] = []
        self._mode: dict[_Slot, _Mode] = {}
        self._closed = False
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None and not self._closed:
            t = threading.Thread(
                target=self._run, name="agentkit-chat-zulip-typing", daemon=True
            )
            self._thread = t
            t.start()

    def _activate_locked(self, slot: _Slot, topic: str, *, due_at: float = 0.0) -> None:
        cur = self._active.get(slot)
        if cur is None or (due_at == 0.0 and not cur[2]):
            self._active[slot] = (topic, due_at, False)
            self._ensure_thread_locked()
            self._cond.notify_all()
        else:
            self._active[slot] = (topic, cur[1], cur[2])

    def suppress(self, stream_id: int, topic: str) -> None:
        slot = (stream_id, topic_fold(topic))
        with self._cond:
            if (
                not self._closed
                and slot not in self._busy
                and self._mode.get(slot) != "allowed"
            ):
                self._mode[slot] = "suppressed"

    def allow(self, stream_id: int, topic: str) -> None:
        slot = (stream_id, topic_fold(topic))
        with self._cond:
            if self._closed:
                return
            self._mode[slot] = "allowed"
            if slot in self._busy:
                self._busy[slot] = topic
                self._activate_locked(slot, topic)

    def set_busy(self, stream_id: int, topic: str, busy: bool) -> None:
        slot = (stream_id, topic_fold(topic))
        with self._cond:
            if self._closed:
                return
            if busy:
                self._busy[slot] = topic
                if self._mode.get(slot) == "suppressed":
                    return
                self._activate_locked(slot, topic)
            else:
                self._busy.pop(slot, None)
                self._mode.pop(slot, None)
                prev = self._active.pop(slot, None)
                if prev is not None and prev[2]:
                    self._stops.append((stream_id, prev[0]))
                    self._ensure_thread_locked()
                    self._cond.notify_all()

    @contextlib.contextmanager
    def pause_for_send(self, stream_id: int, topic: str) -> Generator[None]:
        """Stop typing for an outbound send and schedule resume only after it finishes."""
        slot = (stream_id, topic_fold(topic))
        stop_topic: str | None = None
        with self._cond:
            prev = self._active.pop(slot, None)
            if prev is not None and prev[2]:
                stop_topic = prev[0]
        if stop_topic is not None:
            self._send_typing(stream_id, stop_topic, "stop")
        try:
            yield
        finally:
            delay = min(
                _POST_SEND_RESUME_DELAY,
                max(1.0, self._state.typing_started_wait_ms / 1000.0),
            )
            with self._cond:
                if (
                    not self._closed
                    and slot in self._busy
                    and self._mode.get(slot) != "suppressed"
                    and slot not in self._active
                ):
                    self._activate_locked(
                        slot, self._busy[slot], due_at=time.monotonic() + delay
                    )

    def rename(self, stream_id: int, old_topic: str, new_topic: str) -> None:
        old_slot = (stream_id, topic_fold(old_topic))
        new_slot = (stream_id, topic_fold(new_topic))
        if old_slot == new_slot:
            with self._cond:
                if old_slot in self._busy:
                    self._busy[old_slot] = new_topic
                if prev := self._active.get(old_slot):
                    self._active[old_slot] = (new_topic, prev[1], prev[2])
            return
        with self._cond:
            if (mode := self._mode.pop(old_slot, None)) is not None:
                self._mode[new_slot] = mode
            if old_slot in self._busy:
                self._busy.pop(old_slot)
                self._busy[new_slot] = new_topic
            prev = self._active.pop(old_slot, None)
            if prev is not None:
                if prev[2]:
                    self._stops.append((stream_id, prev[0]))
                self._active[new_slot] = (
                    new_topic,
                    0.0 if prev[2] else prev[1],
                    False,
                )
                self._ensure_thread_locked()
                self._cond.notify_all()
            elif (
                not self._closed
                and new_slot in self._busy
                and self._mode.get(new_slot) != "suppressed"
            ):
                self._activate_locked(new_slot, new_topic)

    def close(self, *, wait: bool = True) -> None:
        with self._cond:
            if not self._closed:
                self._closed = True
                for (sid, _), (topic, _, started) in self._active.items():
                    if started:
                        self._stops.append((sid, topic))
                self._busy.clear()
                self._active.clear()
                self._mode.clear()
                self._cond.notify_all()
            thread = self._thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
            with self._cond:
                if self._thread is thread:
                    self._thread = None

    def _send_typing(self, stream_id: int, topic: str, op: str) -> None:
        try:
            self._client.set_typing(
                stream_id, topic, "start" if op == "start" else "stop", timeout=5.0
            )
        except (ZulipApiError, ZulipTransportError):
            logger.debug(
                "Zulip typing %s failed for stream=%s topic=%r",
                op,
                stream_id,
                topic,
                exc_info=True,
            )

    def _run(self) -> None:
        while True:
            stops: list[tuple[int, str]] = []
            due: list[tuple[int, str, str]] = []
            with self._cond:
                while True:
                    if self._stops:
                        stops = self._stops[:]
                        self._stops.clear()
                        break
                    if self._closed:
                        return
                    now = time.monotonic()
                    next_wake: float | None = None
                    for (sid, fold), (topic, due_at, _) in self._active.items():
                        if due_at <= now:
                            due.append((sid, fold, topic))
                        elif next_wake is None or due_at < next_wake:
                            next_wake = due_at
                    if due:
                        interval = max(1.0, self._state.typing_started_wait_ms / 1000.0)
                        for sid, fold, topic in due:
                            self._active[(sid, fold)] = (topic, now + interval, True)
                        break
                    if next_wake is None:
                        self._cond.wait()
                    else:
                        self._cond.wait(timeout=max(0.01, next_wake - now))
            for sid, topic in stops:
                self._send_typing(sid, topic, "stop")
            for sid, _, topic in due:
                self._send_typing(sid, topic, "start")
