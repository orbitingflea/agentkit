"""Joins T3 Code voice calls as their listener, and types what the agents say."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self

from agentkit.chat import _t3_client as tc
from agentkit.chat._router import Router
from agentkit.chat._t3_runtime import T3Runtime
from agentkit.chat._types import DeliveryUnknown, PartialDelivery, PostConflict
from agentkit.chat._validate import check_seconds, require_str

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

_SUBSCRIBE = "fork.spokenCall.subscribe"
_REPORT = "fork.spokenCall.reportPlayback"
_JOIN_TIMEOUT = 10.0
logger = logging.getLogger("agentkit.chat.t3code")


def _count_delivered_sentences(sentences: Sequence[object], delivered_text: str) -> int:
    delivered = " ".join(delivered_text.split())
    pos = 0
    count = 0
    for item in sentences:
        if not isinstance(item, str):
            break
        sentence = " ".join(item.split())
        if not sentence:
            count += 1
            continue
        while pos < len(delivered) and delivered[pos] == " ":
            pos += 1
        if not delivered.startswith(sentence, pos):
            break
        pos += len(sentence)
        count += 1
    return count


class T3Voice:
    """Lets the agents of a T3 thread speak in its chat thread, one at a time.

    T3 Code can put a fast agent next to the agent of a thread. It decides which of
    them may speak, and sends only that text to the one listener of the thread. This
    class is that listener, so all that either agent says passes the same check.
    """

    def __init__(
        self,
        router: Router,
        runtime: T3Runtime,
        *,
        prompt: str,
        reconnect_delays: Sequence[float] = (1.0, 3.0, 5.0, 15.0),
        idle_seconds: float = 3600.0,
    ) -> None:
        """`prompt` tells an agent how to speak; an unused call ends after `idle_seconds`."""
        self.prompt = require_str(prompt, "prompt")
        self.router, self.client = router, runtime.client
        self.reconnect_delays = tuple(
            check_seconds(delay, "reconnect_delays", allow_zero=True)
            for delay in reconnect_delays
        )
        if not self.reconnect_delays:
            raise ValueError("reconnect_delays must not be empty")
        self.idle_seconds = check_seconds(idle_seconds, "idle_seconds")
        self._runtime = runtime
        self._lock = threading.Lock()
        self._calls: dict[str, _Call] = {}
        self._all_calls: set[_Call] = set()
        self._closed = False
        runtime.attach_voice(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def target(self, session_id: str) -> str | None:
        """Return the single chat thread followed by `session_id`, or None."""
        subs = self.router.subscriptions_for(session_id)
        return subs[0].thread_id if len(subs) == 1 else None

    def join(
        self, session_id: str, expected_thread_id: str | None = None
    ) -> str | None:
        """Listen to the T3 thread, and return the chat thread its agents can speak in.

        Pass that thread to `begin_dispatch` before dispatching a message for that chat.
        """
        chat_thread_id = self.target(session_id)
        if chat_thread_id is None or (
            expected_thread_id is not None and chat_thread_id != expected_thread_id
        ):
            return None  # Speech names no chat thread, so there must be only one.
        while True:
            replaced: _Call | None = None
            with self._lock:
                if self._closed:
                    return None
                call = self._calls.get(session_id)
                if call is not None and call.chat_thread_id != chat_thread_id:
                    del self._calls[session_id]
                    replaced = call
                elif call is None or not call.renew():
                    call = _Call(self, session_id, chat_thread_id)
                    self._calls[session_id] = call
                    self._all_calls.add(call)
                    break
                else:
                    break
            replaced.stop()
        return chat_thread_id if call.wait_joined() else None

    def begin_dispatch(
        self, session_id: str, chat_thread_id: str
    ) -> Callable[[bool], None] | None:
        """Allow speech during a dispatch for `(session_id, chat_thread_id)`.

        Returns a callback `finish(accepted)` when the call is active, or None.
        """
        if self.target(session_id) != chat_thread_id:
            return None
        with self._lock:
            if self._closed:
                return None
            call = self._calls.get(session_id)
        if (
            call is None
            or call.chat_thread_id != chat_thread_id
            or not call.begin_dispatch()
        ):
            return None
        done = False

        def finish(accepted: bool) -> None:
            nonlocal done
            if done:
                return
            done = True
            call.finish_dispatch(accepted=accepted)

        return finish

    def is_active(self, session_id: str, chat_thread_id: str) -> bool:
        """Return whether the call for `(session_id, chat_thread_id)` is still active."""
        if self.target(session_id) != chat_thread_id:
            return False
        with self._lock:
            if self._closed:
                return False
            call = self._calls.get(session_id)
        return (
            call is not None
            and call.chat_thread_id == chat_thread_id
            and call.is_active()
        )

    def forget(self, call: _Call) -> None:
        with self._lock:
            if self._calls.get(call.session_id) is call:
                del self._calls[call.session_id]
            self._all_calls.discard(call)

    def close(self) -> None:
        self._runtime.detach_voice(self)
        with self._lock:
            self._closed = True
            calls = list(self._all_calls)
        for call in calls:
            call.stop()
        for call in calls:
            call.thread.join()


class _Call:
    """The call of one T3 thread for one chat destination, on its own background thread."""

    def __init__(self, voice: T3Voice, session_id: str, chat_thread_id: str) -> None:
        self.session_id = session_id
        self.chat_thread_id = chat_thread_id
        self._client_id = f"agentkit-{uuid.uuid4()}"
        self._voice = voice
        self._lock = threading.Lock()
        self._settled, self._stop = threading.Event(), threading.Event()
        self._joined = self._ended = self._armed = False
        self._in_flight = 0
        self._failures = 0
        now = time.monotonic()
        self._used = now
        self._first_deadline = now + _JOIN_TIMEOUT
        self._ws: ClientConnection | None = None
        self.thread = threading.Thread(
            target=self._run, name="agentkit-chat-t3-voice", daemon=True
        )
        self.thread.start()

    def renew(self) -> bool:
        """Keep the call for another idle time, or return False if it has ended."""
        with self._lock:
            self._used = time.monotonic()
            return not self._ended

    def is_active(self) -> bool:
        with self._lock:
            return self._joined and not self._ended and not self._stop.is_set()

    def begin_dispatch(self) -> bool:
        with self._lock:
            if not self._joined or self._ended or self._stop.is_set():
                return False
            self._used = time.monotonic()
            self._in_flight += 1
            return True

    def finish_dispatch(self, *, accepted: bool) -> None:
        with self._lock:
            if accepted:
                self._armed = True
            self._in_flight = max(0, self._in_flight - 1)

    def wait_joined(self) -> bool:
        self._settled.wait(_JOIN_TIMEOUT)
        with self._lock:
            if self._joined and not self._ended:
                self._used = time.monotonic()
                return True
            return False

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            ws = self._ws
        if ws is not None:
            ws.close()

    def _idle_time_left(self) -> float:
        with self._lock:
            return max(0.0, self._used + self._voice.idle_seconds - time.monotonic())

    def _end_if_idle(self) -> bool:
        with self._lock:
            idle = time.monotonic() - self._used >= self._voice.idle_seconds
            self._ended = self._ended or idle
            return self._ended

    def _run(self) -> None:
        from websockets.exceptions import WebSocketException

        delays, delay = self._voice.reconnect_delays, 0.0
        first_attempt = True
        try:
            while (
                not self._stop.wait(delay)
                and not self._voice.client.closed
                and not self._end_if_idle()
            ):
                try:
                    self._listen(first_attempt)
                    return
                except (OSError, tc._TransientT3Error, WebSocketException) as exc:
                    first_attempt = False
                    delay = delays[min(self._failures, len(delays) - 1)]
                    self._failures += 1
                    if not self._stop.is_set() and not self._voice.client.closed:
                        logger.warning(
                            "Voice call of T3 thread %s lost; joining again in %.1fs: %s",
                            self.session_id,
                            delay,
                            tc._ws_error_detail(exc)[0],
                        )
                    with self._lock:
                        # Only the first try after a loss is worth waiting for.
                        was_joined, self._joined = self._joined, False
                        if was_joined:
                            self._settled.clear()
                        else:
                            self._settled.set()
        except RuntimeError as exc:
            if not self._voice.client.closed:
                logger.info("No voice call for T3 thread %s: %s", self.session_id, exc)
        except Exception:
            logger.exception("Voice call of T3 thread %s failed", self.session_id)
        finally:
            with self._lock:
                self._ended = True
            self._settled.set()
            self._voice.forget(self)

    def _listen(self, first_attempt: bool) -> None:
        """Type what the agents say until T3 ends the call or nobody uses it."""
        now = time.monotonic()
        if first_attempt:
            join_deadline = self._first_deadline
        else:
            idle_left = self._idle_time_left()
            if idle_left <= 0:
                self._end_if_idle()
                return
            join_deadline = now + min(_JOIN_TIMEOUT, idle_left)
        if join_deadline <= now:
            self._settled.set()
            raise tc._TransientT3Error("T3 voice call timed out waiting for ready")
        connect_deadline = min(join_deadline, now + self._voice.client.timeout)
        ws = self._voice.client.connect(connect_deadline)
        with self._lock:
            self._ws = ws
            stopped = self._stop.is_set() or self._voice.client.closed
        if stopped:
            ws.close()
            return
        who = {"threadId": self.session_id, "clientId": self._client_id}
        ready = False

        def wait_time() -> float:
            if ready:
                return self._idle_time_left()
            return max(0.0, join_deadline - time.monotonic())

        try:
            with ws:
                for frame in tc.stream(ws, _SUBSCRIBE, who, wait_time):
                    if self._stop.is_set():
                        return
                    if frame is None:
                        if not ready:
                            if not first_attempt and self._end_if_idle():
                                return
                            if time.monotonic() >= join_deadline:
                                self._settled.set()
                                raise tc._TransientT3Error(
                                    "T3 voice call timed out waiting for ready"
                                )
                            continue
                        if self._end_if_idle():
                            return
                        continue
                    for event in frame[1]:
                        if self._stop.is_set():
                            return
                        match event:
                            case {"type": "ready"}:
                                ready = True
                                self._failures = 0
                                with self._lock:
                                    self._joined = True
                                    if first_attempt:
                                        self._used = time.monotonic()
                                self._settled.set()
                            case {
                                "type": "play",
                                "utteranceId": str() as utterance_id,
                                "text": str() as text,
                                "sentences": list() as sentences,
                            }:
                                outcome = self._type(text, sentences)
                                self._report(
                                    {**who, "utteranceId": utterance_id, **outcome}
                                )
                    if not ready and time.monotonic() >= join_deadline:
                        self._settled.set()
                        raise tc._TransientT3Error(
                            "T3 voice call timed out waiting for ready"
                        )
        finally:
            with self._lock:
                if self._ws is ws:
                    self._ws = None

    def _type(self, text: str, sentences: Sequence[object]) -> dict[str, Any]:
        """Post `text` to the chat thread, and return what T3 must know about it."""
        total = len(sentences)
        nothing = {"outcome": "error", "spokenSentenceCount": 0}
        try:
            self._post(text)
        except PostConflict:
            # A chat message is on its way to T3, so for the agent someone just spoke.
            return {
                "outcome": "interrupted",
                "spokenSentenceCount": 0,
                "interruptReason": "barge_in",
            }
        except DeliveryUnknown as exc:
            logger.warning("Speech for T3 thread %s: %s", self.session_id, exc)
            seen = (
                _count_delivered_sentences(sentences, exc.delivered_text)
                if exc.delivered_text is not None
                else 0
            )
            error = "The chat may already show this text. Do not send it again."
            return {"outcome": "error", "spokenSentenceCount": seen, "error": error}
        except PartialDelivery as exc:
            logger.warning("Speech for T3 thread %s: %s", self.session_id, exc)
            if exc.delivered_text is not None:
                seen = _count_delivered_sentences(sentences, exc.delivered_text)
            else:
                seen = min(1, total) if exc.ext_id else 0
            return {"outcome": "error", "spokenSentenceCount": seen, "error": str(exc)}
        except Exception as exc:
            logger.warning(
                "Speech for T3 thread %s failed", self.session_id, exc_info=True
            )
            return {**nothing, "error": str(exc)}
        return {"outcome": "completed", "spokenSentenceCount": total}

    def _post(self, text: str) -> None:
        with self._lock:
            allowed = self._armed or self._in_flight > 0
        if not allowed:
            raise RuntimeError(
                "The agent no longer follows the chat that this answers."
            )
        router, thread_id = self._voice.router, self.chat_thread_id
        subs = router.subscriptions_for(self.session_id)
        sub = next((sub for sub in subs if sub.thread_id == thread_id), None)
        actions = router.session(self.session_id)
        if actions is None or sub is None:
            raise RuntimeError(
                "The agent no longer follows the chat that this answers."
            )
        # A message that the agents do not have yet stops the post.
        after = sub.cursor_msg_id or "none"
        actions.post(text, after=after, thread=sub.thread_id, force_no_edit=True)

    def _report(self, report: dict[str, Any]) -> None:
        client = self._voice.client

        def attempt(deadline: float) -> None:
            with client.connect(deadline) as ws:
                tc.rpc(ws, _REPORT, report, deadline)

        try:
            client.with_retries(attempt)
        except (OSError, RuntimeError) as exc:
            if not self._voice.client.closed:
                logger.warning(
                    "T3 thread %s did not learn what was said: %s", self.session_id, exc
                )
