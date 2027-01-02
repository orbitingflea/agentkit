"""Per-meeting concurrency state, bounded clip queue, and close lifecycle."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

from agentkit.chat._types import AttachmentRejected
from agentkit.chat._voice_connector import CallChat, ingest_clip
from agentkit.chat._voice_segmenter import AudioClip, MultiSpeakerSegmenter

__all__ = ["MeetingCall"]

logger = logging.getLogger("agentkit.chat.meeting")
_MAX_PENDING_CLIPS = 32
_MAX_TICK_CLIPS = 4
_MAX_CLIP_RETRIES = 2
StoreFn = Callable[..., Any]
WakeFn = Callable[[str], object]


@dataclass
class _PendingClip:
    clip: AudioClip
    failures: int = 0
    saved_thread_id: str | None = None


class MeetingCall:
    """One live meeting's locking, bounded clip queue, and close lifecycle."""

    def __init__(
        self,
        bot_id: str,
        segmenter: MultiSpeakerSegmenter,
        chat: CallChat,
    ) -> None:
        self.bot_id = bot_id
        self.segmenter = segmenter
        self.chat = chat
        self._cond = threading.Condition(threading.Lock())
        self._store_lock = threading.Lock()
        self._pending_clips: deque[_PendingClip] = deque()
        self._open_utterances: set[str] = set()
        self._closing = False
        self._closed = False
        self._close_succeeded = False

    @property
    def is_open(self) -> bool:
        return not self._closing and not self._closed

    @property
    def is_closed(self) -> bool:
        return self._closed

    @contextmanager
    def live(self) -> Generator[MeetingCall | None]:
        with self._cond:
            yield self if self.is_open else None

    def _closes_open_utterance(self, clip: AudioClip) -> bool:
        return clip.kind == "final" and clip.utterance_id in self._open_utterances

    def _evict_for_locked(self, incoming: AudioClip) -> bool:
        for idx, queued in enumerate(self._pending_clips):
            if not self._closes_open_utterance(queued.clip):
                del self._pending_clips[idx]
                return True
        if self._closes_open_utterance(incoming):
            evicted = self._pending_clips.popleft()
            self._open_utterances.discard(evicted.clip.utterance_id)
            return True
        return False

    def enqueue(self, clips: Iterable[AudioClip]) -> None:
        dropped = 0
        for clip in clips:
            while len(self._pending_clips) >= _MAX_PENDING_CLIPS:
                dropped += 1
                if not self._evict_for_locked(clip):
                    break
            else:
                self._pending_clips.append(_PendingClip(clip))
        if dropped:
            logger.warning(
                "Dropped %d queued audio clip(s) for meeting %s: encoding fell behind",
                dropped,
                self.bot_id,
            )

    def drain(
        self,
        store: StoreFn,
        *,
        wake: WakeFn | None = None,
        max_clips: int | None = None,
        blocking: bool = True,
    ) -> int:
        if not self._store_lock.acquire(blocking=blocking):
            return 0
        try:
            return self._drain_locked(store, wake=wake, max_clips=max_clips)[0]
        finally:
            self._store_lock.release()

    def tick(
        self,
        store: StoreFn,
        now: float | None = None,
        *,
        wake: WakeFn | None = None,
    ) -> None:
        segmenter: MultiSpeakerSegmenter | None = None
        should_drain = False
        with self.live() as call:
            if call is not None:
                call.enqueue(call.segmenter.tick(now=now))
                should_drain = True
                if call.segmenter.has_pending_turn_endpoints(now=now):
                    segmenter = call.segmenter
        remaining = _MAX_TICK_CLIPS
        if should_drain:
            remaining -= self.drain(
                store, wake=wake, max_clips=remaining, blocking=False
            )
        if segmenter is not None:
            segmenter.check_turn_endpoints(now=now)
            should_drain = False
            with self.live() as call:
                if call is not None:
                    call.enqueue(call.segmenter.tick(now=now))
                    should_drain = True
            if should_drain and remaining > 0:
                self.drain(store, wake=wake, max_clips=remaining, blocking=False)

    def flush(self, store: StoreFn, *, wake: WakeFn | None = None) -> None:
        dropped_error: Exception | None = None
        while True:
            with self._cond:
                self._wait_closing()
                if self._closed:
                    break
                self.enqueue(self.segmenter.flush_all())
            try:
                with self._store_lock:
                    _, err = self._drain_locked(store, wake=wake, retry_inline=True)
                    if dropped_error is None:
                        dropped_error = err
            except BaseException:
                with self._cond:
                    self._wait_closing()
                raise
            with self._cond:
                if self._closing and not self._closed:
                    continue
                if self._closed or not self._pending_clips:
                    break
        if dropped_error is not None:
            raise dropped_error

    def close(
        self,
        store: StoreFn,
        on_close: Callable[[], object],
        *,
        failed: bool,
        detail: str,
        wake: WakeFn | None = None,
    ) -> bool:
        with self._cond:
            self._wait_closing()
            if self._closed:
                return self._close_succeeded
            self.enqueue(self.segmenter.flush_all())
            self._closing = True
        level = logging.WARNING if failed else logging.INFO
        logger.log(level, "Meeting bot %s left (%s)", self.bot_id, detail)
        close_attempted = False
        try:
            with self._store_lock:
                self._drain_locked(store, wake=wake, allow_closing=True)
                if failed:
                    ingested = store(
                        f"[meeting] Bot failed to join or left with error ({detail}).",
                        ext_id=f"meeting-failed:{self.bot_id}",
                    )
                    if wake is not None:
                        wake(ingested.thread.id)
                close_attempted = True
                on_close()
                with self._cond:
                    self._close_succeeded = True
                    self._closed = True
                    self._open_utterances.clear()
            return True
        finally:
            with self._cond:
                if close_attempted:
                    self._closed = True
                    self._open_utterances.clear()
                elif not self._closed:
                    self._closing = False
                self._cond.notify_all()

    def _wait_closing(self) -> None:
        while self._closing and not self._closed:
            self._cond.wait()

    def _drain_locked(
        self,
        store: StoreFn,
        *,
        wake: WakeFn | None = None,
        allow_closing: bool = False,
        max_clips: int | None = None,
        retry_inline: bool = False,
    ) -> tuple[int, Exception | None]:
        budget: int | None = None
        drained = 0
        dropped_error: Exception | None = None
        while True:
            with self._cond:
                if (
                    self._closed
                    or (self._closing and not allow_closing)
                    or not self._pending_clips
                ):
                    return drained, dropped_error
                if max_clips is not None:
                    if budget is None:
                        budget = min(max_clips, len(self._pending_clips))
                    if budget <= 0:
                        return drained, dropped_error
                    budget -= 1
                item = self._pending_clips.popleft()
                clip = item.clip
                if clip.kind == "preliminary" and item.saved_thread_id is None:
                    self._open_utterances.add(clip.utterance_id)
            try:
                thread_id = item.saved_thread_id
                if thread_id is None:
                    ingested = ingest_clip(
                        partial(
                            store,
                            ext_id=f"voice:{clip.utterance_id}:{clip.chunk_index}",
                        ),
                        clip,
                    )
                    if wake is not None:
                        thread_id = ingested.thread.id
                        item.saved_thread_id = thread_id
                if wake is not None and thread_id is not None:
                    wake(thread_id)
            except AttachmentRejected:
                if clip.kind == "final" or clip.chunk_index == 1:
                    with self._cond:
                        self._open_utterances.discard(clip.utterance_id)
                logger.warning(
                    "Dropped rejected audio clip for meeting %s",
                    self.bot_id,
                    exc_info=True,
                )
            except Exception as exc:
                if item.failures < _MAX_CLIP_RETRIES:
                    requeued = False
                    with self._cond:
                        if len(self._pending_clips) < _MAX_PENDING_CLIPS or (
                            self._closes_open_utterance(clip)
                            and self._evict_for_locked(clip)
                        ):
                            self._pending_clips.appendleft(
                                _PendingClip(
                                    clip, item.failures + 1, item.saved_thread_id
                                )
                            )
                            requeued = True
                    if requeued and retry_inline:
                        continue
                    if not retry_inline:
                        raise
                    if dropped_error is None:
                        dropped_error = exc
                    if clip.kind == "final":
                        with self._cond:
                            self._open_utterances.discard(clip.utterance_id)
                else:
                    if clip.kind == "final":
                        with self._cond:
                            self._open_utterances.discard(clip.utterance_id)
                    logger.warning(
                        "Dropped audio clip for meeting %s after %d failed attempts",
                        self.bot_id,
                        item.failures + 1,
                        exc_info=True,
                    )
                    if dropped_error is None:
                        dropped_error = exc
            else:
                if clip.kind == "final":
                    with self._cond:
                        self._open_utterances.discard(clip.utterance_id)
            drained += 1
