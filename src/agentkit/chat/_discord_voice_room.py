"""One joined Discord voice channel, and the ordered feed into its chat thread."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

from agentkit.chat._voice_segmenter import AudioClip, MultiSpeakerSegmenter

POLL_S = 0.2
EMPTY_GRACE_S = 5.0

logger = logging.getLogger("agentkit.chat.discord_voice")


def has_humans(channel: Any) -> bool:
    return channel is not None and any(not m.bot for m in channel.members)


class ChannelFeed:
    """Stores inbound items in order and wakes the agent once per waiting batch."""

    def __init__(
        self,
        dispatch: Callable[[Any], None],
        on_failure: Callable[[], Awaitable[None]],
    ) -> None:
        self._dispatch = dispatch
        self._on_failure = on_failure
        self._items: deque[Callable[[], Any]] = deque()
        self._task: asyncio.Task[None] | None = None
        self._failing = False

    def put(self, ingest: Callable[[], Any]) -> None:
        self._items.append(ingest)
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def drain(self, timeout: float) -> None:
        if self._task is not None:
            await asyncio.wait((self._task,), timeout=timeout)

    async def _run(self) -> None:
        stored = None
        while self._items or stored is not None:
            try:
                if self._items:
                    stored = await asyncio.to_thread(self._items.popleft())
                else:
                    latest, stored = stored, None
                    await asyncio.to_thread(self._dispatch, latest)
                    self._failing = False
            except Exception:
                logger.exception("Failed to deliver a Discord voice channel message")
                if not self._failing:
                    self._failing = True
                    with suppress(Exception):
                        await self._on_failure()


class VoiceRoom:
    """Listens in one voice channel until every human left or the bot was removed."""

    def __init__(
        self,
        channel_id: int,
        voice: Any,
        *,
        get_channel: Callable[[int], Any],
        segmenter: MultiSpeakerSegmenter,
        make_sink: Callable[[Any, MultiSpeakerSegmenter], Any],
        on_clips: Callable[[list[AudioClip]], None],
        clock: Callable[[], float],
    ) -> None:
        self.channel_id = channel_id
        self._voice = voice
        self._get_channel = get_channel
        self._make_sink = make_sink
        self._on_clips = on_clips
        self._clock = clock
        self._segmenter = segmenter
        self._last_occupied = clock()

    def _is_over(self) -> bool:
        voice = self._voice
        if voice.guild.voice_client is not voice or voice.channel.id != self.channel_id:
            return True
        if has_humans(self._get_channel(self.channel_id)):
            self._last_occupied = self._clock()
        return self._clock() - self._last_occupied >= EMPTY_GRACE_S

    def _tick(self) -> None:
        self._on_clips(self._segmenter.tick())

    async def run(self) -> None:
        ticking: asyncio.Task[None] | None = None
        try:
            while not self._is_over():
                if self._voice.is_connected() and not self._voice.is_listening():
                    self._voice.listen(self._make_sink(self._voice, self._segmenter))
                if ticking is None:
                    ticking = asyncio.create_task(asyncio.to_thread(self._tick))
                await asyncio.sleep(POLL_S)
                if ticking.done():
                    await ticking
                    ticking = None
        finally:
            self._voice.stop_listening()
            try:
                if ticking is not None:
                    await asyncio.wait({ticking})
            finally:
                self._on_clips(self._segmenter.flush_all())
