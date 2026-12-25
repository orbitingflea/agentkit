"""Fake Discord voice channel, voice client, and running adapter for tests."""

from __future__ import annotations

import asyncio
import math
import threading
from array import array
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import discord

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat._attachments import Attachment
from agentkit.chat.discord_voice import DiscordVoiceAdapter
from agentkit.chat.testing import TurnCallback
from support.chat import chat, wait_until
from support.discord_harness import (
    FakeChannel,
    FakeClient,
    FakeGuild,
    FakeMessage,
    FakeUser,
)


@cache
def opus_speech(seconds: float) -> list[bytes]:
    """Encode a loud tone as the 20 ms stereo Opus packets Discord sends."""
    codec: Any = av.CodecContext.create("libopus", "w")
    codec.sample_rate, codec.layout, codec.format = 48_000, "stereo", "s16"
    packets: list[bytes] = []
    for index in range(round(seconds * 50)):
        tone = array("h")
        for sample in range(index * 960, (index + 1) * 960):
            value = round(12_000 * math.sin(2 * math.pi * 300 * sample / 48_000))
            tone.extend((value, value))
        frame = av.AudioFrame(format="s16", layout="stereo", samples=960)
        frame.sample_rate, frame.pts = 48_000, index * 960
        frame.planes[0].update(tone.tobytes())
        packets.extend(bytes(packet) for packet in codec.encode(frame))
    return packets


def voice_data(opus: bytes, *, padding: bool = False) -> SimpleNamespace:
    return SimpleNamespace(opus=opus, packet=SimpleNamespace(padding=padding))


class FakeVoice:
    """Connected voice client that records whether the bot is still in the call."""

    def __init__(self, channel: FakeVoiceChannel) -> None:
        self.channel, self.guild = channel, channel.voice_guild
        self.sink: Any = None

    def is_connected(self) -> bool:
        return self.guild.voice_client is self

    def is_listening(self) -> bool:
        return self.sink is not None

    def listen(self, sink: Any) -> None:
        self.sink = sink

    def stop_listening(self) -> None:
        self.sink = None

    async def disconnect(self, *, force: bool) -> None:
        self.guild.voice_client = None

    def decrypt_opus(self, user_id: int, payload: bytes) -> bytes:
        return payload

    def say(self, user: FakeUser) -> None:
        for packet in opus_speech(1.0):
            self.sink.write(user, voice_data(packet))


class VoiceGuild(FakeGuild):
    def __init__(self, guild_id: int) -> None:
        super().__init__(guild_id)
        self.voice_client: FakeVoice | None = None

    def get_channel(self, channel_id: int) -> FakeChannel | None:
        return next((c for c in self.channels if c.id == channel_id), None)


class FakeVoiceChannel(FakeChannel):
    def __init__(self, client: FakeClient, guild: VoiceGuild, name: str) -> None:
        super().__init__(client, name=name, guild=guild, kind=discord.ChannelType.voice)
        self.voice_guild = guild
        self.members: list[FakeUser] = []
        self.connect_error: Exception | None = None
        self.connect_options: dict[str, Any] = {}

    async def connect(self, **options: Any) -> FakeVoice:
        if self.connect_error is not None:
            raise self.connect_error
        self.connect_options = options
        voice = self.voice_guild.voice_client = FakeVoice(self)
        return voice


class HearingRuntime(MockRuntime):
    """Mock runtime that takes audio attachments, like the T3 Code runtime."""

    max_file_bytes = 10_000_000

    def __init__(self, on_turn: TurnCallback | None) -> None:
        super().__init__(on_turn)
        self.audio: list[tuple[str, bytes]] = []

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        self.audio += [(name, fp.read()) for name, fp in files]
        super().turn(session_id, input_text, env)


class VoiceHarness:
    def __init__(self, allowed: bool, on_turn: TurnCallback | None) -> None:
        self.client = FakeClient()
        self.guild = VoiceGuild(1)
        self.client.guilds.append(self.guild)
        self.alice, self.bob = FakeUser("Alice"), FakeUser("Bob")
        self.channel = FakeVoiceChannel(self.client, self.guild, "standup")
        self.channel.members = [self.alice, self.bob]
        self.runtime = HearingRuntime(on_turn)
        self.now = 0.0
        self.adapter = DiscordVoiceAdapter(
            token="token",
            guild_ids=[1],
            allowed_user_ids=[self.alice.id] if allowed else None,
            client_factory=lambda: self.client,
            clock=lambda: self.now,
        )
        self.core: Core
        self.router: Router

    @property
    def project(self) -> str:
        return f"discord-voice-1-{self.channel.id}"

    @property
    def key(self) -> str:
        return str(self.channel.id)

    @property
    def voice(self) -> FakeVoice:
        assert self.guild.voice_client is not None
        return self.guild.voice_client

    def fire(
        self,
        content: str,
        *,
        channel: FakeChannel | None = None,
        author: FakeUser | None = None,
        mention: bool = False,
        answers: int | None = None,
    ) -> None:
        """Deliver a message; `answers` is a message id Discord left unresolved."""
        bot = self.client.user
        message = FakeMessage(
            self.client,
            channel or self.channel,
            author or self.alice,
            f"<@{bot.id}> {content}" if mention else content,
            mentions=[bot] if mention else [],
            attachments=[],
            kind=discord.MessageType.default,
        )
        if answers is not None:
            message.type = discord.MessageType.reply
            message.reference = SimpleNamespace(message_id=answers, resolved=None)
        assert self.client.loop is not None
        done: Future[None] = asyncio.run_coroutine_threadsafe(
            self.adapter.handle_message(message), self.client.loop
        )
        done.result(timeout=30)

    def join(self) -> FakeVoice:
        self.fire("", mention=True)
        wait_until(lambda: self.in_call and self.voice.is_listening())
        return self.voice

    @property
    def in_call(self) -> bool:
        return self.guild.voice_client is not None

    def heard(self) -> list[str]:
        if self.core.find_thread_by_key(self.project, self.key) is None:
            return []
        return [
            message.text
            for message in self.core.list_messages(self.project, self.key)
            if message.role == "user"
        ]


@contextmanager
def running_voice(
    data_dir: Path, *, allowed: bool = False, on_turn: TurnCallback | None = None
) -> Generator[VoiceHarness]:
    """Run a `DiscordVoiceAdapter` on a fake client until the block exits."""
    h = VoiceHarness(allowed, on_turn)
    with chat(data_dir, h.adapter, h.runtime) as (h.core, h.router):
        h.adapter.bind(h.router)
        thread = threading.Thread(target=h.adapter.run)
        thread.start()
        try:
            assert h.client.started.wait(5)
            yield h
        finally:
            h.adapter.stop()
            thread.join(10)
        assert not thread.is_alive()
