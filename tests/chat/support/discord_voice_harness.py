"""Fake Discord voice channel, voice client, and speech packets for tests."""

from __future__ import annotations

import math
from array import array
from functools import cache
from types import SimpleNamespace
from typing import Any

import av
import discord

from support.discord_harness import FakeChannel, FakeClient, FakeGuild, FakeUser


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
