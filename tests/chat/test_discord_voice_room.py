"""Tests for staying in a Discord voice call and delivering what was heard."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from support.discord_harness import FakeClient, FakeUser
from support.discord_voice_harness import FakeVoice, FakeVoiceChannel, VoiceGuild

from agentkit.chat._discord_voice_audio import SpeechSink
from agentkit.chat._discord_voice_room import ChannelFeed, VoiceRoom
from agentkit.chat._voice_segmenter import AudioClip


class Call:
    """A `VoiceRoom` in a fake call with Alice, on a clock the test controls."""

    def __init__(self) -> None:
        client, guild = FakeClient(), VoiceGuild(1)
        self.guild, self.bot = guild, client.user
        self.alice = FakeUser("Alice")
        self.channel = FakeVoiceChannel(client, guild, "standup")
        self.channel.members = [self.alice, self.bot]
        self.voice = guild.voice_client = FakeVoice(self.channel)
        self.now = 0.0
        self.clips: list[AudioClip] = []
        self.room = VoiceRoom(
            self.channel.id,
            self.voice,
            get_channel=guild.get_channel,
            make_sink=lambda voice, segmenter: SpeechSink(
                voice, segmenter, lambda _user: True, self.clips.extend
            ),
            on_clips=self.clips.extend,
            clock=lambda: self.now,
        )


def in_call(scenario: Callable[[Call, asyncio.Task[None]], Awaitable[None]]) -> Call:
    """Run `scenario` while the bot listens, then wait until the bot stops."""

    async def run() -> Call:
        call = Call()
        task = asyncio.create_task(call.room.run())
        await until(call.voice.is_listening)
        await scenario(call, task)
        await asyncio.wait_for(task, 5)
        return call

    return asyncio.run(run())


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def test_stops_after_the_last_human_leaves_and_keeps_their_words() -> None:
    async def scenario(call: Call, task: asyncio.Task[None]) -> None:
        call.voice.say(call.alice)
        call.channel.members = [call.bot]
        call.now += 4
        await asyncio.sleep(0.05)
        assert not task.done()
        call.now += 4

    call = in_call(scenario)
    assert [clip.speaker_id for clip in call.clips] == [str(call.alice.id)]
    assert not call.voice.is_listening()


def test_stops_when_disconnected_by_a_member() -> None:
    async def scenario(call: Call, _task: asyncio.Task[None]) -> None:
        call.guild.voice_client = None

    assert not in_call(scenario).voice.is_listening()


def test_listens_again_after_the_receiver_stops() -> None:
    async def scenario(call: Call, _task: asyncio.Task[None]) -> None:
        call.voice.stop_listening()
        await until(call.voice.is_listening)
        call.guild.voice_client = None

    in_call(scenario)


def feed(items: list[Callable[[], Any]], dispatch: Callable[[Any], None]) -> list[str]:
    """Deliver `items` as one waiting batch and return the failure notices."""
    notices: list[str] = []

    async def notify() -> None:
        notices.append("failed")

    async def run() -> None:
        channel_feed = ChannelFeed(dispatch, notify)
        for item in items:
            channel_feed.put(item)
        await channel_feed.drain(5)

    asyncio.run(run())
    return notices


def fail() -> None:
    raise OSError("disk full")


def test_wakes_the_agent_once_per_batch() -> None:
    woken: list[Any] = []
    assert feed([lambda: "one", lambda: "two"], woken.append) == []
    assert woken == ["two"]


def test_a_failed_message_does_not_hold_back_an_earlier_one() -> None:
    woken: list[Any] = []
    assert feed([lambda: "one", fail], woken.append) == ["failed"]
    assert woken == ["one"]


def test_reports_repeated_failures_once() -> None:
    assert feed([fail, fail], lambda _stored: None) == ["failed"]
