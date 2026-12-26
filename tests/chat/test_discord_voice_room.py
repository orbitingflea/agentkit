"""Tests for staying in a Discord voice call and delivering what was heard."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from support.discord_harness import FakeClient, FakeUser
from support.discord_voice_harness import FakeVoice, FakeVoiceChannel, VoiceGuild

from agentkit.chat._discord_voice_audio import SpeechSink
from agentkit.chat._discord_voice_room import ChannelFeed, VoiceRoom
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    TurnEndpointFn,
)


class Call:
    """A `VoiceRoom` in a fake call with Alice, on a clock the test controls."""

    def __init__(self, turn_endpoint_fn: TurnEndpointFn | None = None) -> None:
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
            segmenter=MultiSpeakerSegmenter(
                turn_endpoint_fn=turn_endpoint_fn, clock=lambda: self.now
            ),
            make_sink=lambda voice, segmenter: SpeechSink(
                voice, segmenter, lambda _user: True, self.clips.extend
            ),
            on_clips=self.clips.extend,
            clock=lambda: self.now,
        )


def in_call(
    scenario: Callable[[Call, asyncio.Task[None]], Awaitable[None]],
    turn_endpoint_fn: TurnEndpointFn | None = None,
) -> Call:
    """Run `scenario` while the bot listens, then wait until the bot stops."""

    async def run() -> Call:
        call = Call(turn_endpoint_fn)
        task = asyncio.create_task(call.room.run())
        await until(call.voice.is_listening)
        await scenario(call, task)
        async with asyncio.timeout(5):
            await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() or task.exception() is None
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


def test_stops_listening_at_once_when_moved_during_a_slow_end_of_turn_check() -> None:
    checking, answer = threading.Event(), threading.Event()

    def slow_check(_wav: bytes) -> bool:
        checking.set()
        return answer.wait(5)

    async def scenario(call: Call, _task: asyncio.Task[None]) -> None:
        call.voice.say(call.alice)
        call.now += 1.0
        await until(checking.is_set)
        call.voice.channel = FakeVoiceChannel(FakeClient(), call.guild, "private")
        await until(lambda: not call.voice.is_listening())
        answer.set()

    call = in_call(scenario, slow_check)
    assert [clip.speaker_id for clip in call.clips] == [str(call.alice.id)]


def test_stopping_during_a_slow_end_of_turn_check_keeps_every_clip() -> None:
    checking, answer = threading.Event(), threading.Event()
    bob = FakeUser("Bob")

    def slow_check(_wav: bytes) -> bool:
        checking.set()
        return answer.wait(5)

    async def scenario(call: Call, task: asyncio.Task[None]) -> None:
        call.voice.say(call.alice)
        call.now += 1.0
        call.voice.say(bob)
        call.now += 1.0
        await until(checking.is_set)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        answer.set()

    call = in_call(scenario, slow_check)
    assert sorted(clip.speaker_id for clip in call.clips) == sorted(
        [str(call.alice.id), str(bob.id)]
    )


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
