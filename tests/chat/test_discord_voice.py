"""Tests for joining, hearing, and leaving Discord voice channels."""

from __future__ import annotations

import io
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any

import av
import discord
import pytest
from support.audio import has_ffmpeg_aac
from support.chat import wait_until
from support.discord_harness import FakeChannel, FakeUser
from support.discord_voice_harness import FakeVoiceChannel, running_voice

from agentkit.chat import DuplicateRepostError, _discord_loop
from agentkit.chat._discord_voice_audio import EncryptedVoiceClient
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig


def test_joins_only_when_mentioned_and_hears_speakers(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.fire("just chatting")
        assert not h.in_call and h.heard() == []
        h.fire("take notes", mention=True)
        wait_until(lambda: h.in_call and h.voice.is_listening())
        assert h.channel.connect_options == {
            "cls": EncryptedVoiceClient,
            "self_mute": True,
        }
        h.fire("a note without a mention")
        h.voice.say(h.bob)
        h.now += 2
        wait_until(lambda: len(h.heard()) == 3)
        alice = f"[Alice <@{h.alice.id}>]"
        assert h.heard()[:2] == [
            f"{alice} take notes",
            f"{alice} a note without a mention",
        ]
        assert h.heard()[2].startswith(f"[voice] Bob <@{h.bob.id}> (")
        wait_until(lambda: any("[voice] Bob" in text for _, text, _ in h.runtime.calls))
        assert h.channel.sent == []


def test_bare_mention_joins_without_waking_the_agent(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.join()
        assert h.heard() == [] and h.runtime.calls == []


def test_ignores_text_channels_and_other_bots(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        text = FakeChannel(
            h.client, name="general", guild=h.guild, kind=discord.ChannelType.text
        )
        h.fire("join", channel=text, mention=True)
        h.fire("join", author=FakeUser("Other", bot=True), mention=True)
        assert not h.in_call and h.heard() == []


def test_leaves_after_the_last_human_and_keeps_their_words(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.join().say(h.alice)
        h.channel.members = [h.client.user]
        h.now += 4
        h.fire("still here")
        assert h.in_call
        h.now += 4
        wait_until(lambda: not h.in_call)
        wait_until(lambda: any("[voice] Alice" in text for text in h.heard()))


def test_can_be_kicked_and_invited_again(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        first = h.join()
        h.guild.voice_client = None
        wait_until(lambda: not first.is_listening())
        wait_until(lambda: h.fire("", mention=True) is None and h.in_call)
        assert h.voice is not first


def test_one_voice_channel_per_server(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.join()
        other = FakeVoiceChannel(h.client, h.guild, "other")
        other.members = [h.bob]
        h.fire("", channel=other, mention=True)
        assert other.texts == [f"I am already listening in <#{h.channel.id}>."]


def test_joins_only_for_someone_in_the_call_and_explains_failures(
    tmp_path: Path,
) -> None:
    with running_voice(tmp_path) as h:
        h.channel.members = [h.bob]
        h.fire("", mention=True)
        h.channel.members = [h.alice]
        h.channel.connect_error = TimeoutError()
        h.fire("", mention=True)
        wait_until(lambda: len(h.channel.sent) == 2)
        assert h.channel.texts == [
            "Join this voice channel, then mention me.",
            "I could not join this voice channel.",
        ]


def test_recovers_after_the_voice_dependencies_fail_to_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running_voice(tmp_path) as h:
        with monkeypatch.context() as broken:
            broken.setitem(sys.modules, "agentkit.chat._discord_voice_audio", None)
            h.fire("", mention=True)
            wait_until(lambda: len(h.channel.sent) == 1)
        wait_until(lambda: h.fire("", mention=True) is None and h.in_call)


def test_allowed_users_also_limit_speech(tmp_path: Path) -> None:
    with running_voice(tmp_path, allowed=True) as h:
        voice = h.join()
        voice.say(h.bob)
        voice.say(h.alice)
        h.now += 2
        wait_until(lambda: len(h.heard()) == 1)
        assert "Alice" in h.heard()[0]


def test_shutdown_leaves_and_delivers_unfinished_speech(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.join().say(h.alice)
        h.adapter.stop()
        wait_until(lambda: not h.in_call)
        wait_until(lambda: len(h.heard()) == 1)


def test_reports_an_unreachable_agent_once(tmp_path: Path) -> None:
    def fail(*_: Any) -> None:
        raise RuntimeError("agent down")

    with running_voice(tmp_path, on_turn=fail) as h:
        for text in ("one", "two"):
            h.fire(text, mention=True)
            wait_until(lambda text=text: any(text in t for t in h.heard()))
        wait_until(lambda: len(h.channel.sent) == 1)


def test_agent_writes_only_in_the_voice_channel_chat(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        msg_id = h.adapter.send(h.project, h.key, "hello")
        assert h.channel.texts == ["hello"]
        h.adapter.edit(h.project, h.key, msg_id, "hi")
        assert h.channel.edits == [(int(msg_id), "hi")]
        h.adapter.delete(h.project, h.key, msg_id)
        assert h.channel.deletes == [int(msg_id)]
        with pytest.raises(ValueError, match="is not the chat of"):
            h.adapter.send(h.project, "999", "hello")
        assert not h.adapter.owns_project(f"discord-1-{h.key}")


def test_reply_to_the_agent_needs_no_mention_when_discord_did_not_resolve_it(
    tmp_path: Path,
) -> None:
    with running_voice(tmp_path) as h:
        reader = FakeUser("Reader")
        h.fire("when?", author=reader, mention=True)
        wait_until(lambda: len(h.runtime.calls) == 1)
        agent = h.router.session(h.runtime.calls[0][0])
        assert agent is not None
        [question] = h.core.list_messages(h.project, h.key)
        agent.post("On Friday.", after=question.id)
        answer_id = h.channel.sent[-1].id
        h.fire("not for the bot", author=reader, answers=answer_id + 1)
        h.fire("which one?", author=reader, answers=answer_id)
        wait_until(lambda: len(h.runtime.calls) == 2)
        heard = [text.partition("] ")[2] for text in h.heard()]
        assert heard == ["when?", "which one?"]


def test_reposting_similar_text_points_at_the_earlier_message(tmp_path: Path) -> None:
    text = "The release is planned for Friday after the final review. " * 6
    with running_voice(tmp_path) as h:
        h.fire("when?", mention=True)
        wait_until(lambda: len(h.runtime.calls) == 1)
        agent = h.router.session(h.runtime.calls[0][0])
        assert agent is not None
        [question] = h.core.list_messages(h.project, h.key)
        answer = agent.post(text, after=question.id)
        with pytest.raises(DuplicateRepostError):
            agent.post(text, after=answer)


def test_agent_receives_the_audio_of_each_clip(tmp_path: Path) -> None:
    with running_voice(tmp_path) as h:
        h.join().say(h.alice)
        h.now += 2
        wait_until(lambda: len(h.runtime.audio) == 1)
        [(name, audio)] = h.runtime.audio
    if has_ffmpeg_aac():
        recording = re.fullmatch(r"recording-\d{13}-(\d+)ms\.m4a", name)
        assert recording is not None and 900 <= int(recording[1]) <= 1200
        assert audio[4:8] == b"ftyp"
        with av.open(io.BytesIO(audio), format="mov") as container:
            stream = container.streams.audio[0]
            assert (
                stream.codec_context.name,
                stream.codec_context.rate,
                stream.codec_context.channels,
            ) == ("aac", 16_000, 1)
            assert stream.duration is not None and stream.time_base is not None
            assert 0.9 <= float(stream.duration * stream.time_base) <= 1.2
    else:
        assert re.fullmatch(r"recording-\d{13}\.wav", name)
        with wave.open(io.BytesIO(audio)) as wav:
            assert (wav.getframerate(), wav.getnchannels()) == (16_000, 1)
            assert 0.9 <= wav.getnframes() / 16_000 <= 1.1


def test_send_rejects_string_files_before_count_check(tmp_path: Path) -> None:
    with (
        running_voice(tmp_path) as h,
        pytest.raises(TypeError, match="files must be a sequence"),
    ):
        h.adapter.send(
            h.project,
            h.key,
            "hi",
            files="/tmp/this_path_is_longer_than_ten_chars.txt",
        )


def test_types_in_the_voice_chat_while_the_agent_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_discord_loop, "TYPING_INTERVAL", 0.01)
    with running_voice(tmp_path) as h:
        h.fire("take notes", mention=True)
        wait_until(lambda: h.router.session("sess-1") is not None)
        session = h.router.session("sess-1")
        assert session is not None
        session.set_busy(True)
        wait_until(lambda: h.channel.typings >= 3)
        session.set_busy(False)
        time.sleep(0.05)
        count = h.channel.typings
        time.sleep(0.05)
        assert h.channel.typings == count
        with pytest.raises(ValueError, match="is not the chat of"):
            h.adapter.set_busy(h.project, "999", True)
        session.set_busy(True)
        wait_until(lambda: h.channel.typings > count)
    count = h.channel.typings
    time.sleep(0.05)
    assert h.channel.typings == count


def test_a_confirmed_end_of_turn_is_heard_before_the_silence_limit(
    tmp_path: Path,
) -> None:
    checked: list[bytes] = []

    def ends_turn(wav: bytes) -> bool:
        checked.append(wav)
        return True

    config = VoiceSegmenterConfig(pause_check_s=1.0, silence_commit_s=60.0)
    with running_voice(tmp_path, voice_config=config, turn_endpoint_fn=ends_turn) as h:
        h.join().say(h.alice)
        h.now += 2
        wait_until(lambda: len(h.heard()) == 1)
        assert h.heard()[0].startswith("[voice] Alice")
        assert len(checked) == 1
