"""Tests for Discord voice packet decryption, decoding, and segmentation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from support.discord_harness import FakeUser
from support.discord_voice_harness import opus_speech, voice_data

from agentkit.chat._discord_voice_audio import EncryptedVoiceClient, SpeechSink
from agentkit.chat._voice_segmenter import AudioClip, MultiSpeakerSegmenter


class Listener:
    """Speech sink with a scripted decryptor that collects the finished clips."""

    def __init__(self, decrypt: Any = lambda _user, payload: payload) -> None:
        self.segmenter = MultiSpeakerSegmenter()
        self.clips: list[AudioClip] = []
        self.sink = SpeechSink(
            SimpleNamespace(decrypt_opus=decrypt),
            self.segmenter,
            lambda user: not user.bot,
            self.clips.extend,
        )

    def finish(self) -> list[AudioClip]:
        return [*self.clips, *self.segmenter.flush_all()]


def test_overlapping_speakers_stay_separate() -> None:
    alice, bob, listener = FakeUser("Alice"), FakeUser("Bob"), Listener()
    for packet in opus_speech(1.0):
        listener.sink.write(alice, voice_data(packet))
        listener.sink.write(bob, voice_data(packet))
    clips = listener.finish()
    assert [clip.speaker_name for clip in clips] == [
        f"Alice <@{alice.id}>",
        f"Bob <@{bob.id}>",
    ]
    assert all(0.9 <= clip.duration_s <= 1.1 for clip in clips)


def test_skips_bots_unknown_speakers_and_lost_packets() -> None:
    listener = Listener()
    for packet in opus_speech(0.5):
        listener.sink.write(None, voice_data(packet))
        listener.sink.write(FakeUser("Music", bot=True), voice_data(packet))
        listener.sink.write(FakeUser("Alice"), voice_data(b""))
    assert listener.finish() == []


def test_strips_rtp_padding() -> None:
    alice = FakeUser("Alice")
    seen: list[bytes] = []
    listener = Listener(lambda _user, payload: seen.append(payload) or payload)
    packet = opus_speech(0.02)[0]
    listener.sink.write(alice, voice_data(packet + b"\0\0\3", padding=True))
    assert seen == [packet]


def test_padding_only_packet_does_not_silence_the_speaker() -> None:
    alice, listener = FakeUser("Alice"), Listener()
    listener.sink.write(alice, voice_data(b"\0\0\3", padding=True))
    for packet in opus_speech(1.0):
        listener.sink.write(alice, voice_data(packet))
    assert len(listener.finish()) == 1


def test_unreadable_packets_are_reported_once_and_do_not_stop_listening(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken = True

    def decrypt(_user: int, payload: bytes) -> bytes:
        if broken:
            raise ValueError("no key yet")
        return payload

    alice, listener = FakeUser("Alice"), Listener(decrypt)
    for _ in range(120):
        listener.sink.write(alice, voice_data(b"secret"))
    assert len(caplog.records) == 1
    broken = False
    for packet in opus_speech(1.0):
        listener.sink.write(alice, voice_data(packet))
    assert len(listener.finish()) == 1


def test_decrypts_only_end_to_end_encrypted_calls() -> None:
    def client(version: int, session: Any) -> EncryptedVoiceClient:
        voice = EncryptedVoiceClient.__new__(EncryptedVoiceClient)
        voice.e2ee_state = SimpleNamespace(
            dave_protocol_version=version, dave_session=session
        )
        return voice

    session = SimpleNamespace(decrypt=lambda user_id, _kind, _payload: b"plain")
    assert client(0, None).decrypt_opus(1, b"opus") == b"opus"
    assert client(1, session).decrypt_opus(1, b"x\xfa\xfa") == b"plain"
    assert client(0, session).decrypt_opus(1, b"x\xfa\xfa") == b"plain"
    with pytest.raises(ValueError, match="no end-to-end encryption session"):
        client(1, None).decrypt_opus(1, b"x\xfa\xfa")
