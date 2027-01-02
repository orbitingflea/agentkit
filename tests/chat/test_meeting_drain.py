"""Clip queue bounds, fairness, and overflow preservation tests for meetings."""

from __future__ import annotations

import base64
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee, event
from support.audio import fake_ffmpeg_m4a, silence, tone
from support.chat import HearingRuntime, chat

from agentkit.chat._core import Core
from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._router import Router
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.testing import MockRuntime

URL = "https://meet.google.com/abc-defg-hij"


@contextmanager
def meeting(
    data_dir: Path,
    attendee: FakeAttendee,
    runtime: MockRuntime,
    *,
    voice_config: VoiceSegmenterConfig | None = None,
) -> Generator[tuple[MeetingAdapter, Core, Router]]:
    adapter = MeetingAdapter(
        client=AttendeeClient(base_url=attendee.base_url, api_key="att-secret"),
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        max_message_chars=10,
        voice_config=voice_config,
    )
    with chat(data_dir, adapter, runtime) as (core, router):
        adapter.bind(router)
        yield adapter, core, router


def texts(core: Core, bot_id: str = "bot_1") -> list[str]:
    return [msg.text for msg in core.list_messages("meeting", bot_id)]


def test_tick_does_not_starve_other_meetings_when_clips_keep_arriving(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    voice_cfg = VoiceSegmenterConfig(
        min_speech_s=0.2,
        pause_check_s=0.25,
        silence_commit_s=0.3,
        max_utterance_s=0.5,
    )
    short_chunk = base64.b64encode(tone(0.3)).decode()
    burst = event(
        "realtime_audio.per_participant",
        "bot_1",
        participant_uuid="p_alice",
        chunk=base64.b64encode(tone(0.6)).decode(),
    )
    with meeting(
        tmp_path / "data", attendee, HearingRuntime(), voice_config=voice_cfg
    ) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(
            event(
                "realtime_audio.per_participant",
                "bot_1",
                participant_uuid="p_alice",
                chunk=short_chunk,
            )
        )
        adapter.handle_audio_frame(
            event(
                "realtime_audio.per_participant",
                "bot_2",
                participant_uuid="p_bob",
                chunk=short_chunk,
            )
        )

        injected = 0

        def encode_while_flooding(
            cmd: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal injected
            if injected < 6:
                injected += 1
                adapter.handle_audio_frame(burst)
            return fake_ffmpeg_m4a(cmd, **kwargs)

        monkeypatch.setattr(subprocess, "run", encode_while_flooding)
        adapter.tick(now=time.monotonic() + 10.0)

        bot1_clips = sum("[voice]" in text for text in texts(core, "bot_1"))
        bot2_clips = sum("[voice]" in text for text in texts(core, "bot_2"))
        assert bot1_clips == 1
        assert bot2_clips == 1


def test_pending_clips_queue_is_bounded_when_encoding_falls_behind(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    voice_cfg = VoiceSegmenterConfig(
        min_speech_s=0.2,
        pause_check_s=0.25,
        silence_commit_s=0.3,
        max_utterance_s=0.5,
    )
    burst = event(
        "realtime_audio.per_participant",
        "bot_1",
        participant_uuid="p_alice",
        chunk=base64.b64encode(tone(0.6)).decode(),
    )
    with meeting(
        tmp_path / "data", attendee, HearingRuntime(), voice_config=voice_cfg
    ) as (adapter, core, _):
        adapter.join_meeting(URL)
        for _ in range(50):
            adapter.handle_audio_frame(burst)
        adapter.flush_all()
        stored = sum("[voice]" in text for text in texts(core))
        assert 1 <= stored <= 32


def test_queue_overflow_preserves_final_part_of_open_utterance(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    voice_cfg = VoiceSegmenterConfig(
        min_speech_s=0.2,
        pause_check_s=0.25,
        silence_commit_s=0.5,
        early_chunk_s=0.3,
        max_utterance_s=1.0,
    )
    flood = event(
        "realtime_audio.per_participant",
        "bot_1",
        participant_uuid="p_bob",
        chunk=base64.b64encode(tone(1.2)).decode(),
    )
    with meeting(
        tmp_path / "data", attendee, HearingRuntime(), voice_config=voice_cfg
    ) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(
            event(
                "realtime_audio.per_participant",
                "bot_1",
                participant_uuid="p_alice",
                chunk=base64.b64encode(tone(0.36) + silence(0.3) + tone(0.1)).decode(),
            )
        )
        adapter.tick()
        prelim = [
            m.voice_part
            for m in core.list_messages("meeting", "bot_1")
            if m.voice_part is not None and m.voice_part.role == "preliminary"
        ]
        assert len(prelim) == 1
        uid = prelim[0].utterance_id

        adapter.handle_audio_frame(
            event(
                "realtime_audio.per_participant",
                "bot_1",
                participant_uuid="p_alice",
                chunk=base64.b64encode(tone(0.24) + silence(0.6)).decode(),
            )
        )
        for _ in range(45):
            adapter.handle_audio_frame(flood)
        adapter.flush_all()

        finals = [
            m.voice_part
            for m in core.list_messages("meeting", "bot_1")
            if m.voice_part is not None
            and m.voice_part.utterance_id == uid
            and m.voice_part.role == "final"
        ]
        assert len(finals) == 1


def test_evicting_open_utterance_final_clears_open_utterances_tracking() -> None:
    from agentkit.chat._meeting_call import _MAX_PENDING_CLIPS, MeetingCall
    from agentkit.chat._voice_connector import CallChat
    from agentkit.chat._voice_segmenter import AudioClip, MultiSpeakerSegmenter

    call = MeetingCall("bot_1", MultiSpeakerSegmenter(), CallChat())
    total = _MAX_PENDING_CLIPS + 10
    for idx in range(total):
        uid = f"u-{idx}"
        call._open_utterances.add(uid)
        call.enqueue(
            [
                AudioClip(
                    speaker_id="p_alice",
                    speaker_name="Alice",
                    wav_bytes=b"",
                    duration_s=0.5,
                    utterance_id=uid,
                    kind="final",
                    chunk_index=2,
                )
            ]
        )

    assert len(call._pending_clips) == _MAX_PENDING_CLIPS
    assert len(call._open_utterances) == _MAX_PENDING_CLIPS
    assert call._open_utterances == {
        f"u-{idx}" for idx in range(total - _MAX_PENDING_CLIPS, total)
    }
