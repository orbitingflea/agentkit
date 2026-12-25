"""Tests for `ZoomWebAdapter` voice segmentation, chat bridge, and Core/Router flow."""

from __future__ import annotations

import io
import math
import re
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat import Core, MockRuntime, PartialDelivery, Router
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat._zoom_web_dom import ZoomChatMessage, ZoomPageState
from agentkit.chat.zoom_web import (
    ZoomWebAdapter,
    derive_meeting_key,
    normalize_speaker_id,
    split_chat_text,
    zoom_web_system_prompt,
)


def _pcm_tone(
    duration_s: float, *, amplitude: float = 0.25, rate: int = 16_000
) -> bytes:
    total = int(duration_s * rate)
    samples = [
        int(
            max(-1.0, min(1.0, amplitude * math.sin(2.0 * math.pi * 440.0 * i / rate)))
            * 32767
        )
        for i in range(total)
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


def _pcm_silence(duration_s: float, *, rate: int = 16_000) -> bytes:
    return b"\x00\x00" * int(duration_s * rate)


class FakeDom:
    def __init__(self, state: ZoomPageState | None = None) -> None:
        self.state = state or ZoomPageState()
        self.sent: list[str] = []
        self.fail_on_send_call: int | None = None
        self.closed = False

    def poll_state(self) -> ZoomPageState:
        return self.state

    def send_chat(self, text: str) -> None:
        call_no = len(self.sent) + 1
        if self.fail_on_send_call == call_no:
            raise RuntimeError("simulated send failure")
        self.sent.append(text)

    def close(self) -> None:
        self.closed = True


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class RecordingFilesRouter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_message(
        self,
        project: str,
        key: str,
        text: str,
        title: str | None = None,
        *,
        files: tuple[str, ...] = (),
        **opts: Any,
    ) -> None:
        captured_files = [(Path(p).name, Path(p).read_bytes()) for p in files]
        self.calls.append(
            {
                "project": project,
                "key": key,
                "text": text,
                "title": title,
                "files": captured_files,
                "file_paths": list(files),
                "opts": opts,
            }
        )

    def ingest_message(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append({"ingest": True, "args": args, "kwargs": kwargs})


def test_helpers_and_prompt(tmp_path: Path) -> None:
    assert (
        derive_meeting_key("https://us06web.zoom.us/j/12345678901?pwd=abc")
        == "zoom-12345678901"
    )
    assert (
        derive_meeting_key("https://app.zoom.us/wc/9876543210/join")
        == "zoom-9876543210"
    )
    assert (
        derive_meeting_key("https://app.zoom.us/wc/join/9876543210")
        == "zoom-9876543210"
    )
    assert derive_meeting_key("") == "zoom-meeting"
    assert derive_meeting_key("https://app.zoom.us/wc/home").startswith("zoom-")

    assert normalize_speaker_id("Alice Smith") == "alice-smith"
    assert normalize_speaker_id("") == "meeting"
    zh_a = normalize_speaker_id("张伟")
    zh_b = normalize_speaker_id("李娜")
    assert zh_a.startswith("spk-") and zh_b.startswith("spk-") and zh_a != zh_b

    assert split_chat_text("   ") == []
    assert split_chat_text("hello world", max_chars=20) == ["hello world"]
    assert split_chat_text("alpha beta gamma delta", max_chars=12) == [
        "alpha beta",
        "gamma delta",
    ]
    assert split_chat_text("abcdefghij", max_chars=4) == ["abcd", "efgh", "ij"]

    prompt = zoom_web_system_prompt(tmp_path / "t3.sock")
    assert "never speak aloud" in prompt
    assert "still speaking; read-only prep only, do not post yet" in prompt
    assert "do not call `edit`, `delete`" in prompt


def test_voice_segmentation_speaker_tracking_and_chat_through_core_router(
    tmp_path: Path,
) -> None:
    clock = FakeClock(100.0)
    dom = FakeDom(
        ZoomPageState(
            in_meeting=False,
            title="Lobby",
            chat_messages=(ZoomChatMessage("m0", "PreJoin", "Lobby msg"),),
        )
    )
    seg_cfg = VoiceSegmenterConfig(
        min_speech_s=0.1,
        pause_check_s=0.2,
        silence_commit_s=0.4,
        early_chunk_s=0.0,
    )
    adapter = ZoomWebAdapter(
        data_dir=tmp_path,
        dom=dom,
        project="zoom-web",
        meeting_key="zoom-1234567890",
        segmenter_config=seg_cfg,
        speaker_hold_seconds=1.0,
        self_names=("Meeting Bot",),
        clock=clock,
    )
    router_box: list[Router] = []
    replied = False

    def on_turn(session_id: str, text: str, _env: object) -> None:
        nonlocal replied
        if not replied and "[voice]" in text:
            replied = True
            actions = router_box[0].session(session_id)
            assert actions is not None
            msg_id = re.findall(r"\[(m-\d+-[0-9a-f]+)\]", text)[-1]
            actions.post(f"ACK:{text.splitlines()[0]}", after=msg_id)

    runtime = MockRuntime(on_turn=on_turn)

    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=tmp_path) as router,
    ):
        router_box.append(router)
        adapter.bind(router)
        assert adapter.owns_project("zoom-web")
        assert not adapter.owns_project("other")
        assert adapter.list_channels()[0].id == "zoom-web"
        assert adapter.can_edit("x", "y") is False
        with pytest.raises(ValueError, match="does not support editing"):
            adapter.edit("zoom-web", "zoom-1234567890", "x", "y")

        adapter.poll_once()
        assert not adapter.in_meeting
        assert adapter.push_audio_pcm(_pcm_tone(0.3)) == []
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            title="Weekly Research Sync",
            active_speaker="Alice Smith",
            self_name="Zoom Helper",
            chat_messages=(
                ZoomChatMessage("c1", "Alice Smith", "Agenda is in the doc"),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        assert adapter.in_meeting
        assert adapter.active_speaker == ("alice-smith", "Alice Smith")
        assert runtime.calls == []

        clock.advance(0.4)
        adapter.push_audio_pcm(_pcm_tone(0.3))
        clock.advance(0.5)
        dom.state = ZoomPageState(
            in_meeting=True,
            title="Weekly Research Sync",
            active_speaker="",
            self_name="Zoom Helper",
            chat_messages=(
                ZoomChatMessage("c1", "Alice Smith", "Agenda is in the doc"),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        assert adapter.active_speaker == ("alice-smith", "Alice Smith")

        clips = adapter.push_audio_pcm(_pcm_silence(0.5))
        assert len(clips) == 1
        assert clips[0].speaker_name == "Alice Smith"
        assert clips[0].kind == "final"
        assert len(runtime.calls) == 1
        assert "[chat] Alice Smith: Agenda is in the doc" in runtime.calls[0][1]
        assert "[voice] Alice Smith (" in runtime.calls[0][1]
        assert "[audio] " in runtime.calls[0][1]
        saved_wavs = list(
            (tmp_path / "zoom_web_audio" / "zoom-1234567890").glob("*.wav")
        )
        assert len(saved_wavs) == 1
        with wave.open(io.BytesIO(saved_wavs[0].read_bytes()), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16_000
            assert wf.getsampwidth() == 2

        assert len(dom.sent) == 1
        bot_reply = dom.sent[0]

        clock.advance(1.2)
        adapter.poll_once()
        assert adapter.active_speaker == ("meeting", "Meeting")

        dom.state = ZoomPageState(
            in_meeting=True,
            title="Weekly Research Sync",
            active_speaker="Bob Chen",
            self_name="Zoom Helper",
            chat_messages=(
                ZoomChatMessage("c1", "Alice Smith", "Agenda is in the doc"),
                ZoomChatMessage("c2", "You", bot_reply, is_self=True),
                ZoomChatMessage("c3", "Zoom Helper", "self detected"),
                ZoomChatMessage("c4", "Meeting Bot", "configured self"),
                ZoomChatMessage("c5", "Participant", bot_reply),
                ZoomChatMessage("c6", "Bob Chen", "Can you summarize?"),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        assert len(runtime.calls) == 2
        assert "[chat] Bob Chen: Can you summarize?" in runtime.calls[1][1]
        assert "self detected" not in runtime.calls[1][1]
        assert "configured self" not in runtime.calls[1][1]

        dom.state = ZoomPageState(
            in_meeting=True,
            title="Weekly Research Sync",
            active_speaker="Bob Chen",
            self_name="Zoom Helper",
            chat_messages=(
                *dom.state.chat_messages,
                ZoomChatMessage("c7", "Alice Smith", bot_reply),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        assert len(runtime.calls) == 3
        assert f"[chat] Alice Smith: {bot_reply}" in runtime.calls[2][1]


def test_speaker_switch_and_meeting_leave_flush_and_chunked_send(
    tmp_path: Path,
) -> None:
    clock = FakeClock(200.0)
    dom = FakeDom(
        ZoomPageState(in_meeting=True, active_speaker="Alice", chat_input_ready=True)
    )
    seg_cfg = VoiceSegmenterConfig(
        min_speech_s=0.1,
        pause_check_s=0.2,
        silence_commit_s=0.4,
        early_chunk_s=0.0,
    )
    adapter = ZoomWebAdapter(
        data_dir=tmp_path,
        dom=dom,
        meeting_key="zoom-42",
        segmenter_config=seg_cfg,
        max_chat_chars=12,
        clock=clock,
    )
    router = RecordingFilesRouter()
    adapter.bind(router)

    adapter.poll_once()
    clock.advance(0.3)
    adapter.push_audio_pcm(_pcm_tone(0.3))

    dom.state = ZoomPageState(
        in_meeting=True, active_speaker="Bob", chat_input_ready=True
    )
    clock.advance(0.1)
    adapter.poll_once()
    assert adapter.active_speaker == ("bob", "Bob")
    clock.advance(0.3)
    adapter.push_audio_pcm(_pcm_tone(0.25))

    clock.advance(0.2)
    ticked = adapter.tick_audio()
    assert [c.speaker_name for c in ticked] == ["Alice"]

    dom.state = ZoomPageState(in_meeting=False)
    clock.advance(0.1)
    adapter.poll_once()
    assert not adapter.in_meeting
    assert len(router.calls) == 2
    assert "[voice] Alice (" in router.calls[0]["text"]
    assert "[voice] Bob (" in router.calls[1]["text"]

    for call in router.calls:
        assert len(call["files"]) == 1
        fname, wav_bytes = call["files"][0]
        assert fname.endswith(".wav")
        assert wav_bytes[:4] == b"RIFF"
        assert not Path(call["file_paths"][0]).exists()

    ext_id = adapter.send("zoom-web", "zoom-42", "alpha beta gamma delta")
    assert ext_id == "zoom-chat-1,zoom-chat-2"
    assert dom.sent == ["alpha beta", "gamma delta"]

    dom.sent.clear()
    dom.fail_on_send_call = 2
    with pytest.raises(PartialDelivery) as exc_info:
        adapter.send("zoom-web", "zoom-42", "first chunk second chunk")
    assert exc_info.value.ext_id == "zoom-chat-3"
    assert dom.sent == ["first chunk"]
