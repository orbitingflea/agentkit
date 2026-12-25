"""Unit and Core/Router integration tests for `ZoomWebAdapter`."""

from __future__ import annotations

import math
import re
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from agentkit.chat._attachments import Attachment
from agentkit.chat._core import Core
from agentkit.chat._router import Router
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._voice_segmenter import (
    AudioClip,
    VoiceSegmenterConfig,
    format_voice_message,
)
from agentkit.chat._zoom_web_audio import PcmAudioCapture
from agentkit.chat._zoom_web_dom import ZoomChatMessage, ZoomPageState
from agentkit.chat.testing import MockRuntime
from agentkit.chat.zoom_web import ZoomWebAdapter, zoom_web_system_prompt


def _pcm_tone(seconds: float, *, amplitude: int = 8000, rate: int = 16_000) -> bytes:
    total = round(seconds * rate)
    return struct.pack(
        f"<{total}h",
        *(
            int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / rate))
            for i in range(total)
        ),
    )


def _pcm_silence(seconds: float, *, rate: int = 16_000) -> bytes:
    return b"\x00\x00" * round(seconds * rate)


class FakeZoomDom:
    def __init__(self, state: ZoomPageState | None = None) -> None:
        self.state = state or ZoomPageState()
        self.sent: list[str] = []
        self.open_chat_calls = 0
        self.fail_on_send_call: int | None = None
        self.closed = False

    def poll_state(self) -> ZoomPageState:
        return self.state

    def open_chat(self) -> bool:
        self.open_chat_calls += 1
        return True

    def send_chat(self, text: str) -> None:
        if self.fail_on_send_call == len(self.sent) + 1:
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


class AudioFileRuntime(MockRuntime):
    max_file_bytes = 10 * 1024 * 1024

    def __init__(
        self, on_turn: Callable[[str, str, Mapping[str, str]], None] | None = None
    ) -> None:
        super().__init__(on_turn=on_turn)
        self.received_files: list[list[tuple[str, bytes]]] = []

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        self.received_files.append([(name, fp.read()) for name, fp in files])
        super().turn(session_id, input_text, env)


def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_prompt_matches_voice_preliminary_template(tmp_path: Path) -> None:
    prompt = zoom_web_system_prompt(tmp_path / "t3.sock")
    sample = format_voice_message(
        AudioClip(
            speaker_id="a",
            speaker_name="Alice",
            wav_bytes=b"",
            duration_s=1.0,
            utterance_id="u-1",
            kind="preliminary",
            chunk_index=1,
        )
    )
    assert "still speaking" in sample and "still speaking" in prompt
    assert "never speak aloud" in prompt


def test_voice_attachments_chat_echo_dynamic_key_and_restart(tmp_path: Path) -> None:
    clock = FakeClock(100.0)
    dom = FakeZoomDom(
        ZoomPageState(
            url="https://app.zoom.us/wc/home", title="Zoom Home", in_meeting=False
        )
    )
    seg_cfg = VoiceSegmenterConfig(
        min_speech_s=0.1, pause_check_s=0.2, silence_commit_s=0.4, early_chunk_s=0.0
    )
    adapter = ZoomWebAdapter(
        dom=dom,
        meeting_key="zoom-home",
        dynamic_meeting_key=True,
        segmenter_config=seg_cfg,
        speaker_hold_seconds=1.0,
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
            actions.post("Line A\nLine B", after=msg_id)

    runtime = AudioFileRuntime(on_turn=on_turn)
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=tmp_path) as router,
    ):
        router_box.append(router)
        adapter.bind(router)
        adapter.poll_once()
        assert not adapter.in_meeting and adapter.push_audio_pcm(_pcm_tone(0.3)) == []

        dom.state = ZoomPageState(
            url="https://app.zoom.us/wc/1234567890/join",
            title="Research Sync",
            in_meeting=True,
            active_speaker="Alice Smith",
            self_name="Zoom Helper",
            chat_messages=(),
            chat_input_ready=False,
        )
        adapter.poll_once()
        assert adapter.meeting_key == "zoom-1234567890"
        assert dom.open_chat_calls == 1
        adapter.poll_once()
        assert dom.open_chat_calls == 1

        dom.state = ZoomPageState(
            url="https://app.zoom.us/wc/1234567890/join",
            title="Research Sync",
            in_meeting=True,
            active_speaker="Alice Smith",
            self_name="Zoom Helper",
            chat_messages=(ZoomChatMessage("c1", "Alice Smith", "Old chat"),),
            chat_input_ready=True,
        )
        adapter.poll_once()
        assert runtime.calls == []

        clock.advance(0.4)
        adapter.push_audio_pcm(_pcm_tone(0.3))
        clock.advance(0.5)
        assert len(adapter.push_audio_pcm(_pcm_silence(0.5))) == 1
        _wait_until(lambda: len(dom.sent) == 1)
        assert dom.sent == ["Line A\nLine B"]
        assert len(runtime.received_files[0]) == 1
        wav_name, wav_bytes = runtime.received_files[0][0]
        assert wav_name.endswith(".wav") and wav_bytes[:4] == b"RIFF"

        dom.state = ZoomPageState(
            url="https://app.zoom.us/wc/1234567890/join",
            title="Research Sync",
            in_meeting=True,
            active_speaker="Alice Smith",
            self_name="Zoom Helper",
            chat_messages=(
                ZoomChatMessage("c1", "Alice Smith", "Old chat"),
                ZoomChatMessage("c2", "Agent", "Line ALine B", is_self=False),
                ZoomChatMessage("c3", "Bob", "Link the paper?"),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        _wait_until(lambda: len(runtime.calls) >= 2)
        assert "[chat] Bob: Link the paper?" in runtime.calls[-1][1]
        assert "Line ALine B" not in runtime.calls[-1][1]

    runtime2 = AudioFileRuntime()
    adapter2 = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-1234567890", segmenter_config=seg_cfg, clock=clock
    )
    with (
        Core(data_dir=tmp_path, adapter=adapter2) as core2,
        Router(core2, runtime=runtime2, data_dir=tmp_path) as router2,
    ):
        adapter2.bind(router2)
        adapter2.poll_once()
        clock.advance(0.4)
        adapter2.push_audio_pcm(_pcm_tone(0.3))
        clock.advance(0.5)
        adapter2.push_audio_pcm(_pcm_silence(0.5))
        _wait_until(lambda: len(runtime2.calls) == 1)
        wav2_name, wav2_bytes = runtime2.received_files[0][0]
        assert wav2_name != wav_name and wav2_bytes[:4] == b"RIFF"


def test_stop_before_run_failed_send_and_partial_delivery() -> None:
    dom = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-42", max_chat_chars=10)
    adapter.stop()
    adapter.run()
    assert dom.closed is True

    dom.fail_on_send_call = 1
    with pytest.raises(RuntimeError):
        adapter.send("zoom-web", "zoom-42", "OK")

    dom.fail_on_send_call = 2
    with pytest.raises(PartialDelivery) as exc_info:
        adapter.send("zoom-web", "zoom-42", "first part second part")
    assert exc_info.value.ext_id == "zoom-chat-1"


def test_rejoin_resets_initial_chat_error_retry_and_capture_start_closes_dom(
    tmp_path: Path,
) -> None:
    dom = FakeZoomDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("chat-item-container-0", "Alice", "old"),),
        )
    )
    runtime = AudioFileRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-static")
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=tmp_path) as router,
    ):
        adapter.bind(router)
        adapter.poll_once()
        assert runtime.calls == []

        dom.state = ZoomPageState(in_meeting=False)
        adapter.poll_once()

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("chat-item-container-0", "Alice", "rejoin history"),
            ),
        )
        adapter.poll_once()
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("chat-item-container-0", "Alice", "rejoin history"),
                ZoomChatMessage("chat-item-container-1", "Bob", "live after rejoin"),
            ),
        )
        adapter.poll_once()
        _wait_until(lambda: len(runtime.calls) == 1)
        assert "live after rejoin" in runtime.calls[0][1]

    runtime_restart = AudioFileRuntime()
    dom_restart = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter_restart = ZoomWebAdapter(dom=dom_restart, meeting_key="zoom-static")
    with (
        Core(data_dir=tmp_path, adapter=adapter_restart) as core_r,
        Router(core_r, runtime=runtime_restart, data_dir=tmp_path) as router_r,
    ):
        adapter_restart.bind(router_r)
        adapter_restart.poll_once()
        dom_restart.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("chat-item-container-0", "Alice", "next week first"),
                ZoomChatMessage("chat-item-container-1", "Bob", "next week second"),
            ),
        )
        adapter_restart.poll_once()
        _wait_until(lambda: len(runtime_restart.calls) >= 1)
        joined = "\n".join(text for _, text, _ in runtime_restart.calls)
        assert "next week first" in joined and "next week second" in joined

    class FlakyRouter:
        def __init__(self) -> None:
            self.seen: list[str] = []
            self.failed_once = False

        def on_message(self, _p: str, _k: str, text: str, **_opts: object) -> None:
            if not self.failed_once and "first" in text:
                self.failed_once = True
                raise RuntimeError("transient T3 outage")
            self.seen.append(text)

        def ingest_message(self, _p: str, _k: str, text: str, **_opts: object) -> None:
            self.seen.append(text)

    dom2 = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    flaky = FlakyRouter()
    adapter2 = ZoomWebAdapter(dom=dom2, meeting_key="zoom-flaky")
    adapter2.bind(flaky)
    adapter2.poll_once()
    dom2.state = ZoomPageState(
        in_meeting=True,
        chat_input_ready=True,
        chat_messages=(
            ZoomChatMessage("m1", "Alice", "first"),
            ZoomChatMessage("m2", "Bob", "second"),
        ),
    )
    adapter2.poll_once()
    assert flaky.seen == ["[chat] Bob: second"]
    adapter2.poll_once()
    assert flaky.seen == ["[chat] Bob: second", "[chat] Alice: first"]

    class UnknownDom(FakeZoomDom):
        def send_chat(self, text: str) -> None:
            raise DeliveryUnknown(RuntimeError("timeout after enter"))

    unknown_dom = UnknownDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    unknown_router = FlakyRouter()
    adapter3 = ZoomWebAdapter(dom=unknown_dom, meeting_key="zoom-u")
    adapter3.bind(unknown_router)
    adapter3.poll_once()
    with pytest.raises(DeliveryUnknown):
        adapter3.send("zoom-web", "zoom-u", "maybe posted")
    unknown_dom.state = ZoomPageState(
        in_meeting=True,
        chat_input_ready=True,
        chat_messages=(ZoomChatMessage("u1", "Agent", "maybe posted", is_self=False),),
    )
    adapter3.poll_once()
    assert unknown_router.seen == []

    bad_cap = PcmAudioCapture(["/nonexistent-parec-bin"], on_pcm=lambda _b: None)
    dom4 = FakeZoomDom(ZoomPageState(in_meeting=True))
    adapter4 = ZoomWebAdapter(dom=dom4, audio_capture=bad_cap)
    with pytest.raises(FileNotFoundError):
        adapter4.run()
    assert dom4.closed is True
