"""Unit and Core/Router integration tests for `ZoomWebAdapter`."""

from __future__ import annotations

import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from support.audio import has_ffmpeg_aac, silence, tone
from support.chat import HearingRuntime, chat, wait_until

from agentkit.chat._core import Core
from agentkit.chat._router import Ingested, Router
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat._zoom_web_audio import PcmAudioCapture
from agentkit.chat._zoom_web_dom import ZoomChatMessage, ZoomPageState
from agentkit.chat.zoom_web import ZoomWebAdapter


class FakeZoomDom:
    def __init__(self, state: ZoomPageState | None = None) -> None:
        self.state = state or ZoomPageState()
        self.sent: list[str] = []
        self.open_chat_calls = 0
        self.fail_on_send_call: int | None = None

    def poll_state(self) -> ZoomPageState:
        return self.state

    def open_chat(self) -> bool:
        self.open_chat_calls += 1
        return True

    def send_chat(self, text: str) -> None:
        if self.fail_on_send_call == len(self.sent) + 1:
            raise RuntimeError("simulated send failure")
        self.sent.append(text)


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def poll(adapter: ZoomWebAdapter) -> None:
    adapter.poll_once()
    adapter.tick_audio()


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

    runtime = HearingRuntime(on_turn=on_turn)
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=tmp_path) as router,
    ):
        router_box.append(router)
        adapter.bind(router)
        poll(adapter)
        adapter.push_audio_pcm(tone(0.3))
        adapter.flush_audio()
        assert core.list_threads("zoom-web") == []

        dom.state = ZoomPageState(
            url="https://app.zoom.us/wc/1234567890/join",
            title="Research Sync",
            in_meeting=True,
            active_speaker="Alice Smith",
            self_name="Zoom Helper",
            chat_messages=(),
            chat_input_ready=False,
        )
        poll(adapter)
        assert dom.open_chat_calls == 1
        poll(adapter)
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
        poll(adapter)
        assert runtime.calls == []

        clock.advance(0.4)
        adapter.push_audio_pcm(tone(0.3))
        clock.advance(0.5)
        adapter.push_audio_pcm(silence(0.5))
        adapter.tick_audio()
        wait_until(lambda: len(dom.sent) == 1)
        assert core.find_thread_by_key("zoom-web", "zoom-1234567890") is not None
        assert dom.sent == ["Line A\nLine B"]
        assert len(runtime.audio) == 1
        audio_name, audio_bytes = runtime.audio[0]
        if has_ffmpeg_aac():
            assert audio_name.endswith(".m4a") and audio_bytes[4:8] == b"ftyp"
        else:
            assert audio_name.endswith(".wav") and audio_bytes[:4] == b"RIFF"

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
        poll(adapter)
        wait_until(lambda: len(runtime.calls) >= 2)
        assert "[chat] Bob: Link the paper?" in runtime.calls[-1][1]
        assert "Line ALine B" not in runtime.calls[-1][1]

    runtime2 = HearingRuntime()
    adapter2 = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-1234567890", segmenter_config=seg_cfg, clock=clock
    )
    with (
        Core(data_dir=tmp_path, adapter=adapter2) as core2,
        Router(core2, runtime=runtime2, data_dir=tmp_path) as router2,
    ):
        adapter2.bind(router2)
        poll(adapter2)
        clock.advance(0.4)
        adapter2.push_audio_pcm(tone(0.3))
        clock.advance(0.5)
        adapter2.push_audio_pcm(silence(0.5))
        adapter2.tick_audio()
        wait_until(lambda: len(runtime2.calls) == 1)
        if has_ffmpeg_aac():
            assert runtime2.audio[0][0].endswith(".m4a")
            assert runtime2.audio[0][1][4:8] == b"ftyp"
        else:
            assert runtime2.audio[0][0].endswith(".wav")
            assert runtime2.audio[0][1][:4] == b"RIFF"


def test_a_slow_post_stops_neither_the_audio_nor_the_page(tmp_path: Path) -> None:
    posting, go_on = threading.Event(), threading.Event()

    class SlowDom(FakeZoomDom):
        def send_chat(self, text: str) -> None:
            posting.set()
            assert go_on.wait(30)

    chat_line = ZoomChatMessage("c1", "Alice", "Hello")
    dom = SlowDom(ZoomPageState(in_meeting=True, chat_messages=(chat_line,)))
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1")
    with chat(tmp_path, adapter, HearingRuntime()) as (core, router):
        adapter.bind(router)
        poll(adapter)
        post = threading.Thread(target=core.post, args=("zoom-web", "zoom-1", "Hi"))
        post.start()
        assert posting.wait(10)
        dom.state = ZoomPageState(in_meeting=True, active_speaker="Bob")
        adapter.poll_once()
        adapter.push_audio_pcm(tone(0.6))
        adapter.poll_once()
        dom.state = ZoomPageState()
        adapter.poll_once()
        assert post.is_alive()
        go_on.set()
        post.join(10)
        adapter.tick_audio()
        assert "Bob" in core.list_messages("zoom-web", "zoom-1")[-1].text


def test_stop_before_run_failed_send_and_partial_delivery() -> None:
    dom = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-42", max_chat_chars=10)
    stop = threading.Event()
    stop.set()
    adapter.run(stop)

    dom.fail_on_send_call = 1
    with pytest.raises(RuntimeError):
        adapter.send("zoom-web", "zoom-42", "OK")

    dom.fail_on_send_call = 2
    with pytest.raises(PartialDelivery) as exc_info:
        adapter.send("zoom-web", "zoom-42", "first part second part")
    assert exc_info.value.ext_id.startswith("call-chat-")


def test_rejoin_resets_initial_chat_and_a_failed_message_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dom = FakeZoomDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("chat-item-container-0", "Alice", "old"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-static")
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=tmp_path) as router,
    ):
        adapter.bind(router)
        poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(in_meeting=False)
        poll(adapter)

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("rejoin-0", "Alice", "rejoin history"),),
        )
        poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("rejoin-0", "Alice", "rejoin history"),
                ZoomChatMessage("chat-item-container-1", "Bob", "live after rejoin"),
            ),
        )
        poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "live after rejoin" in runtime.calls[0][1]

    runtime_restart = HearingRuntime()
    dom_restart = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter_restart = ZoomWebAdapter(dom=dom_restart, meeting_key="zoom-static")
    with (
        Core(data_dir=tmp_path, adapter=adapter_restart) as core_r,
        Router(core_r, runtime=runtime_restart, data_dir=tmp_path) as router_r,
    ):
        adapter_restart.bind(router_r)
        poll(adapter_restart)
        dom_restart.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("next-0", "Alice", "next week first"),
                ZoomChatMessage("next-1", "Bob", "next week second"),
            ),
        )
        poll(adapter_restart)

        def is_told(part: str) -> bool:
            return any(part in text for _, text, _ in list(runtime_restart.calls))

        wait_until(lambda: is_told("next week first") and is_told("next week second"))

    dom2 = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter2 = ZoomWebAdapter(dom=dom2, meeting_key="zoom-flaky")
    with chat(tmp_path / "flaky", adapter2, HearingRuntime()) as (core2, router2):
        store, failures = router2.ingest_message, [RuntimeError("disk is busy")]

        def flaky_store(*args: Any, **opts: Any) -> Ingested:
            if "first" in args[2] and failures:
                raise failures.pop()
            return store(*args, **opts)

        monkeypatch.setattr(router2, "ingest_message", flaky_store)
        adapter2.bind(router2)
        history = ZoomChatMessage("m0", "Alice", "first of all, hello")
        dom2.state = ZoomPageState(
            in_meeting=True, chat_input_ready=True, chat_messages=(history,)
        )
        poll(adapter2)
        poll(adapter2)
        assert not failures and core2.list_threads("zoom-web") == []
        failures.append(RuntimeError("disk is busy"))
        dom2.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("m1", "Alice", "first"),
                ZoomChatMessage("m2", "Bob", "second"),
            ),
        )
        for _ in range(3):
            poll(adapter2)
        stored = [msg.text for msg in core2.list_messages("zoom-web", "zoom-flaky")]
        assert stored == ["[chat] Bob: second", "[chat] Alice: first"]

    class UnknownDom(FakeZoomDom):
        def send_chat(self, text: str) -> None:
            raise DeliveryUnknown(RuntimeError("timeout after enter"))

    unknown_dom = UnknownDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    adapter3 = ZoomWebAdapter(dom=unknown_dom, meeting_key="zoom-u")
    with chat(tmp_path / "unknown", adapter3, HearingRuntime()) as (core3, router3):
        adapter3.bind(router3)
        poll(adapter3)
        with pytest.raises(DeliveryUnknown):
            adapter3.send("zoom-web", "zoom-u", "maybe posted")
        unknown_dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("u1", "Agent", "maybe posted"),),
        )
        poll(adapter3)
        assert core3.list_threads("zoom-web") == []


def test_a_capture_that_cannot_start_ends_the_run() -> None:
    capture = PcmAudioCapture(["/nonexistent-parec-bin"], on_pcm=lambda _pcm: None)
    adapter = ZoomWebAdapter(dom=FakeZoomDom(ZoomPageState(in_meeting=True)))
    with pytest.raises(FileNotFoundError):
        adapter.run(threading.Event(), capture)


def test_chat_on_the_page_is_stored_once_through_a_rejoin_and_a_restart(
    tmp_path: Path,
) -> None:
    shown = ZoomPageState(
        in_meeting=True,
        chat_input_ready=True,
        chat_messages=(ZoomChatMessage("msg-guid-1", "Alice", "Hello"),),
    )
    for polls in ((shown, ZoomPageState(), shown), (shown,)):
        dom = FakeZoomDom()
        adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1")
        with chat(tmp_path, adapter, HearingRuntime()) as (core, router):
            adapter.bind(router)
            for dom.state in polls:
                poll(adapter)
            assert len(core.list_messages("zoom-web", "zoom-1")) == 1


def test_speech_that_waits_at_shutdown_is_saved_and_delivered_later(
    tmp_path: Path,
) -> None:
    class AwayRuntime(HearingRuntime):
        def turn(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("T3 is away")

    dom = FakeZoomDom(ZoomPageState(in_meeting=True, active_speaker="Alice"))
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1")
    stop = threading.Event()
    with chat(tmp_path, adapter, AwayRuntime()) as (core, router):
        adapter.bind(router)
        running = threading.Thread(target=adapter.run, args=(stop,))
        running.start()
        wait_until(lambda: dom.open_chat_calls > 0)
        for dom.state in (
            ZoomPageState(in_meeting=True, active_speaker=name)
            for name in ("Bob", "Carol", "Dan")
        ):
            poll(adapter)
            adapter.push_audio_pcm(tone(0.6))
        stop.set()
        running.join(5)
        assert len(core.list_messages("zoom-web", "zoom-1")) == 3

    runtime = HearingRuntime()
    with chat(tmp_path, ZoomWebAdapter(dom=dom, meeting_key="zoom-1"), runtime):
        wait_until(lambda: len(runtime.audio) == 3)


def test_the_end_of_the_meeting_delivers_the_last_words_and_stops(
    tmp_path: Path,
) -> None:
    is_sending, can_send = threading.Event(), threading.Event()
    stop = threading.Event()

    texts: list[str] = []

    def on_turn(_session_id: str, text: str, _env: object) -> None:
        texts.append(text)
        is_sending.set()
        assert can_send.wait(5)

    live = ZoomPageState(in_meeting=True, chat_input_ready=True)
    dom = FakeZoomDom(live)
    runtime = HearingRuntime(on_turn)
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1", poll_interval=0.02)
    with chat(tmp_path, adapter, runtime) as (_, router):
        adapter.bind(router)
        poll(adapter)
        running = threading.Thread(target=adapter.run, args=(stop,))
        running.start()
        try:
            adapter.push_audio_pcm(tone(0.6))
            dom.state = replace(
                live,
                has_ended=True,
                chat_messages=(ZoomChatMessage("c1", "Alice", "bye"),),
            )
            assert is_sending.wait(5)
            running.join(0.3)
            assert running.is_alive()
            can_send.set()
            running.join(5)
            assert not running.is_alive()
        finally:
            can_send.set()
            stop.set()
            running.join(5)
        assert len(runtime.audio) == 1
        assert "[chat] Alice: bye" in "".join(texts)


def test_meeting_end_saves_final_chat_after_controls_disappear(
    tmp_path: Path,
) -> None:
    live = ZoomPageState(in_meeting=True, chat_input_ready=True)
    dom = FakeZoomDom(live)
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1", poll_interval=0.02)
    stop = threading.Event()
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router)
        poll(adapter)
        running = threading.Thread(target=adapter.run, args=(stop,))
        running.start()
        try:
            dom.state = ZoomPageState(
                in_meeting=False,
                has_ended=True,
                chat_messages=(ZoomChatMessage("c-last", "Alice", "see you tomorrow"),),
            )
            running.join(5)
            assert not running.is_alive()
        finally:
            stop.set()
            running.join(5)
        stored = [m.text for m in core.list_messages("zoom-web", "zoom-1")]
        assert stored == ["[chat] Alice: see you tomorrow"]
        assert any("see you tomorrow" in text for _, text, _ in runtime.calls)


def test_meeting_end_after_transient_missing_controls_wakes_final_chat(
    tmp_path: Path,
) -> None:
    dom = FakeZoomDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1")
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router)
        poll(adapter)
        dom.state = ZoomPageState(in_meeting=False, has_ended=False)
        poll(adapter)
        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=True,
            chat_messages=(ZoomChatMessage("c-final", "Alice", "wrapping up"),),
        )
        poll(adapter)
        wait_until(lambda: any("wrapping up" in text for _, text, _ in runtime.calls))
        stored = [m.text for m in core.list_messages("zoom-web", "zoom-1")]
        assert stored == ["[chat] Alice: wrapping up"]


def test_require_in_meeting_false_reload_resets_live_chat_and_preserves_initial_join(
    tmp_path: Path,
) -> None:
    dom = FakeZoomDom(
        ZoomPageState(
            in_meeting=False,
            chat_messages=(ZoomChatMessage("dom-init-0", "Alice", "initial history"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1", require_in_meeting=False)
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router)
        poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-init-0", "Alice", "initial history"),
                ZoomChatMessage("dom-live-1", "Bob", "first live message"),
            ),
        )
        poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "first live message" in runtime.calls[0][1]

        dom.state = ZoomPageState(in_meeting=False, has_ended=False)
        poll(adapter)

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-reload-0", "Alice", "initial history"),
                ZoomChatMessage("dom-reload-1", "Bob", "first live message"),
            ),
        )
        poll(adapter)
        assert len(runtime.calls) == 1

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-reload-0", "Alice", "initial history"),
                ZoomChatMessage("dom-reload-1", "Bob", "first live message"),
                ZoomChatMessage("dom-reload-2", "Carol", "live after reload"),
            ),
        )
        poll(adapter)
        wait_until(lambda: len(runtime.calls) == 2)
        assert "live after reload" in runtime.calls[1][1]

        dom.state = ZoomPageState(in_meeting=False, has_ended=False)
        poll(adapter)
        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=True,
            chat_messages=(ZoomChatMessage("dom-final-3", "Dan", "final message"),),
        )
        poll(adapter)
        wait_until(lambda: len(runtime.calls) == 3)
        assert "final message" in runtime.calls[2][1]
        msgs = core.list_messages("zoom-web", "zoom-1")
        assert [m.addressed for m in msgs] == [False, True, False, False, True, True]

    dom2 = FakeZoomDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before reload"),),
        )
    )
    runtime2 = HearingRuntime()
    adapter2 = ZoomWebAdapter(dom=dom2, meeting_key="zoom-2", require_in_meeting=False)
    with chat(tmp_path / "stay-out", adapter2, runtime2) as (core2, router2):
        adapter2.bind(router2)
        poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(in_meeting=False, has_ended=False)
        poll(adapter2)

        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("r0", "Alice", "before reload"),),
        )
        poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before reload"),
                ZoomChatMessage("r1", "Bob", "live while controls hidden"),
            ),
        )
        poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 1)
        assert "live while controls hidden" in runtime2.calls[0][1]

        dom2.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before reload"),
                ZoomChatMessage("r1", "Bob", "live while controls hidden"),
                ZoomChatMessage("r2", "Carol", "live when controls return"),
            ),
        )
        poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 2)
        assert "live when controls return" in runtime2.calls[1][1]
        msgs2 = core2.list_messages("zoom-web", "zoom-2")
        assert [m.addressed for m in msgs2] == [False, False, True, True]


def test_concurrent_tick_and_flush_serialize_waiting_chat_and_room_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = ZoomPageState(
        in_meeting=True,
        chat_input_ready=True,
        chat_messages=(
            ZoomChatMessage("m1", "Alice", "hello"),
            ZoomChatMessage("m2", "Bob", "world"),
        ),
    )
    dom = FakeZoomDom(state)
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1", dynamic_meeting_key=True)
    with chat(tmp_path, adapter, HearingRuntime()) as (core, router):
        adapter.bind(router)
        orig_ingest = router.ingest_message
        entered = threading.Event()
        release = threading.Event()
        in_flight = 0
        max_concurrent = 0
        guard = threading.Lock()

        def slow_ingest(*args: Any, **kwargs: Any) -> Ingested:
            nonlocal in_flight, max_concurrent
            with guard:
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
            entered.set()
            assert release.wait(5.0)
            try:
                return orig_ingest(*args, **kwargs)
            finally:
                with guard:
                    in_flight -= 1

        monkeypatch.setattr(router, "ingest_message", slow_ingest)
        adapter.poll_once()
        adapter.poll_once()

        t_tick = threading.Thread(target=adapter.tick_audio)
        t_tick.start()
        assert entered.wait(5.0)

        t_flush = threading.Thread(target=adapter.flush_audio)
        t_flush.start()
        dom.state = ZoomPageState(
            url="https://app.zoom.us/wc/999888777/join",
            title="Next Room",
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=state.chat_messages,
        )
        adapter.poll_once()
        release.set()
        t_tick.join(timeout=5.0)
        t_flush.join(timeout=5.0)
        assert not t_tick.is_alive() and not t_flush.is_alive()
        assert max_concurrent == 1
        msgs = core.list_messages("zoom-web", "zoom-1")
        assert len(msgs) == 2
