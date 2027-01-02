"""Meetings through restarts, lost replies, late events, and failed joins."""

from __future__ import annotations

import base64
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee, ended, event, receiver, speech
from support.audio import fake_ffmpeg_m4a, tone
from support.chat import chat, wait_until

from agentkit.chat._core import Core
from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._router import Router
from agentkit.chat._runtime_port import Attachment
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.testing import MockRuntime

URL = "https://meet.google.com/abc-defg-hij"


class GatedRuntime(MockRuntime):
    """Takes attachments, and holds every turn while `gate` is closed."""

    max_file_bytes = 10_000_000

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()
        self.in_turn = threading.Event()
        self.fails = False

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        del files
        self.in_turn.set()
        assert self.gate.wait(10)
        if self.fails:
            raise RuntimeError("T3 is away")
        super().turn(session_id, input_text, env)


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


def speak_until_named(adapter: MeetingAdapter, core: Core) -> None:
    def is_named() -> bool:
        adapter.handle_audio_frame(speech("p_bob"))
        adapter.flush_all()
        return "[voice] Bob" in texts(core)[-1]

    wait_until(is_named)


def test_speaker_names_and_own_name_survive_a_restart(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, _, _):
        adapter.join_meeting(URL, bot_name="Research  Bot")
    saved = attendee.created_bots[0]["metadata"]
    attendee.names = [("p_alice", "Alice"), ("p_bob", "Bob")]

    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        speak_until_named(adapter, core)

        adapter.send("meeting", "bot_1", "On it")
        echo = event("chat_messages.update", sender_name="Research Bot", text="On it")
        adapter.handle_webhook(echo | {"bot_metadata": saved})
        assert not any("[chat]" in text for text in texts(core))


def test_speaker_names_are_asked_for_again_after_a_failure(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentkit.chat.meeting._NAMES_RETRY_S", 0.05)
    attendee.names, attendee.names_fail = [("p_bob", "Bob")], True
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_bob"))
        adapter.flush_all()
        assert "Bob" not in texts(core)[-1]

        attendee.names_fail = False
        speak_until_named(adapter, core)


def test_a_failed_part_keeps_the_parts_before_it(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        attendee.chat_statuses.extend([200, 400])
        with pytest.raises(PartialDelivery):
            core.post("meeting", "bot_1", "firstpart secondpart")
        assert texts(core) == ["firstpart secondpart"]


def test_a_server_error_leaves_the_outcome_unknown(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, _, _):
        adapter.join_meeting(URL)
        for before in ([], [200]):
            attendee.chat_statuses.extend([*before, 502])
            with pytest.raises(DeliveryUnknown) as unknown:
                adapter.send("meeting", "bot_1", "firstpart secondpart")
            assert bool(unknown.value.visible_ext_id) is bool(before)


def test_late_events_do_not_reopen_a_meeting_that_closes(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.gate.clear()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        failure = ended(state="fatal_error")
        closing = [
            threading.Thread(target=adapter.handle_webhook, args=(failure,))
            for _ in range(3)
        ]
        for thread in closing:
            thread.start()
        assert runtime.in_turn.wait(5)
        adapter.handle_audio_frame(speech())
        adapter.tick()
        runtime.gate.set()
        for thread in closing:
            thread.join(10)
        adapter.handle_audio_frame(speech())
        adapter.flush_all()

        assert sum("[meeting] Bot failed" in text for text in texts(core)) == 1
        assert sum("[voice]" in text for text in texts(core)) == 1
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


def test_the_last_words_reach_the_same_session_before_it_joins_again(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.gate.clear()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, _, _):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_webhook(event("chat_messages.update", id="m1", text="Hello"))
        assert runtime.in_turn.wait(5)
        adapter.handle_audio_frame(speech())
        adapter.handle_webhook(ended())
        threading.Timer(0.2, runtime.gate.set).start()
        adapter.join_meeting(URL, session_id=sid)

        assert {call[0] for call in runtime.calls} == {sid}
        assert "[voice]" in runtime.calls[-1][1]


def test_a_slow_answer_about_names_holds_up_no_audio(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = threading.Event()

    def slow_names(_client: AttendeeClient, _bot_id: str) -> dict[str, str]:
        assert answer.wait(30)
        return {}

    monkeypatch.setattr(AttendeeClient, "participant_names", slow_names)
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        adapter.flush_all()
        assert "[voice]" in texts(core)[0]
        answer.set()


def test_last_messages_that_cannot_be_delivered_do_not_stop_the_next_meeting(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.fails = True
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, router):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_webhook(event("chat_messages.update", id="m1", text="Hello"))
        adapter.handle_webhook(ended())
        joined = adapter.join_meeting(URL, session_id=sid)
        [sub] = router.subscriptions_for(sid)
        found = core.find_thread_by_id(sub.thread_id)
        assert found is not None and found[1].key == joined["bot_id"] == "bot_2"


def test_a_failed_last_turn_is_tried_again_after_a_restart(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.fails = True
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_audio_frame(speech())
        adapter.handle_webhook(ended())
        assert "[voice]" in texts(core)[0]
    assert not runtime.calls

    runtime.fails = False
    with meeting(tmp_path / "data", attendee, runtime):
        wait_until(lambda: len(runtime.calls) == 1)
        assert runtime.calls[0][0] == sid and "[voice]" in runtime.calls[0][1]


def test_a_bot_that_cannot_be_bound_is_called_back(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, _, router):

        def lose_session(*args: object, **kwargs: object) -> None:
            raise ValueError("session_id already bound")

        monkeypatch.setattr(router, "bind_thread", lose_session)
        with pytest.raises(ValueError, match="already bound"):
            adapter.join_meeting(URL, session_id="s-1")
        assert attendee.left == ["bot_1"]


def test_a_token_that_is_not_ascii_is_refused(sock_dir: Path) -> None:
    with (
        receiver(sock_dir / "m.sock") as server,
        pytest.raises(urllib.error.HTTPError) as refused,
    ):
        url = f"http://127.0.0.1:{server.webhook_port}/hook?token=%C3%A9"
        urllib.request.urlopen(url, data=b"{}", timeout=5)
    assert refused.value.code == 403


def test_flush_all_waits_for_closing_meeting_to_save_final_clip_and_close(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoding_started = threading.Event()
    release_encode = threading.Event()
    flush_done = threading.Event()

    def slow_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        encoding_started.set()
        assert release_encode.wait(5)
        return fake_ffmpeg_m4a(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", slow_ffmpeg)
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        closer = threading.Thread(
            target=adapter.handle_webhook, args=(ended(),), daemon=True
        )
        closer.start()
        try:
            assert encoding_started.wait(2)
            flusher = threading.Thread(
                target=lambda: (adapter.flush_all(), flush_done.set()), daemon=True
            )
            flusher.start()
            assert not flush_done.wait(0.15)
            release_encode.set()
            assert flush_done.wait(2)
            flusher.join(2)
        finally:
            release_encode.set()
            closer.join(2)
        assert any("[voice]" in text for text in texts(core))
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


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
        tmp_path / "data", attendee, GatedRuntime(), voice_config=voice_cfg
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
        tmp_path / "data", attendee, GatedRuntime(), voice_config=voice_cfg
    ) as (adapter, core, _):
        adapter.join_meeting(URL)
        for _ in range(50):
            adapter.handle_audio_frame(burst)
        adapter.flush_all()
        stored = sum("[voice]" in text for text in texts(core))
        assert 1 <= stored <= 32


def test_close_retry_succeeds_after_store_or_close_error(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    runtime = GatedRuntime()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, router):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_audio_frame(speech())

        real_ingest = router.ingest_message
        fail_ingest = True

        def flaky_ingest(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_ingest
            if fail_ingest:
                fail_ingest = False
                raise OSError("temporary store failure")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", flaky_ingest)
        with pytest.raises(OSError, match="temporary store failure"):
            adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        real_on_close = core.on_close
        fail_close = True

        def flaky_close(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_close
            if fail_close:
                fail_close = False
                raise OSError("temporary close failure")
            return real_on_close(*args, **kwargs)

        monkeypatch.setattr(core, "on_close", flaky_close)
        with pytest.raises(OSError, match="temporary close failure"):
            adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        stored = texts(core, "bot_1")
        assert sum("[voice]" in text for text in stored) == 1
        assert sum("[meeting] Bot failed" in text for text in stored) == 1
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"
        assert adapter.join_meeting(URL, session_id=sid)["bot_id"] == "bot_2"
