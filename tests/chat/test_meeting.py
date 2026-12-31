"""End-to-end tests for AttendeeClient, MeetingAdapter, receiver, and join CLI."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee, ended, event, receiver, speech
from support.audio import fake_ffmpeg_m4a, has_ffmpeg_aac
from support.chat import chat, wait_until
from support.t3_server import FakeT3, make_t3_runtime
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._types import DeliveryUnknown
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter, cli_entrypoint

MEET_URL = "https://meet.google.com/abc-defg-hij"


def make_adapter(base_url: str, **options: Any) -> MeetingAdapter:
    return MeetingAdapter(
        client=AttendeeClient(base_url=base_url, api_key="att-secret", timeout=5),
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        **options,
    )


def test_attendee_client_zoom_obf_vs_google_meet_guest(attendee: FakeAttendee) -> None:
    client = AttendeeClient(base_url=attendee.base_url, api_key="att-secret")
    for url in ("https://us05web.zoom.us/j/12345", MEET_URL):
        client.create_bot(
            url,
            bot_name="MeetBot",
            webhook_url="https://meet.example.com/hook",
            websocket_url="wss://meet.example.com/ws",
            zoom_oauth_connection_user_id="z_user_1",
        )
    zoom_req, gmeet_req = attendee.created_bots
    assert zoom_req["recording_settings"] == {"format": "none"}
    assert zoom_req["zoom_settings"] == {
        "onbehalf_token": {"zoom_oauth_connection_user_id": "z_user_1"}
    }
    assert "zoom_settings" not in gmeet_req
    audio = gmeet_req["websocket_settings"]["per_participant_audio"]
    assert audio["sample_rate"] == 16000


def test_join_audio_chat_echo_and_close_end_to_end(
    attendee: FakeAttendee,
    fake: FakeT3,
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = make_t3_runtime(fake)
    existing_tid = runtime.start("existing")
    monkeypatch.setenv("T3CODE_THREAD_ID", existing_tid)
    adapter = make_adapter(
        attendee.base_url,
        zoom_oauth_connection_user_id="z_user_1",
        voice_config=VoiceSegmenterConfig(
            min_speech_s=0.3, pause_check_s=0.25, silence_commit_s=0.5
        ),
        turn_endpoint_fn=runtime.client.detect_voice_turn_endpoint,
    )
    control = sock_dir / "meeting.sock"

    with chat(tmp_path / "data", adapter, runtime) as (core, router):
        adapter.bind(router, validate_session=runtime.validate_session)
        with receiver(
            control,
            on_webhook=adapter.handle_webhook,
            on_audio_frame=adapter.handle_audio_frame,
            on_tick=adapter.tick,
            on_control=adapter.handle_control_command,
            tick_interval=0.05,
        ) as server:
            base = f"http://127.0.0.1:{server.webhook_port}"
            with urllib.request.urlopen(f"{base}/healthz", timeout=5) as resp:
                assert resp.read() == b"ok"

            def post_hook(payload: dict[str, Any], tok: str = "tok") -> None:
                body = json.dumps(payload).encode()
                url = f"{base}/hook?token={tok}"
                urllib.request.urlopen(url, data=body, timeout=5).close()

            def join(url: str, *flags: str) -> int:
                return cli_entrypoint(["join", url, "--socket", str(control), *flags])

            assert join(MEET_URL, "--title", "Research Sync") == 0
            with pytest.raises(urllib.error.HTTPError, match="403"):
                post_hook(event("chat_messages.update"), tok="wrong")
            post_hook(
                event(
                    "participant_events.join_leave",
                    participant_uuid="p_alice",
                    participant_name="Alice",
                )
            )
            question = event(
                "chat_messages.update",
                id="m_human_1",
                sender_name="Alice",
                sender_uuid="p_alice",
                text="Can MeetBot check the paper?",
            )
            post_hook(question)
            post_hook(question)
            wait_until(lambda: len(fake.commands("message.dispatch")) >= 1)
            [told] = fake.commands("message.dispatch")
            assert "[chat] Alice: Can MeetBot check the paper?" in told["text"]

            sent = adapter.send("meeting", "bot_1", "Sure, checking now.")
            assert sent.startswith("call-chat-")
            assert attendee.sent_chats == [
                ("bot_1", {"message": "Sure, checking now.", "to": "everyone"})
            ]
            post_hook(
                event(
                    "chat_messages.update",
                    id="m_echo_1",
                    sender_name="MeetBot",
                    sender_uuid="p_bot",
                    text="Sure, checking now.",
                )
            )

            audio_url = f"ws://127.0.0.1:{server.websocket_port}/ws"
            with (
                ws_connect(f"{audio_url}?token=wrong") as ws,
                pytest.raises(ConnectionClosed),
            ):
                ws.recv(timeout=5)
            with ws_connect(f"{audio_url}?token=tok") as ws:
                ws.send("not json")
                ws.send(json.dumps(speech()))
                wait_until(
                    lambda: any(
                        cmd["attachments"] for cmd in fake.commands("message.dispatch")
                    )
                )
            voice = fake.commands("message.dispatch")[-1]
            assert voice["threadId"] == existing_tid
            assert "[voice] Alice" in voice["text"]
            [clip] = voice["attachments"]
            if has_ffmpeg_aac():
                assert clip["name"].endswith(".m4a")
                assert clip["mimeType"] == "audio/mp4"
                assert fake.uploads[clip["id"]][4:8] == b"ftyp"
            else:
                assert clip["name"].endswith(".wav")
                assert clip["mimeType"] == "audio/wav"
                assert fake.uploads[clip["id"]][:4] == b"RIFF"
            assert fake.turn_endpoint_audios
            assert fake.turn_endpoint_audios[0][:4] == b"RIFF"

            post_hook(ended())
            [thread] = core.list_threads("meeting")
            assert thread.status == "done"
            texts = [msg.text for msg in core.list_messages("meeting", "bot_1")]
            assert sum("Can MeetBot check the paper?" in text for text in texts) == 1
            assert not any("Sure, checking now." in text for text in texts)

            assert join("https://us05web.zoom.us/j/987654321", "--new-thread") == 0
            assert "zoom_settings" in attendee.created_bots[1]
            with pytest.raises(ValueError, match="unsupported meeting control command"):
                adapter.handle_control_command("", "leave", {})


def test_meeting_restart_recovery_rejoin_autotitle_and_delivery_errors(
    attendee: FakeAttendee, fake: FakeT3, tmp_path: Path
) -> None:
    runtime = make_t3_runtime(fake)
    sid = runtime.start("existing")
    adapter = make_adapter(attendee.base_url)
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router, validate_session=runtime.validate_session)
        assert adapter.join_meeting(MEET_URL, session_id=sid)["bot_id"] == "bot_1"
        thread = core.find_thread_by_key("meeting", "bot_1")
        assert thread is not None and thread.title_auto == 0
        with pytest.raises(ValueError, match="already bound"):
            adapter.join_meeting("https://meet.google.com/xyz-uvwx-yz", session_id=sid)
        assert len(attendee.created_bots) == 1

        # Meeting chat is non-editable, so similar follow-up posts must not fail.
        asked = router.ingest_message("meeting", "bot_1", "[chat] Alice: Question?")
        router.wake(thread.id, sync=True)
        answer = "Here is a detailed answer about the meeting topic. " * 4
        first = router.post_for(
            "meeting", thread.id, sid, answer, after=asked.message.id
        )
        router.post_for("meeting", thread.id, sid, answer, after=first)

        unreachable = make_adapter("http://127.0.0.1:1")
        with pytest.raises(DeliveryUnknown):
            unreachable.send("meeting", "bot_1", "short")

    adapter = make_adapter(attendee.base_url)
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router, validate_session=runtime.validate_session)
        adapter.handle_webhook(
            event("chat_messages.update", sender_name="Bob", text="Still here?")
        )
        assert "Still here?" in core.list_messages("meeting", "bot_1")[-1].text
        adapter.handle_webhook(ended())
        rejoined = adapter.join_meeting(MEET_URL, session_id=sid, title="Followup")
        assert rejoined["bot_id"] == "bot_2"
        thread = core.find_thread_by_key("meeting", "bot_2")
        assert thread is not None
        assert thread.title == "Followup" and thread.title_auto is None

        # A bot that fails to join notifies the bound T3 thread before closing.
        adapter.handle_webhook(
            ended(
                "bot_2",
                "fatal_error",
                event_type="could_not_join_meeting",
                event_sub_type="waiting_room_timeout",
            )
        )
        wait_until(
            lambda: any(
                "waiting_room_timeout" in cmd["text"]
                for cmd in fake.commands("message.dispatch")
            )
        )
        assert {found.status for found in core.list_threads("meeting")} == {"done"}


def test_meeting_tick_endpoint_probe_does_not_block_audio_frames(
    attendee: FakeAttendee, fake: FakeT3, tmp_path: Path
) -> None:
    started, release, probe_done, finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def slow_probe(_wav: bytes) -> bool:
        started.set()
        release.wait(5)
        probe_done.set()
        return True

    runtime = make_t3_runtime(fake)
    adapter = make_adapter(
        attendee.base_url,
        voice_config=VoiceSegmenterConfig(
            min_speech_s=0.2, pause_check_s=0.25, silence_commit_s=2.0
        ),
        turn_endpoint_fn=slow_probe,
    )
    with chat(tmp_path, adapter, runtime) as (_core, router):
        adapter.bind(router, validate_session=runtime.validate_session)
        adapter.join_meeting(MEET_URL)
        adapter.handle_audio_frame(speech())
        time.sleep(0.3)
        ticker = threading.Thread(
            target=lambda: (adapter.tick(), finished.set()), daemon=True
        )
        ticker.start()
        try:
            assert started.wait(2)
            adapter.handle_audio_frame(speech("p_bob"))
            assert not probe_done.is_set()
        finally:
            release.set()
            ticker.join(2)
        assert finished.is_set()


def test_meeting_clip_encoding_does_not_block_audio_frames_or_chat(
    attendee: FakeAttendee,
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, release, encode_done, finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def slow_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        started.set()
        release.wait(5)
        encode_done.set()
        return fake_ffmpeg_m4a(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", slow_ffmpeg)
    runtime = make_t3_runtime(fake)
    adapter = make_adapter(
        attendee.base_url,
        voice_config=VoiceSegmenterConfig(
            min_speech_s=0.2, pause_check_s=0.25, silence_commit_s=0.5
        ),
    )
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router, validate_session=runtime.validate_session)
        adapter.join_meeting(MEET_URL)
        adapter.handle_audio_frame(speech())
        time.sleep(0.6)
        ticker = threading.Thread(
            target=lambda: (adapter.tick(), finished.set()), daemon=True
        )
        ticker.start()
        try:
            assert started.wait(2)
            adapter.handle_audio_frame(speech("p_bob"))
            adapter.handle_webhook(
                event(
                    "chat_messages.update",
                    id="m_concurrent",
                    sender_name="Alice",
                    sender_uuid="p_alice",
                    text="Chat during encode",
                )
            )
            assert not encode_done.is_set()
        finally:
            release.set()
            ticker.join(2)
        assert finished.is_set()
        texts = [msg.text for msg in core.list_messages("meeting", "bot_1")]
        assert any("Chat during encode" in text for text in texts)
        assert any("[voice]" in text for text in texts)
