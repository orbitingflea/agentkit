"""End-to-end tests for AttendeeClient, MeetingAdapter, receiver, and join CLI."""

from __future__ import annotations

import base64
import json
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee
from support.audio import tone
from support.chat import chat, wait_until
from support.t3_server import FakeT3, make_t3_runtime
from websockets.sync.client import connect as ws_connect

from agentkit.chat._meeting_attendee import (
    AttendeeClient,
    ListenAddress,
)
from agentkit.chat._meeting_server import MeetingReceiverServer, append_query_token
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter, cli_entrypoint


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="acm-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fake_attendee() -> Iterator[FakeAttendee]:
    srv = FakeAttendee()
    yield srv
    srv.close()


@pytest.fixture
def fake_t3() -> Iterator[FakeT3]:
    srv = FakeT3()
    yield srv
    srv.close()


def test_attendee_client_zoom_obf_vs_google_meet_guest(
    fake_attendee: FakeAttendee,
) -> None:
    client = AttendeeClient(base_url=fake_attendee.base_url, api_key="att-secret")
    client.create_bot(
        "https://us05web.zoom.us/j/12345",
        bot_name="MeetBot",
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        zoom_oauth_connection_user_id="z_user_1",
    )
    client.create_bot(
        "https://meet.google.com/abc-defg-hij",
        bot_name="MeetBot",
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        zoom_oauth_connection_user_id="z_user_1",
    )
    zoom_req, gmeet_req = fake_attendee.created_bots
    assert zoom_req["recording_settings"] == {"format": "none"}
    assert zoom_req["zoom_settings"] == {
        "onbehalf_token": {"zoom_oauth_connection_user_id": "z_user_1"}
    }
    assert "zoom_settings" not in gmeet_req
    assert (
        gmeet_req["websocket_settings"]["per_participant_audio"]["sample_rate"] == 16000
    )


def test_meeting_adapter_join_audio_chat_echo_and_close_end_to_end(
    fake_attendee: FakeAttendee,
    fake_t3: FakeT3,
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = make_t3_runtime(fake_t3)
    existing_tid = runtime.start("existing")
    client = AttendeeClient(base_url=fake_attendee.base_url, api_key="att-secret")
    secret = "hook-secret-token"
    adapter = MeetingAdapter(
        client=client,
        webhook_url=append_query_token("https://meet.example.com/hook", secret),
        websocket_url=append_query_token("wss://meet.example.com/ws", secret),
        bot_name="MeetBot",
        zoom_oauth_connection_user_id="z_user_1",
        voice_config=VoiceSegmenterConfig(
            min_speech_s=0.3,
            pause_check_s=0.25,
            silence_commit_s=0.5,
        ),
        turn_endpoint_fn=runtime.client.detect_voice_turn_endpoint,
    )

    with chat(tmp_path / "data", adapter, runtime, system_prompt="SYS") as (
        core,
        router,
    ):
        adapter.bind(router, validate_session=runtime.validate_session)
        ctrl_sock = sock_dir / "meeting.sock"
        with MeetingReceiverServer(
            secret_token=secret,
            webhook_listen=ListenAddress("127.0.0.1", 0),
            websocket_listen=ListenAddress("127.0.0.1", 0),
            control_socket_path=ctrl_sock,
            on_webhook=adapter.handle_webhook,
            on_audio_frame=adapter.handle_audio_frame,
            on_tick=adapter.tick,
            on_control=adapter.handle_control_command,
            tick_interval=0.05,
        ) as server:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{server.webhook_port}/healthz", timeout=5
            ) as resp:
                assert resp.status == 200
                assert resp.read() == b"ok"

            monkeypatch.setenv("T3CODE_THREAD_ID", existing_tid)
            rc = cli_entrypoint(
                [
                    "join",
                    "https://meet.google.com/abc-defg-hij",
                    "--socket",
                    str(ctrl_sock),
                    "--title",
                    "Research Sync",
                ]
            )
            assert rc == 0
            assert len(fake_attendee.created_bots) == 1
            assert "zoom_settings" not in fake_attendee.created_bots[0]

            hook_base = f"http://127.0.0.1:{server.webhook_port}/hook"

            def post_hook(payload: dict[str, Any], tok: str = secret) -> int:
                req = urllib.request.Request(
                    f"{hook_base}?token={tok}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return int(resp.status)
                except urllib.error.HTTPError as exc:
                    return exc.code

            assert post_hook({"bot_id": "bot_1"}, tok="wrong") == 403
            assert (
                post_hook(
                    {
                        "bot_id": "bot_1",
                        "trigger": "participant_events.join_leave",
                        "data": {
                            "participant_uuid": "p_alice",
                            "participant_name": "Alice",
                        },
                    }
                )
                == 200
            )
            chat_evt = {
                "bot_id": "bot_1",
                "trigger": "chat_messages.update",
                "data": {
                    "id": "m_human_1",
                    "sender_name": "Alice",
                    "sender_uuid": "p_alice",
                    "text": "Can MeetBot check the paper?",
                },
            }
            assert post_hook(chat_evt) == 200
            assert post_hook(chat_evt) == 200

            wait_until(lambda: len(fake_t3.commands("message.dispatch")) >= 1)
            assert (
                "[chat] Alice: Can MeetBot check the paper?"
                in fake_t3.commands("message.dispatch")[0]["text"]
            )

            sent_msg_id = adapter.send("meeting", "bot_1", "Sure, checking now.")
            assert sent_msg_id.startswith("call-chat-")
            assert fake_attendee.sent_chats == [
                ("bot_1", {"message": "Sure, checking now.", "to": "everyone"})
            ]
            assert (
                post_hook(
                    {
                        "bot_id": "bot_1",
                        "trigger": "chat_messages.update",
                        "data": {
                            "id": "m_echo_1",
                            "sender_name": "MeetBot",
                            "sender_uuid": "p_bot",
                            "text": "Sure, checking now.",
                        },
                    }
                )
                == 200
            )

            ws_url = f"ws://127.0.0.1:{server.websocket_port}/ws?token={secret}"
            with ws_connect(ws_url) as ws:
                ws.send(
                    json.dumps(
                        {
                            "trigger": "realtime_audio.per_participant",
                            "bot_id": "bot_1",
                            "data": {
                                "participant_uuid": "p_alice",
                                "sample_rate": 16000,
                                "chunk": base64.b64encode(tone(0.5)).decode("ascii"),
                            },
                        }
                    )
                )

            wait_until(
                lambda: any(
                    cmd["attachments"] for cmd in fake_t3.commands("message.dispatch")
                ),
                timeout=5.0,
            )
            voice_cmd = next(
                cmd
                for cmd in fake_t3.commands("message.dispatch")
                if cmd["attachments"]
            )
            assert voice_cmd["threadId"] == existing_tid
            assert "[voice] Alice" in voice_cmd["text"]
            att = voice_cmd["attachments"][0]
            assert att["mimeType"] == "audio/wav"
            assert fake_t3.uploads[att["id"]][:4] == b"RIFF"
            assert len(fake_t3.turn_endpoint_audios) >= 1

            assert (
                post_hook(
                    {
                        "bot_id": "bot_1",
                        "trigger": "bot.state_change",
                        "data": {"new_state": "ended"},
                    }
                )
                == 200
            )
            threads = core.list_threads("meeting")
            assert len(threads) == 1
            assert threads[0].status == "done"
            msgs = core.list_messages("meeting", "bot_1")
            assert sum("Can MeetBot check the paper?" in m.text for m in msgs) == 1
            assert all("Sure, checking now." not in m.text for m in msgs)

            rc_new = cli_entrypoint(
                [
                    "join",
                    "https://us05web.zoom.us/j/987654321",
                    "--socket",
                    str(ctrl_sock),
                    "--new-thread",
                ]
            )
            assert rc_new == 0
            assert fake_attendee.created_bots[1]["zoom_settings"] == {
                "onbehalf_token": {"zoom_oauth_connection_user_id": "z_user_1"}
            }
            with pytest.raises(ValueError, match="unsupported meeting control command"):
                adapter.handle_control_command("", "leave", {})


def test_meeting_restart_recovery_rejoin_autotitle_and_delivery_errors(
    fake_attendee: FakeAttendee,
    fake_t3: FakeT3,
    tmp_path: Path,
) -> None:
    runtime = make_t3_runtime(fake_t3)
    sid = runtime.start("existing")
    client = AttendeeClient(base_url=fake_attendee.base_url, api_key="att-secret")
    data_dir = tmp_path / "data"

    def make_adapter() -> MeetingAdapter:
        return MeetingAdapter(
            client=client,
            webhook_url="https://meet.example.com/hook",
            websocket_url="wss://meet.example.com/ws",
            max_message_chars=10,
        )

    adapter1 = make_adapter()
    with chat(data_dir, adapter1, runtime, system_prompt="SYS") as (core, router):
        adapter1.bind(router, validate_session=runtime.validate_session)
        joined = adapter1.join_meeting(
            "https://meet.google.com/abc-defg-hij", session_id=sid
        )
        assert joined["bot_id"] == "bot_1"
        thread = core.find_thread_by_key("meeting", "bot_1")
        assert thread is not None and thread.title_auto == 0
        with pytest.raises(ValueError, match="already bound"):
            adapter1.join_meeting("https://meet.google.com/xyz-uvwx-yz", session_id=sid)
        assert len(fake_attendee.created_bots) == 1

        fake_attendee.chat_statuses.extend([200, 400])
        with pytest.raises(PartialDelivery) as partial:
            adapter1.send("meeting", "bot_1", "firstpart secondpart")
        assert partial.value.ext_id.startswith("call-chat-")

        # Meeting chat is non-editable, so similar follow-up posts must not fail.
        ing1 = router.ingest_message("meeting", "bot_1", "[chat] Alice: Question?")
        router.wake(ing1.thread.id, sync=True)
        post_text = (
            "Here is a detailed answer about the meeting topic that is long enough "
            "to trigger the duplicate repost check if the adapter claimed to support edits."
        )
        m1 = router.post_for(
            "meeting", ing1.thread.id, sid, post_text, after=ing1.message.id
        )
        router.post_for("meeting", ing1.thread.id, sid, post_text, after=m1)
        assert (
            sum(
                1 for m in core.list_messages("meeting", "bot_1") if m.text == post_text
            )
            == 2
        )

        bad_client = AttendeeClient(
            base_url="http://127.0.0.1:1", api_key="att-secret", timeout=0.5
        )
        bad_adapter = MeetingAdapter(
            client=bad_client,
            webhook_url="https://meet.example.com/hook",
            websocket_url="wss://meet.example.com/ws",
        )
        with pytest.raises(DeliveryUnknown):
            bad_adapter.send("meeting", "bot_1", "short")

    adapter2 = make_adapter()
    with chat(data_dir, adapter2, runtime, system_prompt="SYS") as (core, router):
        adapter2.bind(router, validate_session=runtime.validate_session)
        adapter2.handle_webhook(
            {
                "bot_id": "bot_1",
                "trigger": "chat_messages.update",
                "data": {
                    "id": "m_after_restart",
                    "sender_name": "Bob",
                    "text": "Still here?",
                },
            }
        )
        assert any(
            "Still here?" in m.text for m in core.list_messages("meeting", "bot_1")
        )
        adapter2.handle_webhook(
            {
                "bot_id": "bot_1",
                "trigger": "bot.state_change",
                "data": {"new_state": "ended"},
            }
        )
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"
        rejoined = adapter2.join_meeting(
            "https://meet.google.com/second-call", session_id=sid, title="Followup"
        )
        assert rejoined["bot_id"] == "bot_2"
        t2 = core.find_thread_by_key("meeting", "bot_2")
        assert t2 is not None and t2.title == "Followup" and t2.title_auto is None

        # A bot that fails to join notifies the bound T3 thread before closing.
        adapter2.handle_webhook(
            {
                "bot_id": "bot_2",
                "trigger": "bot.state_change",
                "data": {
                    "new_state": "fatal_error",
                    "event_type": "could_not_join_meeting",
                    "event_sub_type": "waiting_room_timeout",
                },
            }
        )
        wait_until(
            lambda: any(
                "waiting_room_timeout" in cmd["text"]
                for cmd in fake_t3.commands("message.dispatch")
            )
        )
        closed2 = core.find_thread_by_key("meeting", "bot_2")
        assert closed2 is not None and closed2.status == "done"
