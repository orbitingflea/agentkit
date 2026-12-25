"""Tests for Attendee client, config validation, MeetingAdapter, receiver, and join CLI."""

from __future__ import annotations

import array
import base64
import http.server
import json
import math
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, wait_until
from support.t3_server import FakeT3, make_t3_runtime
from websockets.sync.client import connect as ws_connect

from agentkit.chat._meeting_attendee import (
    AttendeeClient,
    ListenAddress,
    detect_meeting_platform,
    split_meeting_message,
)
from agentkit.chat._meeting_cli import load_config
from agentkit.chat._meeting_server import MeetingReceiverServer, append_query_token
from agentkit.chat._prompts import meeting_reply_hint, meeting_system_prompt
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig, encode_wav_pcm16
from agentkit.chat.meeting import MeetingAdapter, cli_entrypoint


def _tone_pcm(duration_ms: int, *, amp: int = 3000, rate: int = 16_000) -> bytes:
    count = round(duration_ms * rate / 1000.0)
    samples = array.array(
        "h",
        (
            int(amp * math.sin(2.0 * math.pi * 440.0 * idx / rate))
            for idx in range(count)
        ),
    )
    return samples.tobytes()


class FakeAttendee:
    """Minimal in-process Attendee REST API stub."""

    def __init__(self, *, api_key: str = "att-secret") -> None:
        self.api_key = api_key
        self.created_bots: list[dict[str, Any]] = []
        self.sent_chats: list[tuple[str, dict[str, Any]]] = []
        self.lock = threading.Lock()
        self._seq = 0
        self._http = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), self._handler_cls()
        )
        self.base_url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self._thread = threading.Thread(
            target=self._http.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(timeout=2.0)

    def record_bot(self, body: dict[str, Any]) -> str:
        with self.lock:
            self._seq += 1
            bot_id = f"bot_{self._seq}"
            self.created_bots.append(body)
            return bot_id

    def record_chat(self, bot_id: str, body: dict[str, Any]) -> str:
        with self.lock:
            self.sent_chats.append((bot_id, body))
            return f"chat_{len(self.sent_chats)}"

    def _handler_cls(self) -> type[http.server.BaseHTTPRequestHandler]:
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.headers.get("Authorization") != f"Token {stub.api_key}":
                    self._json(401, {"detail": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/api/v1/bots":
                    bot_id = stub.record_bot(body)
                    self._json(201, {"id": bot_id, "state": "ready"})
                    return
                if self.path.endswith("/send_chat_message"):
                    bot_id = self.path.split("/")[4]
                    msg_id = stub.record_chat(bot_id, body)
                    self._json(200, {"id": msg_id})
                    return
                self._json(404, {"detail": "not found"})

            def _json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return Handler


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


def test_detect_meeting_platform_and_message_splitting() -> None:
    assert detect_meeting_platform("https://us05web.zoom.us/j/123456") == "zoom"
    assert detect_meeting_platform("https://zoom.us/wc/join/123456") == "zoom"
    assert (
        detect_meeting_platform("https://meet.google.com/abc-defg-hij") == "google_meet"
    )
    with pytest.raises(ValueError, match="unsupported meeting URL host"):
        detect_meeting_platform("https://example.com/room/1")

    chunks = split_meeting_message("word " * 30, max_chars=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 40 for c in chunks)


def test_load_config_validates_voice_ws_and_rejects_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "meeting.json"
    base: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "t3.sock"),
        "attendee_url": "http://127.0.0.1:8000",
        "webhook_url": "http://127.0.0.1:8790/hook",
        "websocket_url": "ws://127.0.0.1:8789/ws",
        "zoom_oauth_connection_user_id": "user-123",
        "voice": {
            "min_speech_s": 0.3,
            "pause_check_s": 0.5,
            "silence_commit_s": 1.2,
            "early_chunk_s": 0.0,
        },
        "t3code": {
            "base_url": "http://127.0.0.1:3773",
            "project_id": "proj-1",
            "provider": "claudeAgent",
            "model": "claude-sonnet-4-5",
        },
    }
    cfg_path.write_text(json.dumps(base), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.project == "meeting"
    assert loaded.zoom_oauth_connection_user_id == "user-123"
    assert loaded.control_socket_path.endswith("meeting.sock")
    assert loaded.voice.silence_commit_s == 1.2
    assert loaded.voice.early_chunk_s == 0.0

    bad = dict(base, api_key="leaked")
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(cfg_path)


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


def test_t3_client_voice_turn_endpoint_roundtrip(fake_t3: FakeT3) -> None:
    runtime = make_t3_runtime(fake_t3)
    fake_t3.turn_endpoint_results.extend([False, True])
    runtime.client.prepare_voice_turn_endpoint()
    wav = encode_wav_pcm16(_tone_pcm(200))
    assert runtime.client.detect_voice_turn_endpoint(wav) is False
    assert runtime.client.detect_voice_turn_endpoint(wav) is True
    assert fake_t3.turn_endpoint_prepares == 1
    assert fake_t3.turn_endpoint_audios == [wav, wav]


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
            assert (
                post_hook(
                    {
                        "bot_id": "bot_1",
                        "trigger": "chat_messages.update",
                        "data": {
                            "id": "m_human_1",
                            "sender_name": "Alice",
                            "sender_uuid": "p_alice",
                            "text": "Can MeetBot check the paper?",
                        },
                    }
                )
                == 200
            )
            assert (
                post_hook(
                    {
                        "bot_id": "bot_1",
                        "trigger": "chat_messages.update",
                        "data": {
                            "id": "m_human_1",
                            "sender_name": "Alice",
                            "sender_uuid": "p_alice",
                            "text": "Can MeetBot check the paper?",
                        },
                    }
                )
                == 200
            )

            wait_until(lambda: len(fake_t3.commands("message.dispatch")) >= 1)
            assert (
                "[chat] Alice: Can MeetBot check the paper?"
                in fake_t3.commands("message.dispatch")[0]["text"]
            )

            sent_msg_id = adapter.send("meeting", "bot_1", "Sure, checking now.")
            assert sent_msg_id == "chat_1"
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
                                "chunk": base64.b64encode(_tone_pcm(500)).decode(
                                    "ascii"
                                ),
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


def test_meeting_prompts_are_minimal_and_omit_edit_delete_leave() -> None:
    sys_prompt = meeting_system_prompt("/tmp/t3.sock")
    hint = meeting_reply_hint("/tmp/t3.sock")
    assert "post --after" in sys_prompt
    assert "edit <msg_id" not in sys_prompt
    assert "delete <msg_id" not in sys_prompt
    assert "meeting leave" not in sys_prompt
    assert "Stay silent" in sys_prompt
    assert "Stay silent" in hint
