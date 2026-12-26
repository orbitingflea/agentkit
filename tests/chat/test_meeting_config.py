"""Tests for meeting URL parsing, config loading, prompts, receiver errors, and T3 turn-endpoint."""

from __future__ import annotations

import http.client
import http.server
import json
import socket
import threading
from pathlib import Path
from typing import Any

import pytest
from support.attendee import receiver, sample_meeting_config
from support.audio import tone
from support.cli import write_config
from support.t3_server import FakeT3, make_t3_runtime

from agentkit.chat._meeting_attendee import (
    AttendeeClient,
    ListenAddress,
    detect_meeting_platform,
)
from agentkit.chat._meeting_cli import load_config
from agentkit.chat._meeting_server import MeetingReceiverServer
from agentkit.chat._voice_connector import split_chat_text
from agentkit.chat._voice_segmenter import encode_wav_pcm16


def test_detect_meeting_platform_and_message_splitting() -> None:
    assert detect_meeting_platform("https://us05web.zoom.us/j/123456") == "zoom"
    assert detect_meeting_platform("https://zoom.us/wc/join/123456") == "zoom"
    assert (
        detect_meeting_platform("https://meet.google.com/abc-defg-hij") == "google_meet"
    )
    with pytest.raises(ValueError, match="unsupported meeting URL host"):
        detect_meeting_platform("https://example.com/room/1")

    chunks = split_chat_text("word " * 30, max_chars=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 40 for c in chunks)


def test_load_config_validates_voice_ws_and_rejects_secrets(tmp_path: Path) -> None:
    base = sample_meeting_config(
        tmp_path,
        socket_path=str(tmp_path / "t3.sock"),
        attendee_url="http://127.0.0.1:8000",
        webhook_url="http://127.0.0.1:8790/hook",
        websocket_url="ws://127.0.0.1:8789/ws",
        zoom_oauth_connection_user_id="user-123",
        voice={
            "min_speech_s": 0.3,
            "pause_check_s": 0.5,
            "silence_commit_s": 1.2,
            "early_chunk_s": 0.0,
        },
        t3code={
            "base_url": "http://127.0.0.1:3773",
            "project_id": "proj-1",
            "provider": "claudeAgent",
            "model": "claude-sonnet-4-5",
        },
    )
    cfg_path = write_config(tmp_path, base, "meeting.json")
    loaded = load_config(cfg_path)
    assert loaded.project == "meeting"
    assert loaded.use_t3_turn_endpoint is False
    assert loaded.zoom_oauth_connection_user_id == "user-123"
    assert loaded.control_socket_path.endswith("meeting.sock")
    assert loaded.voice.silence_commit_s == 1.2
    assert loaded.voice.early_chunk_s == 0.0

    bad = dict(base, api_key="leaked")
    write_config(tmp_path, bad, "meeting.json")
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(cfg_path)


def test_t3_client_voice_turn_endpoint_roundtrip(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake)
    fake.turn_endpoint_results.extend([False, True])
    runtime.client.prepare_voice_turn_endpoint()
    wav = encode_wav_pcm16(tone(0.2))
    assert runtime.client.detect_voice_turn_endpoint(wav) is False
    assert runtime.client.detect_voice_turn_endpoint(wav) is True
    assert fake.turn_endpoint_prepares == 1
    assert fake.turn_endpoint_audios == [wav, wav]


def test_meeting_receiver_ws_port_conflict_surfaces_clean_error(sock_dir: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as busy:
        port = busy.getsockname()[1]
        with pytest.raises(
            RuntimeError, match="Failed to start meeting audio WebSocket"
        ):
            MeetingReceiverServer(
                secret_token="tok",
                webhook_listen=ListenAddress("127.0.0.1", 0),
                websocket_listen=ListenAddress("127.0.0.1", port),
                control_socket_path=sock_dir / "fail.sock",
                on_webhook=lambda _: None,
                on_audio_frame=lambda _: None,
                on_tick=lambda: None,
                on_control=lambda _s, _c, _a: {},
            )


def test_meeting_receiver_binds_ipv6_loopback(sock_dir: Path) -> None:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback is unavailable")
    from websockets.sync.client import connect

    with receiver(
        sock_dir / "ipv6.sock",
        webhook_listen=ListenAddress("::1", 0),
        websocket_listen=ListenAddress("::1", 0),
    ) as srv:
        conn = http.client.HTTPConnection("::1", srv.webhook_port, timeout=5)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        assert (resp.status, body) == (200, b"ok")
        with connect(f"ws://[::1]:{srv.websocket_port}/ws?token=tok"):
            pass


def test_participant_names_guards_cyclic_pagination_and_missing_uuid() -> None:
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            if "cursor=2" in self.path:
                payload = {
                    "results": [
                        {"uuid": "p_bob", "name": "Bob"},
                        {"uuid": "", "name": "Blank"},
                    ],
                    "next": "http://127.0.0.1/api/v1/bots/b1/participants?cursor=1",
                }
            elif "cursor=1" in self.path:
                payload = {
                    "results": [
                        {"uuid": None, "name": "NoUuid"},
                        {"name": "MissingUuid"},
                        {"uuid": "p_alice", "name": "Alice"},
                    ],
                    "next": "http://127.0.0.1/api/v1/bots/b1/participants?cursor=2",
                }
            else:
                payload = {
                    "results": [{"uuid": "p_start", "name": "Start"}],
                    "next": "http://127.0.0.1/api/v1/bots/b1/participants?cursor=1",
                }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        client = AttendeeClient(
            base_url=f"http://127.0.0.1:{srv.server_address[1]}",
            api_key="secret",
        )
        names = client.participant_names("b1")
        assert names == {"p_start": "Start", "p_alice": "Alice", "p_bob": "Bob"}
        assert "None" not in names
        assert len(requests) == 3
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
