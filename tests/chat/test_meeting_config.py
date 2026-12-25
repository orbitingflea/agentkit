"""Tests for meeting URL parsing, config loading, prompts, receiver errors, and T3 turn-endpoint."""

from __future__ import annotations

import array
import json
import math
import shutil
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.t3_server import FakeT3, make_t3_runtime

from agentkit.chat._meeting_attendee import (
    ListenAddress,
    detect_meeting_platform,
    split_meeting_message,
)
from agentkit.chat._meeting_cli import load_config
from agentkit.chat._meeting_server import MeetingReceiverServer
from agentkit.chat._prompts import meeting_reply_hint, meeting_system_prompt
from agentkit.chat._voice_segmenter import encode_wav_pcm16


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


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="acm-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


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
    assert loaded.use_t3_turn_endpoint is False
    assert loaded.zoom_oauth_connection_user_id == "user-123"
    assert loaded.control_socket_path.endswith("meeting.sock")
    assert loaded.voice.silence_commit_s == 1.2
    assert loaded.voice.early_chunk_s == 0.0

    bad = dict(base, api_key="leaked")
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(cfg_path)


def test_t3_client_voice_turn_endpoint_roundtrip(fake_t3: FakeT3) -> None:
    runtime = make_t3_runtime(fake_t3)
    fake_t3.turn_endpoint_results.extend([False, True])
    runtime.client.prepare_voice_turn_endpoint()
    wav = encode_wav_pcm16(_tone_pcm(200))
    assert runtime.client.detect_voice_turn_endpoint(wav) is False
    assert runtime.client.detect_voice_turn_endpoint(wav) is True
    assert fake_t3.turn_endpoint_prepares == 1
    assert fake_t3.turn_endpoint_audios == [wav, wav]


def test_meeting_prompts_are_minimal_and_omit_edit_delete_leave() -> None:
    sys_prompt = meeting_system_prompt("/tmp/t3.sock")
    hint = meeting_reply_hint("/tmp/t3.sock")
    assert "post --after" in sys_prompt
    assert "edit <msg_id" not in sys_prompt
    assert "delete <msg_id" not in sys_prompt
    assert "meeting leave" not in sys_prompt
    assert "Stay silent" in sys_prompt
    assert "Stay silent" in hint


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
