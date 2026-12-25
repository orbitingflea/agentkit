"""Tests for `agentkit chat meeting` CLI config and default socket discovery."""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
from support.t3_server import FakeT3

from agentkit.chat import _meeting_cli
from agentkit.chat._meeting_attendee import (
    ENV_ATTENDEE_API_KEY,
    ENV_T3_TOKEN,
    ListenAddress,
)
from agentkit.chat._meeting_server import MeetingReceiverServer
from agentkit.chat.meeting import cli_entrypoint


def _sample_config(
    tmp_path: Path, sock_dir: Path, *, control_socket_path: str | None = None
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(sock_dir / "t3bridge.sock"),
        "attendee_url": "http://127.0.0.1:19998",
        "webhook_url": "https://meet.example.com/hook",
        "websocket_url": "wss://meet.example.com/ws",
        "t3code": {
            "base_url": "http://127.0.0.1:19999",
            "project_id": "proj_1",
            "provider": "antigravity",
            "model": "test-model",
        },
    }
    if control_socket_path is not None:
        cfg["control_socket_path"] = control_socket_path
    return cfg


def test_meeting_join_resolves_default_control_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    xdg_cfg = tmp_path / "xdg-config"
    xdg_data = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.delenv("AGENTKIT_CHAT_MEETING_SOCKET", raising=False)
    monkeypatch.delenv("AGENTKIT_CHAT_MEETING_CONFIG", raising=False)

    # Without socket, env, or default files, join exits 2 with guidance.
    assert cli_entrypoint(["join", "https://meet.google.com/abc-defg-hij"]) == 2
    assert "AGENTKIT_CHAT_MEETING_SOCKET" in capsys.readouterr().err

    received: list[tuple[str, str, dict[str, Any]]] = []

    def on_control(
        session_id: str, command: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        received.append((session_id, command, payload))
        return {
            "bot_id": f"bot_{len(received)}",
            "session_id": session_id or "fresh-session",
        }

    sock_dir = Path(tempfile.mkdtemp(prefix="akm-def-", dir="/tmp"))
    try:
        ctrl_sock = sock_dir / "meeting.sock"
        with MeetingReceiverServer(
            secret_token="secret-def",
            webhook_listen=ListenAddress("127.0.0.1", 0),
            websocket_listen=ListenAddress("127.0.0.1", 0),
            control_socket_path=ctrl_sock,
            on_webhook=lambda _payload: None,
            on_audio_frame=lambda _frame: None,
            on_tick=lambda: None,
            on_control=on_control,
            tick_interval=0.05,
        ):
            # 1. Default XDG config file resolves control_socket_path.
            cfg_file = xdg_cfg / "agentkit-chat-meeting" / "config.json"
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text(
                json.dumps(
                    _sample_config(
                        tmp_path, sock_dir, control_socket_path=str(ctrl_sock)
                    )
                ),
                encoding="utf-8",
            )
            monkeypatch.setenv("T3CODE_THREAD_ID", "tid-existing")
            assert cli_entrypoint(["join", "https://meet.google.com/abc-defg-hij"]) == 0
            out = json.loads(capsys.readouterr().out)
            assert out == {"bot_id": "bot_1", "session_id": "tid-existing"}

            # 2. Explicit AGENTKIT_CHAT_MEETING_CONFIG errors loudly if missing.
            monkeypatch.setenv(
                "AGENTKIT_CHAT_MEETING_CONFIG", str(tmp_path / "missing.json")
            )
            assert cli_entrypoint(["join", "https://meet.google.com/abc-defg-hij"]) == 2
            capsys.readouterr()
            monkeypatch.delenv("AGENTKIT_CHAT_MEETING_CONFIG")

            # 3. Explicit AGENTKIT_CHAT_MEETING_SOCKET takes precedence over config.
            monkeypatch.setenv("AGENTKIT_CHAT_MEETING_SOCKET", str(ctrl_sock))
            cfg_file.write_text("{invalid json", encoding="utf-8")
            assert (
                cli_entrypoint(
                    ["join", "https://us05web.zoom.us/j/12345", "--new-thread"]
                )
                == 0
            )
            out2 = json.loads(capsys.readouterr().out)
            assert out2 == {"bot_id": "bot_2", "session_id": "fresh-session"}
            monkeypatch.delenv("AGENTKIT_CHAT_MEETING_SOCKET")

            # 4. Default XDG data socket path works without a config file.
            cfg_file.unlink()
            data_sock_dir = sock_dir / "xdg-data"
            link_dir = data_sock_dir / "agentkit-chat-meeting"
            link_dir.mkdir(parents=True, exist_ok=True)
            (link_dir / "meeting.sock").symlink_to(ctrl_sock)
            monkeypatch.setenv("XDG_DATA_HOME", str(data_sock_dir))
            assert cli_entrypoint(["join", "https://meet.google.com/xyz-uvwx-yz"]) == 0
            out3 = json.loads(capsys.readouterr().out)
            assert out3 == {"bot_id": "bot_3", "session_id": "tid-existing"}
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)


def test_meeting_server_reports_a_value_that_a_client_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    monkeypatch.setenv(ENV_T3_TOKEN, "token")
    config = _sample_config(tmp_path, tmp_path)
    config["t3code"]["base_url"] = "ftp://127.0.0.1"
    path = tmp_path / "meeting.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert cli_entrypoint(["--config", str(path)]) == 2
    assert "base_url" in capsys.readouterr().err


def test_the_end_of_speech_detector_is_used_only_if_t3_can_prepare_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detectors: list[object] = []

    def stop_before_serving(**options: Any) -> None:
        detectors.append(options["turn_endpoint_fn"])
        raise ValueError("stop here")

    monkeypatch.setattr(_meeting_cli, "MeetingAdapter", stop_before_serving)
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    path = tmp_path / "meeting.json"
    with contextlib.closing(FakeT3()) as fake_t3:
        monkeypatch.setenv(ENV_T3_TOKEN, fake_t3.token)
        for base_url in (fake_t3.base_url, "http://127.0.0.1:1"):
            config = _sample_config(tmp_path, tmp_path) | {"use_t3_turn_endpoint": True}
            config["t3code"]["base_url"] = base_url
            path.write_text(json.dumps(config), encoding="utf-8")
            assert cli_entrypoint(["--config", str(path)]) == 2
    assert fake_t3.turn_endpoint_prepares == 1
    assert callable(detectors[0]) and detectors[1] is None
