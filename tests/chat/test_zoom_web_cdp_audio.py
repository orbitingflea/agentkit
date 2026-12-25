"""Tests for Zoom Web audio sink/capture, CDP/DOM bridge, and CLI config/boot."""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import socket
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any, Self

import pytest
from support.t3_server import FakeT3
from websockets.sync.server import ServerConnection, serve

from agentkit.chat._zoom_web_audio import (
    IsolatedAudioSink,
    PcmAudioCapture,
    resolve_capture_command,
    validate_sink_name,
)
from agentkit.chat._zoom_web_cdp import (
    CdpClient,
    CdpError,
    VisibleChromeProcess,
    validate_cdp_url,
)
from agentkit.chat._zoom_web_cli import ENV_T3_TOKEN, load_config
from agentkit.chat._zoom_web_dom import ZoomWebDom, parse_sender_label
from agentkit.chat.zoom_web import cli_entrypoint


def _make_fake_pactl(tmp_path: Path, *, fail: bool = False) -> tuple[Path, Path]:
    log_path = tmp_path / "pactl.log"
    script = tmp_path / "pactl"
    body = f'#!/bin/sh\necho "$@" >> {str(log_path)!r}\n' + (
        "echo 'daemon unavailable' >&2\nexit 1\n"
        if fail
        else 'if [ "$1" = load-module ]; then echo 42; fi\nexit 0\n'
    )
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, log_path


def test_isolated_audio_sink_lifecycle_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_sink_name("bad sink name!")

    pactl, log_path = _make_fake_pactl(tmp_path)
    with IsolatedAudioSink("agentkit_zoom_test", pactl_bin=str(pactl)) as sink:
        assert sink.sink_name == "agentkit_zoom_test"
        assert sink.monitor_source == "agentkit_zoom_test.monitor"
        assert sink.module_id == "42"
    sink.close()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "load-module module-null-sink sink_name=agentkit_zoom_test" in lines[0]
    assert lines[1] == "unload-module 42"

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir(exist_ok=True)
    bad_pactl, _ = _make_fake_pactl(bad_dir, fail=True)
    with pytest.raises(RuntimeError, match="pactl load-module failed"):
        IsolatedAudioSink("agentkit_zoom_fail", pactl_bin=str(bad_pactl)).open()


def test_pcm_audio_capture_reframes_stream_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("parec", "ffmpeg") else None,
    )
    parec_cmd = resolve_capture_command("sink.monitor", backend="auto")
    assert parec_cmd[0].endswith("parec")
    assert "--rate=16000" in parec_cmd and "sink.monitor" in parec_cmd
    ffmpeg_cmd = resolve_capture_command("sink.monitor", backend="ffmpeg")
    assert ffmpeg_cmd[0].endswith("ffmpeg")
    assert "sink.monitor" in ffmpeg_cmd and "s16le" in ffmpeg_cmd

    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="requires parec or ffmpeg"):
        resolve_capture_command("sink.monitor", backend="auto")

    writer = tmp_path / "emit_pcm.py"
    writer.write_text(
        "import sys\n"
        "data = bytes(range(256)) * 5\n"
        "for step in (17, 103, 500, 660):\n"
        "    sys.stdout.buffer.write(data[:step])\n"
        "    sys.stdout.buffer.flush()\n"
        "    data = data[step:]\n",
        encoding="utf-8",
    )
    frames: list[bytes] = []
    done = threading.Event()

    def on_pcm(chunk: bytes) -> None:
        frames.append(chunk)
        if sum(len(f) for f in frames) >= 1280:
            done.set()

    cap = PcmAudioCapture([sys.executable, str(writer)], on_pcm=on_pcm, frame_bytes=640)
    with cap:
        assert done.wait(5.0)
    assert frames == [
        (bytes(range(256)) * 5)[:640],
        (bytes(range(256)) * 5)[640:1280],
    ]
    assert not cap.running


def test_visible_chrome_argv_never_uses_headless_or_stealth(tmp_path: Path) -> None:
    fake_chrome = tmp_path / "google-chrome"
    fake_chrome.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_chrome.chmod(fake_chrome.stat().st_mode | stat.S_IXUSR)

    proc = VisibleChromeProcess(
        profile_dir=tmp_path / "profile",
        initial_url="https://app.zoom.us/wc/1234567890/join",
        chrome_binary=str(fake_chrome),
        cdp_port=19229,
    )
    argv = proc.argv
    joined = " ".join(argv).lower()
    assert "--headless" not in joined
    assert "automationcontrolled" not in joined
    assert "--remote-debugging-address=127.0.0.1" in argv
    assert "--remote-debugging-port=19229" in argv
    assert argv[-1] == "https://app.zoom.us/wc/1234567890/join"

    assert parse_sender_label("Alice Smith to Everyone") == ("Alice Smith", False)
    assert parse_sender_label("You to Everyone") == ("You", True)
    assert parse_sender_label("Bob (Me)") == ("Bob", True)
    assert parse_sender_label("Me") == ("Me", True)
    assert parse_sender_label("") == ("Participant", False)
    assert validate_cdp_url("http://127.0.0.1:9222/") == "http://127.0.0.1:9222"
    with pytest.raises(ValueError):
        validate_cdp_url("ws://127.0.0.1:9222")


class FakeCdpServer:
    def __init__(self) -> None:
        self.page_state: dict[str, Any] = {
            "url": "https://app.zoom.us/wc/1234567890/join",
            "title": "Design Sync - Zoom",
            "inMeeting": True,
            "activeSpeaker": "Alice Smith is talking",
            "selfName": "Agent (Me)",
            "chatInputReady": True,
            "chatMessages": [
                {
                    "id": "chat-1",
                    "sender": "Alice Smith to Everyone",
                    "text": "Hello Zoom!",
                    "isSelfNode": False,
                },
                {
                    "id": "",
                    "sender": "You to Everyone",
                    "text": "My echo",
                    "isSelfNode": False,
                },
            ],
        }
        self.chat_focus_results: list[bool] = [True]
        self.open_chat_result = False
        self.inserted_texts: list[str] = []
        self.key_events: list[dict[str, Any]] = []
        self.ws_port = 0
        self.http_port = 0
        self._ws_server: Any = None
        self._ws_thread: threading.Thread | None = None
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    def _ws_handler(self, ws: ServerConnection) -> None:
        for raw in ws:
            msg = json.loads(raw)
            cid = msg["id"]
            method = msg["method"]
            params = msg.get("params", {})
            ws.send(json.dumps({"method": "Runtime.consoleAPICalled", "params": {}}))
            if method == "Runtime.evaluate":
                expr = str(params.get("expression", ""))
                if "chatMessages" in expr:
                    val: Any = self.page_state
                elif "open the chat panel" in expr:
                    val = self.open_chat_result
                elif "chat-box__send-btn" in expr:
                    val = True
                else:
                    val = (
                        self.chat_focus_results.pop(0)
                        if len(self.chat_focus_results) > 1
                        else self.chat_focus_results[0]
                    )
                ws.send(json.dumps({"id": cid, "result": {"result": {"value": val}}}))
            elif method == "Input.insertText":
                self.inserted_texts.append(str(params.get("text", "")))
                ws.send(json.dumps({"id": cid, "result": {}}))
            elif method == "Input.dispatchKeyEvent":
                self.key_events.append(dict(params))
                ws.send(json.dumps({"id": cid, "result": {}}))
            else:
                ws.send(json.dumps({"id": cid, "error": {"message": "unknown"}}))

    def __enter__(self) -> Self:
        self._ws_server = serve(self._ws_handler, "127.0.0.1", 0)
        sock = self._ws_server.socket
        assert isinstance(sock, socket.socket)
        self.ws_port = int(sock.getsockname()[1])
        self._ws_thread = threading.Thread(
            target=self._ws_server.serve_forever, daemon=True
        )
        self._ws_thread.start()
        ws_url = f"ws://127.0.0.1:{self.ws_port}/devtools/page/zoom"
        page_url = self.page_state["url"]

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/json/list":
                    payload = [
                        {
                            "type": "page",
                            "url": "https://example.com/",
                            "webSocketDebuggerUrl": "ws://127.0.0.1:1/unused",
                        },
                        {
                            "type": "page",
                            "url": page_url,
                            "webSocketDebuggerUrl": ws_url,
                        },
                    ]
                else:
                    payload = {"Browser": "Chrome/Fake"}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http_port = self._httpd.server_address[1]
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True
        )
        self._http_thread.start()
        return self

    @property
    def cdp_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"

    def __exit__(self, *_: object) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._ws_server is not None:
            self._ws_server.shutdown()


def test_cdp_client_and_zoom_web_dom_roundtrip() -> None:
    with FakeCdpServer() as server, CdpClient(server.cdp_url) as client:
        dom = ZoomWebDom(client)
        state = dom.poll_state()
        assert state.in_meeting is True
        assert state.title == "Design Sync"
        assert state.active_speaker == "Alice Smith"
        assert state.self_name == "Agent"
        assert len(state.chat_messages) == 2
        assert state.chat_messages[0].id == "chat-1"
        assert state.chat_messages[0].sender == "Alice Smith"
        assert state.chat_messages[0].is_self is False
        assert state.chat_messages[1].id.startswith("dom-1-")
        assert state.chat_messages[1].is_self is True

        dom.send_chat("Line 1\nLine 2")
        assert server.inserted_texts == ["Line 1", "Line 2"]
        key_downs = [e for e in server.key_events if e["type"] == "keyDown"]
        assert [e["modifiers"] for e in key_downs] == [8, 0]

        server.chat_focus_results = [False, True]
        server.open_chat_result = True
        dom.send_chat("Opened panel")
        assert server.inserted_texts[-1] == "Opened panel"

        server.chat_focus_results = [False]
        server.open_chat_result = False
        with pytest.raises(CdpError, match="chat input is not open"):
            dom.send_chat("Blocked")


def test_load_config_validation_and_example(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[2] / "examples" / "zoom-web.json"
    loaded_example = load_config(example)
    assert loaded_example.project == "zoom-web"
    assert loaded_example.audio_capture == "auto"

    bad_secret = tmp_path / "secret.json"
    bad_secret.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path),
                "socket_path": str(tmp_path / "t3.sock"),
                "cookie": "nope",
                "t3code": {
                    "base_url": "http://127.0.0.1:3773",
                    "project_id": "p",
                    "provider": "claudeAgent",
                    "model": "m",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(bad_secret)


def test_cli_entrypoint_boots_attach_mode_and_shuts_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli_entrypoint([]) == 2

    with contextlib.closing(FakeT3()) as t3, FakeCdpServer() as cdp:
        cfg_path = tmp_path / "zoom-web.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "data_dir": str(tmp_path / "data"),
                    "socket_path": str(tmp_path / "t3.sock"),
                    "project": "zoom-web",
                    "meeting_url": "https://app.zoom.us/wc/1234567890/join",
                    "audio_capture": "disabled",
                    "poll_interval": 0.05,
                    "t3code": {
                        "base_url": t3.base_url,
                        "project_id": "proj-1",
                        "provider": "claudeAgent",
                        "model": "claude-sonnet-4-5",
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)

        saw_socket = threading.Event()

        def stop_when_ready() -> None:
            deadline = time.monotonic() + 10.0
            while not (tmp_path / "t3.sock").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if (tmp_path / "t3.sock").exists():
                saw_socket.set()
            os.kill(os.getpid(), 15)

        stopper = threading.Thread(target=stop_when_ready, daemon=True)
        stopper.start()
        rc = cli_entrypoint(["--config", str(cfg_path), "--cdp-url", cdp.cdp_url])
        stopper.join(timeout=5.0)
        assert saw_socket.is_set()
        assert rc == 0
