"""In-process stand-in for Attendee's bot REST API, and the events it sends."""

from __future__ import annotations

import base64
import http.server
import json
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from agentkit.chat._meeting_attendee import ListenAddress
from agentkit.chat._meeting_server import MeetingReceiverServer
from support.audio import tone
from support.cli import bridge_config


def sample_meeting_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """Return a valid sample `agentkit chat meeting` JSON config dict."""
    return (
        bridge_config(
            tmp_path,
            socket_name="t3bridge.sock",
            t3code_overrides={
                "base_url": "http://127.0.0.1:19999",
                "project_id": "proj_1",
                "provider": "antigravity",
                "model": "test-model",
            },
        )
        | {
            "attendee_url": "http://127.0.0.1:19998",
            "webhook_url": "https://meet.example.com/hook",
            "websocket_url": "wss://meet.example.com/ws",
        }
        | overrides
    )


def event(trigger: str, bot_id: str = "bot_1", **data: object) -> dict[str, Any]:
    return {"trigger": trigger, "bot_id": bot_id, "data": data}


def ended(
    bot_id: str = "bot_1", state: str = "ended", **data: object
) -> dict[str, Any]:
    return event("bot.state_change", bot_id, new_state=state, **data)


def speech(speaker: str = "p_alice", bot_id: str = "bot_1") -> dict[str, Any]:
    chunk = base64.b64encode(tone(0.6)).decode()
    return event(
        "realtime_audio.per_participant", bot_id, participant_uuid=speaker, chunk=chunk
    )


def receiver(control_socket_path: Path, **options: Any) -> MeetingReceiverServer:
    """Return a receiver on free ports that ignores all that `options` do not handle."""
    ignore: dict[str, Any] = {
        "secret_token": "tok",
        "webhook_listen": ListenAddress("127.0.0.1", 0),
        "websocket_listen": ListenAddress("127.0.0.1", 0),
        "on_webhook": lambda _payload: None,
        "on_audio_frame": lambda _frame: None,
        "on_tick": lambda: None,
        "on_control": lambda _session, _command, _payload: {},
    }
    return MeetingReceiverServer(
        control_socket_path=control_socket_path, **ignore | options
    )


class FakeAttendee:
    """Minimal in-process Attendee REST API stub."""

    def __init__(self, *, api_key: str = "att-secret") -> None:
        self.api_key = api_key
        self.created_bots: list[dict[str, Any]] = []
        self.sent_chats: list[tuple[str, dict[str, Any]]] = []
        self.chat_statuses: list[int] = []
        self.left: list[str] = []
        self.names: list[tuple[str, str]] = []
        self.names_fail = False
        self.zoom_connections: list[dict[str, Any]] = []
        self.created_zoom_connections: list[dict[str, Any]] = []
        self.deleted_zoom_connections: list[str] = []
        self.zoom_fail_status: int | None = None
        self.zoom_delay: float = 0.0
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

    def record_chat(self, bot_id: str, body: dict[str, Any]) -> tuple[int, str]:
        with self.lock:
            if self.chat_statuses:
                code = self.chat_statuses.pop(0)
                if code != 200:
                    return code, ""
            self.sent_chats.append((bot_id, body))
            return 200, f"chat_{len(self.sent_chats)}"

    def _handler_cls(self) -> type[http.server.BaseHTTPRequestHandler]:
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                url = urllib.parse.urlsplit(self.path)
                if url.path == "/api/v1/zoom_oauth_connections":
                    if self.headers.get("Authorization") != f"Token {stub.api_key}":
                        self._json(401, {"detail": "unauthorized"})
                        return
                    if stub.zoom_delay > 0:
                        time.sleep(stub.zoom_delay)
                    if stub.zoom_fail_status is not None:
                        self._json(stub.zoom_fail_status, {"detail": "zoom error"})
                        return
                    query = urllib.parse.parse_qs(url.query)
                    start = int(query.get("cursor", ["0"])[0])
                    with stub.lock:
                        snapshot = list(stub.zoom_connections)
                    chunk = snapshot[start : start + 1]
                    following = (
                        f"{stub.base_url}{url.path}?cursor={start + 1}"
                        if start + 1 < len(snapshot)
                        else None
                    )
                    self._json(200, {"results": chunk, "next": following})
                    return
                assert url.path.endswith("/participants")
                if stub.names_fail:
                    self._cut_off(502)
                    return
                query = urllib.parse.parse_qs(url.query)
                start = int(query.get("cursor", ["0"])[0])
                following = f"{stub.base_url}{url.path}?cursor={start + 1}"
                self._json(
                    200,
                    {
                        "results": [
                            {"uuid": uuid, "name": name}
                            for uuid, name in stub.names[start : start + 1]
                        ],
                        "next": following if start + 1 < len(stub.names) else None,
                    },
                )

            def do_DELETE(self) -> None:
                if self.headers.get("Authorization") != f"Token {stub.api_key}":
                    self._json(401, {"detail": "unauthorized"})
                    return
                if stub.zoom_fail_status is not None:
                    self._json(stub.zoom_fail_status, {"detail": "zoom error"})
                    return
                prefix = "/api/v1/zoom_oauth_connections/"
                if not self.path.startswith(prefix):
                    self._json(404, {"detail": "not found"})
                    return
                conn_id = urllib.parse.unquote(self.path[len(prefix) :])
                with stub.lock:
                    before = len(stub.zoom_connections)
                    stub.zoom_connections = [
                        c for c in stub.zoom_connections if c.get("id") != conn_id
                    ]
                    removed = len(stub.zoom_connections) < before
                    if removed:
                        stub.deleted_zoom_connections.append(conn_id)
                if not removed:
                    self._json(404, {"error": "not found"})
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                if self.headers.get("Authorization") != f"Token {stub.api_key}":
                    self._json(401, {"detail": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/api/v1/zoom_oauth_connections":
                    if stub.zoom_fail_status is not None:
                        self._json(stub.zoom_fail_status, {"detail": "bad code"})
                        return
                    with stub.lock:
                        stub.created_zoom_connections.append(body)
                        idx = len(stub.created_zoom_connections)
                        conn = {
                            "id": f"zoc_{idx}",
                            "user_id": f"zoom_user_{idx}",
                            "account_id": "zoom_acct_1",
                        }
                        stub.zoom_connections.append(conn)
                    self._json(201, conn)
                    return
                if self.path == "/api/v1/bots":
                    bot_id = stub.record_bot(body)
                    self._json(201, {"id": bot_id, "state": "ready"})
                    return
                if self.path.endswith("/send_chat_message"):
                    bot_id = self.path.split("/")[4]
                    code, _msg_id = stub.record_chat(bot_id, body)
                    if code != 200:
                        self._cut_off(code)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    return
                if self.path.endswith("/leave"):
                    stub.left.append(self.path.split("/")[4])
                    self._json(200, {})
                    return
                self._json(404, {"detail": "not found"})

            def _cut_off(self, code: int) -> None:
                self.send_response(code)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\ncut")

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
