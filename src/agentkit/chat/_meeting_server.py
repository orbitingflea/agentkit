"""HTTP webhook, WebSocket audio, timer tick, and Unix control servers for meetings."""

from __future__ import annotations

import contextlib
import hmac
import http.server
import json
import logging
import socket
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from agentkit.chat._meeting_attendee import ListenAddress
from agentkit.chat._meeting_zoom_oauth import ZoomOAuthCallbacks
from agentkit.chat._rpc import UnixRpcServer
from agentkit.chat._web_http import HTTPServer

if TYPE_CHECKING:
    from websockets.sync.server import Server

__all__ = ["MeetingReceiverServer", "append_query_token"]

logger = logging.getLogger("agentkit.chat.meeting")
_MAX_WEBHOOK_BYTES = 2 * 1024 * 1024
_MAX_WS_BYTES = 16 * 1024 * 1024


def append_query_token(url: str, token: str) -> str:
    """Return `url` with `token=<token>` merged into its query string."""
    parts = urllib.parse.urlsplit(url)
    params = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if k != "token"
    ]
    params.append(("token", token))
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urllib.parse.urlencode(params),
            parts.fragment,
        )
    )


def _token_matches(query: str, expected: str) -> bool:
    qs = urllib.parse.parse_qs(query, keep_blank_values=False)
    got = (qs.get("token") or [""])[0]
    return bool(expected) and hmac.compare_digest(got.encode(), expected.encode())


class MeetingReceiverServer:
    """Runs webhook HTTP, audio WebSocket, idle-tick, and local join RPC servers."""

    def __init__(
        self,
        *,
        secret_token: str,
        webhook_listen: ListenAddress,
        websocket_listen: ListenAddress,
        control_socket_path: str | Path,
        on_webhook: Callable[[Mapping[str, Any]], None],
        on_audio_frame: Callable[[Mapping[str, Any]], None],
        on_tick: Callable[[], None],
        on_control: Callable[[str, str, dict[str, Any]], dict[str, Any]],
        zoom_oauth: ZoomOAuthCallbacks | None = None,
        tick_interval: float = 0.1,
    ) -> None:
        self._secret = secret_token
        self._on_webhook = on_webhook
        self._on_audio_frame = on_audio_frame
        self._on_tick = on_tick
        self._zoom_oauth = zoom_oauth
        self._tick_interval = tick_interval
        self._stop = threading.Event()
        self._close_lock = threading.Lock()
        self._active_cond = threading.Condition()
        self._active_callbacks = 0
        with contextlib.ExitStack() as stack:
            if zoom_oauth is not None:
                stack.callback(zoom_oauth.close)
            stack.callback(self._wait_active_callbacks)
            stack.callback(self._set_stop)
            webhook = HTTPServer(
                (webhook_listen.host, webhook_listen.port), self._make_http_handler()
            )
            stack.callback(webhook.server_close)
            self.webhook_port = webhook.server_address[1]
            self._start(stack, "webhook", webhook.serve_forever, webhook.shutdown)

            audio = self._listen_for_audio(websocket_listen)
            self.websocket_port = audio.socket.getsockname()[1]
            self._start(stack, "ws", audio.serve_forever, audio.shutdown)
            self._start(stack, "tick", self._tick_loop, self._stop.set)
            control = UnixRpcServer(
                control_socket_path,
                on_control,
                fixed_path=True,
                thread_name="agentkit-meeting-control",
                closed_error="meeting control socket is closed",
            )
            stack.callback(control.close)
            self._running = stack.pop_all()

    @staticmethod
    def _start(
        stack: contextlib.ExitStack,
        name: str,
        serve: Callable[[], None],
        stop: Callable[[], None],
    ) -> None:
        thread = threading.Thread(
            target=serve, name=f"agentkit-meeting-{name}", daemon=True
        )
        thread.start()
        stack.callback(thread.join, timeout=2.0)
        stack.callback(stop)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _set_stop(self) -> None:
        with self._active_cond:
            self._stop.set()

    def close(self) -> None:
        """Stop all listeners and wait for worker threads to exit."""
        self._set_stop()
        with self._close_lock:
            self._running.close()

    def _wait_active_callbacks(self) -> None:
        with self._active_cond:
            while self._active_callbacks > 0:
                self._active_cond.wait()

    def _run_callback(self, fn: Callable[[], None]) -> bool:
        with self._active_cond:
            if self._stop.is_set():
                return False
            self._active_callbacks += 1
        try:
            fn()
        finally:
            with self._active_cond:
                self._active_callbacks -= 1
                if self._active_callbacks == 0:
                    self._active_cond.notify_all()
        return True

    def _tick_loop(self) -> None:
        while not self._stop.wait(self._tick_interval):
            try:
                if not self._run_callback(self._on_tick):
                    return
            except Exception:
                logger.warning("Meeting audio tick failed", exc_info=True)

    def _make_http_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        secret = self._secret
        on_webhook = self._on_webhook
        run_callback = self._run_callback
        zoom_oauth = self._zoom_oauth

        class Handler(http.server.BaseHTTPRequestHandler):
            def _read_body(self) -> bytes | None:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send(400, b'{"error":"bad_length"}', "application/json")
                    return None
                if length < 0 or length > _MAX_WEBHOOK_BYTES:
                    self._send(
                        413, b'{"error":"payload_too_large"}', "application/json"
                    )
                    return None
                return self.rfile.read(length) if length else b""

            def do_GET(self) -> None:
                parts = urllib.parse.urlsplit(self.path)
                if parts.path == "/healthz":
                    self._send(200, b"ok", "text/plain")
                    return
                if zoom_oauth is not None and zoom_oauth.oauth_path == parts.path:
                    code, body, content_type = zoom_oauth.handle_oauth_callback(
                        parts.query
                    )
                    self._send(code, body, content_type)
                    return
                if zoom_oauth is not None and zoom_oauth.deauthorize_path == parts.path:
                    code, body, content_type = zoom_oauth.handle_deauthorize_get()
                    self._send(code, body, content_type)
                    return
                self._send(404, b'{"error":"not_found"}', "application/json")

            def do_POST(self) -> None:
                parts = urllib.parse.urlsplit(self.path)
                if zoom_oauth is not None and zoom_oauth.deauthorize_path == parts.path:
                    raw = self._read_body()
                    if raw is None:
                        return
                    code, body, content_type = zoom_oauth.handle_deauthorize_post(
                        raw,
                        timestamp=self.headers.get("x-zm-request-timestamp") or "",
                        signature=self.headers.get("x-zm-signature") or "",
                    )
                    self._send(code, body, content_type)
                    return
                if not _token_matches(parts.query, secret):
                    logger.warning("Rejected meeting webhook with invalid token")
                    self._send(403, b'{"error":"forbidden"}', "application/json")
                    return
                raw = self._read_body()
                if raw is None:
                    return
                try:
                    payload = json.loads((raw or b"{}").decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._send(400, b'{"error":"invalid_json"}', "application/json")
                    return
                if not isinstance(payload, dict):
                    self._send(400, b'{"error":"invalid_payload"}', "application/json")
                    return
                try:
                    accepted = run_callback(partial(on_webhook, payload))
                except Exception:
                    logger.warning("Meeting webhook handler failed", exc_info=True)
                    self._send(500, b'{"error":"handler_failed"}', "application/json")
                    return
                if not accepted:
                    self._send(503, b'{"error":"shutting_down"}', "application/json")
                    return
                self._send(200, b'{"ok":true}', "application/json")

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return Handler

    def _listen_for_audio(self, listen: ListenAddress) -> Server:
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.server import ServerConnection, serve

        def handle(websocket: ServerConnection) -> None:
            request = websocket.request
            query = urllib.parse.urlsplit(request.path if request else "").query
            if not _token_matches(query, self._secret):
                logger.warning("Rejected meeting WebSocket with invalid token")
                websocket.close(1008, "unauthorized")
                return
            while not self._stop.is_set():
                try:
                    frame = websocket.recv(timeout=1)
                except TimeoutError:
                    continue
                except ConnectionClosed:
                    return
                try:
                    if not self._run_callback(
                        partial(self._on_audio_frame, json.loads(frame))
                    ):
                        return
                except Exception:
                    logger.warning("Meeting audio frame handler failed", exc_info=True)

        family = socket.AF_INET6 if ":" in listen.host else socket.AF_INET
        try:
            return serve(
                handle,
                listen.host,
                listen.port,
                max_size=_MAX_WS_BYTES,
                family=family,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Failed to start meeting audio WebSocket server: {exc}"
            ) from exc
