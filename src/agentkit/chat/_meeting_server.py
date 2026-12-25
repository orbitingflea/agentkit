"""HTTP webhook, WebSocket audio, timer tick, and Unix control servers for meetings."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import http.server
import json
import logging
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

from agentkit.chat._meeting_attendee import ListenAddress
from agentkit.chat._rpc import UnixRpcServer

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
        tick_interval: float = 0.1,
    ) -> None:
        if not isinstance(secret_token, str) or not secret_token:
            raise ValueError("secret_token must be non-empty")
        self._secret = secret_token
        self._on_webhook = on_webhook
        self._on_audio_frame = on_audio_frame
        self._on_tick = on_tick
        self._on_control = on_control
        self._tick_interval = tick_interval
        self._stop = threading.Event()
        self._http: http.server.ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_ready = threading.Event()
        self._ws_error: BaseException | None = None
        self._ws_loop: asyncio.AbstractEventLoop | None = None
        self._ws_stop: asyncio.Event | None = None
        self._ws_port = websocket_listen.port
        self._ws_thread: threading.Thread | None = None
        self._tick_thread: threading.Thread | None = None
        self._control: UnixRpcServer | None = None

        try:
            self._http = http.server.ThreadingHTTPServer(
                (webhook_listen.host, webhook_listen.port),
                self._make_http_handler(),
            )
            self._http_thread = threading.Thread(
                target=self._http.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="agentkit-meeting-webhook",
                daemon=True,
            )
            self._http_thread.start()

            self._ws_thread = threading.Thread(
                target=self._run_ws_thread,
                args=(websocket_listen.host, websocket_listen.port),
                name="agentkit-meeting-ws",
                daemon=True,
            )
            self._ws_thread.start()
            if not self._ws_ready.wait(timeout=10.0):
                raise RuntimeError("Timed out starting meeting audio WebSocket server")
            if self._ws_error is not None:
                raise RuntimeError(
                    f"Failed to start meeting audio WebSocket server: {self._ws_error}"
                ) from self._ws_error

            self._tick_thread = threading.Thread(
                target=self._tick_loop,
                name="agentkit-meeting-tick",
                daemon=True,
            )
            self._tick_thread.start()

            self._control = UnixRpcServer(
                control_socket_path,
                self._on_control,
                prepare_path=True,
                unlink_socket=True,
                thread_name="agentkit-meeting-control",
                closed_error="meeting control socket is closed",
            )
        except BaseException:
            self.close()
            raise

    @property
    def webhook_port(self) -> int:
        assert self._http is not None
        return self._http.server_address[1]

    @property
    def websocket_port(self) -> int:
        return self._ws_port

    @property
    def control_socket_path(self) -> str:
        assert self._control is not None
        return self._control.socket_path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop all listeners and wait for worker threads to exit."""
        self._stop.set()
        if self._control is not None:
            self._control.close()
        if self._http is not None:
            self._http.shutdown()
            self._http.server_close()
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
        ws_loop = self._ws_loop
        ws_stop = self._ws_stop
        if ws_loop is not None and ws_stop is not None and not ws_loop.is_closed():
            with contextlib.suppress(RuntimeError):
                ws_loop.call_soon_threadsafe(ws_stop.set)
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=2.0)
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=2.0)

    def _tick_loop(self) -> None:
        while not self._stop.wait(self._tick_interval):
            try:
                self._on_tick()
            except Exception:
                logger.warning("Meeting audio tick failed", exc_info=True)

    def _make_http_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        secret = self._secret
        on_webhook = self._on_webhook

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if urllib.parse.urlsplit(self.path).path == "/healthz":
                    self._send(200, b"ok", "text/plain")
                else:
                    self._send(404, b'{"error":"not_found"}', "application/json")

            def do_POST(self) -> None:
                parts = urllib.parse.urlsplit(self.path)
                if not _token_matches(parts.query, secret):
                    logger.warning("Rejected meeting webhook with invalid token")
                    self._send(403, b'{"error":"forbidden"}', "application/json")
                    return
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send(400, b'{"error":"bad_length"}', "application/json")
                    return
                if length < 0 or length > _MAX_WEBHOOK_BYTES:
                    self._send(
                        413, b'{"error":"payload_too_large"}', "application/json"
                    )
                    return
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError:
                    self._send(400, b'{"error":"invalid_json"}', "application/json")
                    return
                if not isinstance(payload, dict):
                    self._send(400, b'{"error":"invalid_payload"}', "application/json")
                    return
                try:
                    on_webhook(payload)
                except Exception:
                    logger.warning("Meeting webhook handler failed", exc_info=True)
                    self._send(500, b'{"error":"handler_failed"}', "application/json")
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

    def _run_ws_thread(self, host: str, port: int) -> None:
        try:
            import websockets.asyncio.server as ws_server
        except ImportError as exc:
            self._ws_error = RuntimeError(
                "Meeting audio receiver needs the websockets package (agentkit[t3code])"
            )
            self._ws_error.__cause__ = exc
            self._ws_ready.set()
            return

        async def _serve() -> None:
            stop_event = asyncio.Event()
            self._ws_loop = asyncio.get_running_loop()
            self._ws_stop = stop_event

            async def _handler(websocket: Any) -> None:
                req_path = getattr(getattr(websocket, "request", None), "path", "")
                query = urllib.parse.urlsplit(req_path).query
                if not _token_matches(query, self._secret):
                    logger.warning("Rejected meeting WebSocket with invalid token")
                    await websocket.close(code=1008, reason="unauthorized")
                    return
                async for raw_msg in websocket:
                    if not isinstance(raw_msg, str):
                        continue
                    try:
                        payload = json.loads(raw_msg)
                    except ValueError:
                        continue
                    if isinstance(payload, dict):
                        try:
                            await asyncio.to_thread(self._on_audio_frame, payload)
                        except Exception:
                            logger.warning(
                                "Meeting audio frame handler failed", exc_info=True
                            )

            try:
                async with ws_server.serve(
                    _handler, host, port, max_size=_MAX_WS_BYTES
                ) as server:
                    sockets = server.sockets or ()
                    if sockets:
                        self._ws_port = int(sockets[0].getsockname()[1])
                    self._ws_ready.set()
                    await stop_event.wait()
            finally:
                self._ws_loop = None
                self._ws_stop = None

        try:
            asyncio.run(_serve())
        except Exception as exc:
            if not self._ws_ready.is_set():
                self._ws_error = exc
            logger.warning("Meeting WebSocket server stopped", exc_info=True)
        finally:
            self._ws_ready.set()
