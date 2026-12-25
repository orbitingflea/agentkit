"""HTTP/SSE request handler and route dispatch for `WebServer`."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import stat
import urllib.parse
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any

from agentkit.chat._web_adapter import is_safe_filename
from agentkit.chat._web_http import (
    HTTPError,
    fail,
    opt_str,
    opt_title,
    parse_limit,
    segments,
)

if TYPE_CHECKING:
    from agentkit.chat.web import WebServer

logger = logging.getLogger(__name__)

_INLINE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_FILE_CHUNK = 64 * 1024
_SOCKET_TIMEOUT = 60.0

_METHOD_CHECK_ROUTES = frozenset({(0, ""), (1, ""), (2, "messages"), (2, "events")})


class WebRequestHandler(BaseHTTPRequestHandler):
    """Top-level HTTP/SSE request handler bound to a `WebServer` via subclassing."""

    web_server: WebServer
    server_version = "agentkit-chat-web"
    sys_version = ""
    timeout = _SOCKET_TIMEOUT

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s " + format, self.address_string(), *args)

    def _handle(self, method: str) -> None:
        try:
            self._route(method)
        except HTTPError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            logger.exception("agentkit-chat-web request failed: %s", self.path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"}
            )

    def _route(self, method: str) -> None:
        server = self.web_server
        if not server._local_request(
            self.headers.get("Host"), self.headers.get("Origin")
        ):
            fail(HTTPStatus.FORBIDDEN, "forbidden host or origin")
        parts = urllib.parse.urlsplit(self.path)
        segs = segments(parts.path)
        if segs == ["v1", "health"]:
            if method != "GET":
                fail(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed")
            is_up = not server._router.snapshot().closed
            status = HTTPStatus.OK if is_up else HTTPStatus.SERVICE_UNAVAILABLE
            self._send_json(status, {"ok": is_up})
            return
        if not segs or segs[0] != "v1":
            fail(HTTPStatus.NOT_FOUND, "not found")
        if not server._authorized(self.headers.get("Authorization")):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized"},
                extra={"WWW-Authenticate": "Bearer"},
            )
            return
        if len(segs) < 4 or segs[1] != "projects" or segs[3] != "threads":
            fail(HTTPStatus.NOT_FOUND, "not found")
        project, rest = segs[2], segs[4:]
        route = (method, len(rest), rest[1] if len(rest) > 1 else "")
        handler = _ROUTES.get(route)
        if handler is not None:
            handler(self, project, rest, parts.query)
        elif route[1:] in _METHOD_CHECK_ROUTES:
            fail(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed")
        else:
            fail(HTTPStatus.NOT_FOUND, "not found")

    def _handle_list_threads(self, project: str, _rest: list[str], _query: str) -> None:
        self._send_json(HTTPStatus.OK, self.web_server._list_threads(project))

    def _handle_create_thread(
        self, project: str, _rest: list[str], _query: str
    ) -> None:
        body = self._read_json()
        key = opt_str(body, "key")
        if key is None or not is_safe_filename(key):
            fail(HTTPStatus.BAD_REQUEST, "key must be a valid thread key")
        result = self.web_server._create_thread(
            project, key, opt_str(body, "session_id"), opt_title(body)
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_patch_thread(self, project: str, rest: list[str], _query: str) -> None:
        body = self._read_json()
        result = self.web_server._patch_thread(
            project, rest[0], opt_title(body), body.get("status")
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_get_messages(self, project: str, rest: list[str], query: str) -> None:
        limit = parse_limit(query)
        self._send_json(
            HTTPStatus.OK, self.web_server._thread_page(project, rest[0], limit)
        )

    def _handle_post_message(self, project: str, rest: list[str], _query: str) -> None:
        body = self._read_json()
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            fail(HTTPStatus.BAD_REQUEST, "text must be a non-empty string")
        result = self.web_server._post_message(
            project,
            rest[0],
            text,
            opt_title(body),
            opt_str(body, "session_id"),
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_stream_events(self, project: str, rest: list[str], _query: str) -> None:
        self._stream_events(project, rest[0])

    def _handle_get_file(self, project: str, rest: list[str], _query: str) -> None:
        self._send_file(project, rest[0], rest[2])

    def _read_json(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            fail(HTTPStatus.LENGTH_REQUIRED, "Content-Length required")
        ctype = self.headers.get_content_type()
        if ctype != "application/json":
            # Forces a CORS preflight for cross-site browser writes.
            fail(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "Content-Type must be application/json",
            )
        raw_len = self.headers.get("Content-Length", "")
        if not raw_len.isascii() or not raw_len.isdigit():
            fail(HTTPStatus.LENGTH_REQUIRED, "Content-Length required")
        length = int(raw_len)
        if length > self.web_server._max_body:
            self.close_connection = True
            fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            fail(HTTPStatus.BAD_REQUEST, "body must be valid JSON")
        if not isinstance(body, dict):
            fail(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
        return body

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, Any],
        extra: dict[str, str] | None = None,
    ) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, project: str, key: str, filename: str) -> None:
        path = self.web_server._adapter.resolve_file(project, key, filename)
        if path is None:
            fail(HTTPStatus.NOT_FOUND, "file not found")
        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags)
        except OSError:
            fail(HTTPStatus.NOT_FOUND, "file not found")
        with os.fdopen(fd, "rb") as fp:
            st = os.fstat(fp.fileno())
            if not stat.S_ISREG(st.st_mode):
                fail(HTTPStatus.NOT_FOUND, "file not found")
            ctype = mimetypes.guess_type(filename)[0]
            ctype = ctype or "application/octet-stream"
            mode = "inline" if ctype in _INLINE_TYPES else "attachment"
            quoted = urllib.parse.quote(filename, safe="")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(st.st_size))
            self.send_header(
                "Content-Disposition", f"{mode}; filename*=UTF-8''{quoted}"
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "sandbox")
            self.send_header("Cache-Control", "private, no-cache")
            self.end_headers()
            remaining = st.st_size
            while remaining > 0 and (chunk := fp.read(_FILE_CHUNK)):
                chunk = chunk[:remaining]
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _stream_events(self, project: str, key: str) -> None:
        server = self.web_server
        sub = server._subscribe(project, key)
        if sub is None:
            fail(HTTPStatus.SERVICE_UNAVAILABLE, "server is closing")
        self.close_connection = True
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            busy = server._adapter.is_busy(project, key)
            self._write_event("ready", {"busy": busy})
            while True:
                event = sub.get(server._keepalive)
                if event is not None:
                    self._write_event(*event)
                elif sub.closed:
                    return
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except OSError:
            return
        finally:
            server._unsubscribe(sub)

    def _write_event(self, name: str, data: dict[str, Any]) -> None:
        payload = json.dumps(data, ensure_ascii=False)
        self.wfile.write(f"event: {name}\ndata: {payload}\n\n".encode())
        self.wfile.flush()


_RouteHandler = Callable[[WebRequestHandler, str, list[str], str], None]

_ROUTES: dict[tuple[str, int, str], _RouteHandler] = {
    ("GET", 0, ""): WebRequestHandler._handle_list_threads,
    ("POST", 0, ""): WebRequestHandler._handle_create_thread,
    ("PATCH", 1, ""): WebRequestHandler._handle_patch_thread,
    ("GET", 2, "messages"): WebRequestHandler._handle_get_messages,
    ("POST", 2, "messages"): WebRequestHandler._handle_post_message,
    ("GET", 2, "events"): WebRequestHandler._handle_stream_events,
    ("GET", 3, "files"): WebRequestHandler._handle_get_file,
}


def make_handler(server: WebServer) -> type[BaseHTTPRequestHandler]:
    """Return a `WebRequestHandler` subclass bound to `server`."""

    class BoundHandler(WebRequestHandler):
        web_server = server

    return BoundHandler
