"""JSON over HTTP behind the bearer tokens that the store issues."""

from __future__ import annotations

import io
import ipaddress
import json
import signal
import socket
import sqlite3
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from agentkit._store_access._tokens import authenticate
from agentkit._store_access._types import StoreError, StoreHttpError

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer


def _parse_content_length(
    raw_values: list[str] | None,
    max_bytes: int | None,
) -> int:
    if not raw_values:
        raise StoreHttpError(411, "Content-Length header is required")
    if len(raw_values) != 1:
        raise StoreHttpError(400, "duplicate Content-Length header")
    stripped = raw_values[0].strip()
    if not stripped.isascii() or not stripped.isdigit():
        raise StoreHttpError(400, "invalid Content-Length header")
    try:
        length = int(stripped)
    except ValueError as exc:
        raise StoreHttpError(400, "invalid Content-Length header") from exc
    if max_bytes is not None and length > max_bytes:
        raise StoreHttpError(413, "payload too large")
    return length


class _RequestBody(io.RawIOBase):
    """Exactly `length` bytes of a request, or an error if the client sends fewer."""

    def __init__(self, stream: io.BufferedIOBase, length: int) -> None:
        self._stream = stream
        self._remaining = length

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer) -> int:
        view = memoryview(buffer)[: self._remaining]
        count = self._stream.readinto(view)
        if view and not count:
            raise StoreHttpError(400, "incomplete request body")
        self._remaining -= count
        return count


def _extract_bearer_token(header: str | None) -> str:
    if not header:
        raise StoreHttpError(401, "missing bearer token")
    parts = header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise StoreHttpError(401, "invalid Authorization header")
    return parts[1].strip()


def _address_family(host: str, port: int) -> socket.AddressFamily:
    if not host:
        return socket.AF_INET
    try:
        return (
            socket.AF_INET6
            if ipaddress.ip_address(host).version == 6
            else socket.AF_INET
        )
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return socket.AF_INET
    families = [info[0] for info in infos]
    if socket.AF_INET in families:
        return socket.AF_INET
    if socket.AF_INET6 in families:
        return socket.AF_INET6
    return socket.AF_INET


class TokenHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server for clients that hold an issued token."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[TokenRequestHandler],
        *,
        tokens_path: Path,
    ) -> None:
        self.address_family = _address_family(*server_address)
        self.tokens_path = tokens_path
        super().__init__(server_address, handler)

    def serve_until_stopped(self) -> None:
        """Answer requests until SIGINT or SIGTERM, then close."""

        def _stop(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, _stop)
        try:
            self.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous)
            self.server_close()


class TokenRequestHandler(BaseHTTPRequestHandler):
    """Request handler that checks the token and answers in JSON."""

    timeout = 60.0
    error_status: ClassVar[tuple[tuple[type[Exception], int], ...]] = ()
    _response_started = False

    def authenticate(self) -> str:
        assert isinstance(self.server, TokenHTTPServer)
        token = _extract_bearer_token(self.headers.get("Authorization"))
        owner = authenticate(self.server.tokens_path, token)
        if owner is None:
            raise StoreHttpError(401, "invalid bearer token")
        return owner

    def request_body(self, max_bytes: int | None) -> io.BufferedReader:
        length = _parse_content_length(
            self.headers.get_all("Content-Length"), max_bytes
        )
        return io.BufferedReader(_RequestBody(self.rfile, length))

    def read_json(self, max_bytes: int) -> dict[str, Any]:
        """Return the JSON object in the request body."""
        body = self.request_body(max_bytes).read()
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise StoreHttpError(400, "invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise StoreHttpError(400, "JSON object body is required")
        return payload

    def send_json(
        self,
        status: int,
        payload: dict[str, object],
        *,
        headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self._response_started = True
        super().end_headers()

    def _send_error(self, status: int, message: str) -> None:
        if self._response_started:
            self.close_connection = True
            return
        self._headers_buffer = []
        self.send_json(status, {"error": message})

    def dispatch(self, handler: Callable[[], None]) -> None:
        self._response_started = False
        try:
            if "Transfer-Encoding" in self.headers:
                raise StoreHttpError(501, "Transfer-Encoding is not supported")
            handler()
        except TimeoutError:
            raise
        except StoreHttpError as exc:
            self._send_error(exc.status, exc.message)
        except tuple(kind for kind, _ in self.error_status) as exc:
            status = next(s for kind, s in self.error_status if isinstance(exc, kind))
            self._send_error(status, str(exc))
        except (OSError, StoreError, sqlite3.Error):
            self._send_error(500, "internal server error")
