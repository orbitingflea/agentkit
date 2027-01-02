"""Abortable HTTP and WebSocket socket tracking for `T3Client`."""

from __future__ import annotations

import contextlib
import http.client
import socket
import threading
import urllib.request
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection


class CloseTracker:
    """Track active HTTP sockets and WebSockets so `close()` aborts them immediately."""

    def __init__(self, redirect_handler: urllib.request.BaseHandler) -> None:
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._local = threading.local()
        self._http_socks: set[socket.socket] = set()
        self._ws_conns: set[ClientConnection] = set()
        self._opener = self._build_opener(redirect_handler)

    @property
    def closed(self) -> bool:
        """Return whether `close()` has been called."""
        return self._closed.is_set()

    def check_open(self) -> None:
        """Raise `RuntimeError` once closed."""
        if self._closed.is_set():
            raise RuntimeError("T3 client is closed")

    def wait(self, delay: float) -> None:
        """Sleep up to `delay` seconds, raising immediately if closed."""
        if self._closed.wait(delay):
            raise RuntimeError("T3 client is closed")

    def close(self) -> None:
        """Abort every active HTTP socket and WebSocket and reject new calls."""
        with self._lock:
            self._closed.set()
            http_socks = list(self._http_socks)
            self._http_socks.clear()
            ws_conns = list(self._ws_conns)
            self._ws_conns.clear()
        for sock in http_socks:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        for ws in ws_conns:
            with contextlib.suppress(OSError):
                ws.close_socket()

    def open_http(
        self, request: urllib.request.Request, timeout: float, max_bytes: int
    ) -> bytes:
        """Execute one HTTP request with its socket registered for shutdown abort."""
        self.check_open()
        call_socks: list[socket.socket] = []
        self._local.call_socks = call_socks
        try:
            resp = self._opener.open(request, timeout=timeout)
            try:
                body: bytes = resp.read(max_bytes)
            finally:
                self._unregister_http(call_socks)
                resp.close()
        finally:
            self._unregister_http(call_socks)
            self._local.call_socks = None
        self.check_open()
        return body

    def ws_connection_type(self) -> type[ClientConnection]:
        """Return a `ClientConnection` subclass registered with this tracker."""
        from websockets.sync.client import ClientConnection as SyncClientConnection

        tracker = self

        class _TrackedWs(SyncClientConnection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                if not tracker._register_ws(self):
                    super().close_socket()
                    raise RuntimeError("T3 client is closed")

            def close(self, code: int = 1000, reason: str = "") -> None:
                try:
                    super().close(code, reason)
                finally:
                    tracker._unregister_ws(self)

            def close_socket(self) -> None:
                tracker._unregister_ws(self)
                super().close_socket()

        return _TrackedWs

    def _register_http(self, sock: socket.socket) -> bool:
        with self._lock:
            if self._closed.is_set():
                return False
            self._http_socks.add(sock)
        call_socks: list[socket.socket] | None = getattr(
            self._local, "call_socks", None
        )
        if call_socks is not None:
            call_socks.append(sock)
        return True

    def _unregister_http(self, socks: Iterable[socket.socket]) -> None:
        with self._lock:
            self._http_socks.difference_update(socks)

    def _register_ws(self, ws: ClientConnection) -> bool:
        with self._lock:
            if self._closed.is_set():
                return False
            self._ws_conns.add(ws)
            return True

    def _unregister_ws(self, ws: ClientConnection) -> None:
        with self._lock:
            self._ws_conns.discard(ws)

    def _build_opener(
        self, redirect_handler: urllib.request.BaseHandler
    ) -> urllib.request.OpenerDirector:
        tracker = self

        def on_connect(
            conn: http.client.HTTPConnection, connect_fn: Callable[[], None]
        ) -> None:
            tracker.check_open()
            connect_fn()
            if conn.sock is not None and not tracker._register_http(conn.sock):
                with contextlib.suppress(OSError):
                    conn.sock.shutdown(socket.SHUT_RDWR)
                http.client.HTTPConnection.close(conn)
                raise RuntimeError("T3 client is closed")

        class _HttpConn(http.client.HTTPConnection):
            def connect(self) -> None:
                on_connect(self, super().connect)

        class _HttpsConn(http.client.HTTPSConnection):
            def connect(self) -> None:
                on_connect(self, super().connect)

        class _HttpHandler(urllib.request.HTTPHandler):
            def http_open(
                self, req: urllib.request.Request
            ) -> http.client.HTTPResponse:
                return self.do_open(_HttpConn, req)

        class _HttpsHandler(urllib.request.HTTPSHandler):
            def https_open(
                self, req: urllib.request.Request
            ) -> http.client.HTTPResponse:
                return self.do_open(_HttpsConn, req)

        return urllib.request.build_opener(
            redirect_handler, _HttpHandler(), _HttpsHandler()
        )
