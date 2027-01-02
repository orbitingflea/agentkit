"""Abortable HTTP and WebSocket socket tracking for `T3Client` and `CdpClient`."""

from __future__ import annotations

import contextlib
import errno
import http.client
import ipaddress
import os
import selectors
import socket
import ssl
import threading
import time
import urllib.request
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection


class CloseTracker:
    """Track active HTTP sockets and WebSockets so `close()` aborts them immediately."""

    def __init__(
        self,
        *handlers: urllib.request.BaseHandler,
        closed_error: str = "T3 client is closed",
    ) -> None:
        self._closed_error = closed_error
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._local = threading.local()
        self._connect_wakes: set[int] = set()
        self._http_socks: set[socket.socket] = set()
        self._ws_conns: set[ClientConnection] = set()
        self._opener = self._build_opener(handlers)

    @property
    def closed(self) -> bool:
        """Return whether `close()` has been called."""
        return self._closed.is_set()

    def check_open(self) -> None:
        """Raise `RuntimeError` once closed."""
        if self._closed.is_set():
            raise RuntimeError(self._closed_error)

    def wait(self, delay: float) -> None:
        """Sleep up to `delay` seconds, raising immediately if closed."""
        if self._closed.wait(delay):
            raise RuntimeError(self._closed_error)

    def close(self) -> None:
        """Abort every active HTTP socket, connect attempt, and WebSocket."""
        with self._lock:
            self._closed.set()
            self._cond.notify_all()
            for wake_w in self._connect_wakes:
                with contextlib.suppress(OSError):
                    os.write(wake_w, b"\x01")
            self._connect_wakes.clear()
            for sock in self._http_socks:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            self._http_socks.clear()
            ws_conns = list(self._ws_conns)
            self._ws_conns.clear()
        for ws in ws_conns:
            with contextlib.suppress(OSError):
                ws.close_socket()

    def _resolve_host(self, host: str, port: int, deadline: float | None) -> list[Any]:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        result: list[Any] | None = None
        error: BaseException | None = None
        done = False

        def resolve() -> None:
            nonlocal result, error, done
            res: list[Any] | None = None
            err: BaseException | None = None
            try:
                res = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                with self._cond:
                    result = res
                    error = err
                    done = True
                    self._cond.notify_all()

        threading.Thread(
            target=resolve, name="agentkit-dns-resolve", daemon=True
        ).start()
        with self._cond:
            while not done:
                if self._closed.is_set():
                    raise RuntimeError(self._closed_error)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    raise TimeoutError("timed out")
                self._cond.wait(remaining)
            if self._closed.is_set():
                raise RuntimeError(self._closed_error)
            if error is not None:
                raise error
            if result is None:
                raise OSError("address resolution failed")
            return result

    def create_connection(
        self,
        address: tuple[str, int],
        timeout: object = None,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        """Open a TCP socket that `close()` aborts immediately while connecting."""
        self.check_open()
        host, port = address
        timeout_s = (
            float(timeout)
            if isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
            else None
        )
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        infos = self._resolve_host(host, port, deadline)
        if not infos:
            raise OSError("getaddrinfo returns an empty list")
        last_err: OSError | None = None
        for af, socktype, proto, _, sa in infos:
            self.check_open()
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                if source_address:
                    sock.bind(source_address)
                self._connect_socket(sock, sa, deadline)
                sock.settimeout(timeout_s)
                return sock
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
            except BaseException:
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
                raise
        assert last_err is not None
        raise last_err

    def _connect_socket(
        self, sock: socket.socket, sa: Any, deadline: float | None
    ) -> None:
        wake_r, wake_w = os.pipe()
        try:
            os.set_blocking(wake_w, False)
            with self._lock:
                if self._closed.is_set():
                    raise RuntimeError(self._closed_error)
                self._connect_wakes.add(wake_w)
            sock.setblocking(False)
            err = sock.connect_ex(sa)
            if err in (errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY):
                with selectors.DefaultSelector() as sel:
                    sel.register(wake_r, selectors.EVENT_READ, "wake")
                    sel.register(sock, selectors.EVENT_WRITE, "sock")
                    while True:
                        remaining = (
                            None
                            if deadline is None
                            else max(0.0, deadline - time.monotonic())
                        )
                        if remaining is not None and remaining <= 0.0:
                            raise TimeoutError("timed out")
                        events = sel.select(remaining)
                        ready = {key.data for key, _ in events}
                        if "wake" in ready or self._closed.is_set():
                            raise RuntimeError(self._closed_error)
                        if "sock" in ready:
                            break
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError("timed out")
                err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if err != 0:
                raise OSError(err, os.strerror(err))
        finally:
            with self._lock:
                self._connect_wakes.discard(wake_w)
            with contextlib.suppress(OSError):
                os.close(wake_r)
            with contextlib.suppress(OSError):
                os.close(wake_w)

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
                call_socks.clear()
                resp.close()
        except Exception as exc:
            if self._closed.is_set() and not isinstance(exc, RuntimeError):
                raise RuntimeError(self._closed_error) from exc
            raise
        finally:
            self._unregister_http(call_socks)
            call_socks.clear()
            self._local.call_socks = None
        self.check_open()
        return body

    def connect_ws(
        self,
        url: str,
        *,
        open_timeout: float,
        close_timeout: float,
        max_size: int,
        proxy: str | Literal[True] | None = True,
    ) -> ClientConnection:
        """Open a WebSocket with TCP, TLS, and upgrade handshake abortable on close."""
        from websockets.sync.client import (
            USER_AGENT,
            Deadline,
            connect,
            parse_proxy,
            prepare_connect_request,
            read_connect_response,
        )
        from websockets.uri import get_proxy, parse_uri

        self.check_open()
        ws_uri = parse_uri(url)
        effective_proxy = get_proxy(ws_uri) if proxy is True else proxy
        proxy_parsed = (
            parse_proxy(effective_proxy) if effective_proxy is not None else None
        )
        if proxy_parsed is not None and proxy_parsed.scheme not in ("http", "https"):
            try:
                ws = connect(
                    url,
                    proxy=effective_proxy,
                    open_timeout=open_timeout,
                    close_timeout=close_timeout,
                    max_size=max_size,
                    create_connection=self.ws_connection_type(),
                )
            except Exception as exc:
                if self._closed.is_set() and not isinstance(exc, RuntimeError):
                    raise RuntimeError(self._closed_error) from exc
                raise
            if self._closed.is_set():
                with contextlib.suppress(OSError):
                    ws.close_socket()
                raise RuntimeError(self._closed_error)
            return ws
        deadline = time.monotonic() + open_timeout
        target = (
            (proxy_parsed.host, proxy_parsed.port)
            if proxy_parsed is not None
            else (ws_uri.host, ws_uri.port)
        )
        raw_sock = self.create_connection(target, open_timeout)
        raw_sock.settimeout(None)
        abort_handle = self._register_http(raw_sock)
        if abort_handle is None:
            with contextlib.suppress(OSError):
                raw_sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                raw_sock.close()
            raise RuntimeError(self._closed_error)
        tunnel_sock: socket.socket = raw_sock
        proxy_ssl: ssl.SSLContext | None = None
        try:
            if proxy_parsed is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out")
                if proxy_parsed.scheme == "https":
                    proxy_ssl = ssl.create_default_context()
                    tunnel_sock.settimeout(remaining)
                    tunnel_sock = proxy_ssl.wrap_socket(
                        tunnel_sock, server_hostname=proxy_parsed.host
                    )
                    tunnel_sock.settimeout(None)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out")
                tunnel_sock.settimeout(remaining)
                tunnel_sock.sendall(
                    prepare_connect_request(proxy_parsed, ws_uri, USER_AGENT)
                )
                tunnel_sock.settimeout(None)
                read_connect_response(
                    tunnel_sock, Deadline(max(0.0, deadline - time.monotonic()))
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out")
            ws = connect(
                url,
                sock=tunnel_sock,
                proxy_ssl=proxy_ssl,
                open_timeout=remaining,
                close_timeout=close_timeout,
                max_size=max_size,
                create_connection=self.ws_connection_type(),
            )
            if self._closed.is_set():
                with contextlib.suppress(OSError):
                    ws.close_socket()
                raise RuntimeError(self._closed_error)
            return ws
        except BaseException as exc:
            with contextlib.suppress(OSError):
                tunnel_sock.close()
            if tunnel_sock is not raw_sock:
                with contextlib.suppress(OSError):
                    raw_sock.close()
            if (
                self._closed.is_set()
                and isinstance(exc, Exception)
                and not isinstance(exc, RuntimeError)
            ):
                raise RuntimeError(self._closed_error) from exc
            raise
        finally:
            self._unregister_http((abort_handle,))

    def ws_connection_type(self) -> type[ClientConnection]:
        """Return a `ClientConnection` subclass registered with this tracker."""
        from websockets.sync.client import ClientConnection as SyncClientConnection

        tracker = self

        class _TrackedWs(SyncClientConnection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                if not tracker._register_ws(self):
                    super().close_socket()
                    raise RuntimeError(tracker._closed_error)

            def close(self, code: int = 1000, reason: str = "") -> None:
                try:
                    super().close(code, reason)
                finally:
                    tracker._unregister_ws(self)

            def close_socket(self) -> None:
                tracker._unregister_ws(self)
                super().close_socket()

        return _TrackedWs

    def _register_http(self, sock: socket.socket) -> socket.socket | None:
        handle = sock.dup()
        with self._lock:
            if self._closed.is_set():
                with contextlib.suppress(OSError):
                    handle.close()
                return None
            self._http_socks.add(handle)
        call_socks: list[socket.socket] | None = getattr(
            self._local, "call_socks", None
        )
        if call_socks is not None:
            call_socks.append(handle)
        return handle

    def _unregister_http(self, socks: Iterable[socket.socket]) -> None:
        handles = tuple(socks)
        if not handles:
            return
        with self._lock:
            self._http_socks.difference_update(handles)
        for handle in handles:
            with contextlib.suppress(OSError):
                handle.close()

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
        self, handlers: tuple[urllib.request.BaseHandler, ...]
    ) -> urllib.request.OpenerDirector:
        tracker = self

        def create_and_register(
            address: tuple[str, int],
            timeout: object = None,
            source_address: tuple[str, int] | None = None,
        ) -> socket.socket:
            sock = tracker.create_connection(address, timeout, source_address)
            if tracker._register_http(sock) is None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    sock.close()
                raise RuntimeError(tracker._closed_error)
            return sock

        class _HttpConn(http.client.HTTPConnection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._create_connection = create_and_register

        class _HttpsConn(http.client.HTTPSConnection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._create_connection = create_and_register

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

        return urllib.request.build_opener(*handlers, _HttpHandler(), _HttpsHandler())
