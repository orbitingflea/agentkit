"""Abortable HTTP and WebSocket socket tracking for `T3Client` and `CdpClient`."""

from __future__ import annotations

import base64
import contextlib
import errno
import http.client
import os
import selectors
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

_DNS_MAX_WORKERS = 16
_DNS_IDLE_TIMEOUT = 60.0
_MAX_PROXY_HEADER_BYTES = 64 * 1024
_SUPPORTED_PROXY_SCHEMES = frozenset({"http", "https"})


@dataclass
class _DnsJob:
    host: str
    port: int
    done: threading.Event
    cancelled: bool = False
    finished: bool = False
    infos: list[Any] | None = None
    error: Exception | None = None


@dataclass(frozen=True)
class _ProxySpec:
    scheme: str
    host: str
    port: int
    username: str | None
    password: str | None


_DNS_COND = threading.Condition()
_DNS_PENDING: deque[_DnsJob] = deque()
_DNS_IDLE = 0
_DNS_TOTAL = 0


def _dns_worker() -> None:
    global _DNS_IDLE, _DNS_TOTAL
    last_job: _DnsJob | None = None
    try:
        while True:
            with _DNS_COND:
                if last_job is not None:
                    last_job.finished = True
                    last_job.done.set()
                    last_job = None
                if not _DNS_PENDING:
                    deadline = time.monotonic() + _DNS_IDLE_TIMEOUT
                    _DNS_IDLE += 1
                    try:
                        while not _DNS_PENDING:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            _DNS_COND.wait(remaining)
                    finally:
                        _DNS_IDLE -= 1
                    if not _DNS_PENDING:
                        return
                job = _DNS_PENDING.popleft()
                if job.cancelled:
                    continue
            last_job = job
            try:
                job.infos = socket.getaddrinfo(
                    job.host, job.port, 0, socket.SOCK_STREAM
                )
            except (OSError, TypeError, ValueError) as exc:
                job.error = exc
    finally:
        with _DNS_COND:
            if last_job is not None:
                last_job.finished = True
                last_job.done.set()
            _DNS_TOTAL -= 1


def _submit_dns(job: _DnsJob) -> None:
    global _DNS_TOTAL
    with _DNS_COND:
        _DNS_PENDING.append(job)
        if _DNS_IDLE >= len(_DNS_PENDING):
            _DNS_COND.notify()
        elif _DNS_TOTAL < _DNS_MAX_WORKERS:
            _DNS_TOTAL += 1
            try:
                threading.Thread(
                    target=_dns_worker,
                    name="agentkit-dns-resolver",
                    daemon=True,
                ).start()
            except BaseException:
                _DNS_TOTAL -= 1
                with contextlib.suppress(ValueError):
                    _DNS_PENDING.remove(job)
                raise


def _cancel_dns(job: _DnsJob) -> None:
    with _DNS_COND:
        job.cancelled = True
        with contextlib.suppress(ValueError):
            _DNS_PENDING.remove(job)


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("timed out")
    return remaining


def _close_socket_quietly(
    sock: socket.socket | None, *, shutdown: bool = False
) -> None:
    if sock is None:
        return
    if shutdown:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError):
        sock.close()


def _encode_host(host: str) -> str:
    return host if ":" in host else host.encode("idna").decode("ascii")


def _get_ws_proxy(host: str, port: int, secure: bool) -> str | None:
    if urllib.request.proxy_bypass(f"{host}:{port}"):
        return None
    proxies = urllib.request.getproxies()
    schemes = ("wss", "https", "socks") if secure else ("ws", "https", "http", "socks")
    for scheme in schemes:
        proxy = proxies.get(scheme)
        if proxy is not None:
            if scheme == "socks" and proxy.startswith("http://"):
                return "socks5h://" + proxy[7:]
            return proxy
    return None


def _parse_proxy(proxy: str) -> _ProxySpec:
    from websockets.exceptions import InvalidProxy

    parsed = urllib.parse.urlparse(proxy)
    scheme = parsed.scheme.lower()
    if scheme not in _SUPPORTED_PROXY_SCHEMES:
        raise InvalidProxy(proxy, f"scheme {parsed.scheme} isn't supported")
    if (
        not parsed.hostname
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise InvalidProxy(proxy, "invalid proxy URL")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
        host = _encode_host(parsed.hostname)
    except ValueError as exc:
        raise InvalidProxy(proxy, "invalid proxy host or port") from exc
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in host):
        raise InvalidProxy(proxy, "hostname contains invalid characters")
    username, password = parsed.username, parsed.password
    if username is not None:
        if password is None:
            raise InvalidProxy(proxy, "username provided without password")
        try:
            username = urllib.parse.unquote(username, errors="strict")
            password = urllib.parse.unquote(password, errors="strict")
        except UnicodeDecodeError as exc:
            raise InvalidProxy(proxy, "credentials aren't valid UTF-8") from exc
    return _ProxySpec(scheme, host, port, username, password)


def _read_http_connect_response(sock: socket.socket, deadline: float) -> None:
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidProxyMessage, InvalidProxyStatus
    from websockets.http11 import Response

    bad_msg = "did not receive a valid HTTP response from proxy"
    buf = bytearray()
    while not buf.endswith(b"\r\n\r\n"):
        if len(buf) >= _MAX_PROXY_HEADER_BYTES:
            raise InvalidProxyMessage(bad_msg)
        sock.settimeout(_remaining_timeout(deadline))
        chunk = sock.recv(1)
        if not chunk:
            raise InvalidProxyMessage(bad_msg)
        buf.extend(chunk)
    parts = buf.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
    if (
        len(parts) < 2
        or parts[0] not in ("HTTP/1.0", "HTTP/1.1")
        or len(parts[1]) != 3
        or not parts[1].isdigit()
    ):
        raise InvalidProxyMessage(bad_msg)
    status_code = int(parts[1])
    if not (200 <= status_code < 300):
        reason = parts[2] if len(parts) == 3 else ""
        raise InvalidProxyStatus(Response(status_code, reason, Headers()))


def _negotiate_http_proxy(
    raw_sock: socket.socket,
    proxy: _ProxySpec,
    target_host: str,
    target_port: int,
    deadline: float,
) -> tuple[socket.socket, ssl.SSLContext | None]:
    proxy_ssl_ctx: ssl.SSLContext | None = None
    sock: socket.socket = raw_sock
    if proxy.scheme == "https":
        proxy_ssl_ctx = ssl.create_default_context()
        raw_sock.settimeout(_remaining_timeout(deadline))
        sock = proxy_ssl_ctx.wrap_socket(raw_sock, server_hostname=proxy.host)
    try:
        host_ascii = _encode_host(target_host)
        authority = (
            f"[{host_ascii}]:{target_port}"
            if ":" in host_ascii
            else f"{host_ascii}:{target_port}"
        )
        lines = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
        if proxy.username is not None:
            assert proxy.password is not None
            cred = base64.b64encode(
                f"{proxy.username}:{proxy.password}".encode()
            ).decode("ascii")
            lines.append(f"Proxy-Authorization: Basic {cred}")
        sock.settimeout(_remaining_timeout(deadline))
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        _read_http_connect_response(sock, deadline)
        sock.settimeout(None)
        return sock, proxy_ssl_ctx
    except BaseException:
        if sock is not raw_sock:
            _close_socket_quietly(sock)
        raise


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
        self._local = threading.local()
        self._resolve_wakes: set[threading.Event] = set()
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
            for resolve_wake in self._resolve_wakes:
                resolve_wake.set()
            self._resolve_wakes.clear()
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
        remaining = None if deadline is None else _remaining_timeout(deadline)
        done = threading.Event()
        job = _DnsJob(host=host, port=port, done=done)
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError(self._closed_error)
            self._resolve_wakes.add(done)
        try:
            _submit_dns(job)
            done.wait(remaining)
            self.check_open()
            if not job.finished:
                raise TimeoutError("timed out")
            if job.error is not None:
                raise job.error
            if not job.infos:
                raise OSError("getaddrinfo returns an empty list")
            return job.infos
        finally:
            _cancel_dns(job)
            with self._lock:
                self._resolve_wakes.discard(done)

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
                _close_socket_quietly(sock)
            except BaseException:
                _close_socket_quietly(sock)
                raise
        self.check_open()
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
                            None if deadline is None else _remaining_timeout(deadline)
                        )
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
        """Open a WebSocket with TCP, proxy, TLS, and upgrade abortable on close."""
        from websockets.sync.client import connect
        from websockets.uri import parse_uri

        self.check_open()
        ws_uri = parse_uri(url)
        effective_proxy = (
            _get_ws_proxy(ws_uri.host, ws_uri.port, ws_uri.secure)
            if proxy is True
            else proxy
        )
        parsed_proxy = (
            _parse_proxy(effective_proxy) if effective_proxy is not None else None
        )
        deadline = time.monotonic() + open_timeout
        target = (
            (parsed_proxy.host, parsed_proxy.port)
            if parsed_proxy is not None
            else (ws_uri.host, ws_uri.port)
        )
        raw_sock = self.create_connection(target, _remaining_timeout(deadline))
        raw_sock.settimeout(None)
        abort_handle = self._register_http(raw_sock)
        if abort_handle is None:
            _close_socket_quietly(raw_sock, shutdown=True)
            raise RuntimeError(self._closed_error)
        tunnel_sock: socket.socket = raw_sock
        proxy_ssl_ctx: ssl.SSLContext | None = None
        try:
            if parsed_proxy is not None:
                tunnel_sock, proxy_ssl_ctx = _negotiate_http_proxy(
                    raw_sock, parsed_proxy, ws_uri.host, ws_uri.port, deadline
                )
            connect_kwargs: dict[str, Any] = {
                "sock": tunnel_sock,
                "proxy": None,
                "open_timeout": _remaining_timeout(deadline),
                "close_timeout": close_timeout,
                "max_size": max_size,
                "create_connection": self.ws_connection_type(),
            }
            if proxy_ssl_ctx is not None and ws_uri.secure:
                connect_kwargs["proxy_ssl"] = proxy_ssl_ctx
            ws = connect(url, **connect_kwargs)
            if self._closed.is_set():
                with contextlib.suppress(OSError):
                    ws.close_socket()
                raise RuntimeError(self._closed_error)
            return ws
        except BaseException as exc:
            _close_socket_quietly(tunnel_sock)
            if tunnel_sock is not raw_sock:
                _close_socket_quietly(raw_sock)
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
                _close_socket_quietly(handle)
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
            _close_socket_quietly(handle)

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
                _close_socket_quietly(sock, shutdown=True)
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
