"""Abortable HTTP and WebSocket socket tracking for `T3Client` and `CdpClient`."""

from __future__ import annotations

import base64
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
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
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


def _finish_dns(job: _DnsJob | None) -> None:
    if job is not None:
        job.finished = True
        job.done.set()


def _dns_worker() -> None:
    global _DNS_IDLE, _DNS_TOTAL
    last_job: _DnsJob | None = None
    counted = True
    try:
        while True:
            with _DNS_COND:
                _finish_dns(last_job)
                last_job = None
                deadline = time.monotonic() + _DNS_IDLE_TIMEOUT
                while not _DNS_PENDING:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        _DNS_TOTAL -= 1
                        counted = False
                        return
                    _DNS_IDLE += 1
                    try:
                        _DNS_COND.wait(remaining)
                    finally:
                        _DNS_IDLE -= 1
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
        if counted:
            with _DNS_COND:
                _finish_dns(last_job)
                _DNS_TOTAL -= 1


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("timed out")
    return remaining


def _close_quietly(*socks: socket.socket | None, shutdown: bool = False) -> None:
    for sock in socks:
        if sock is None:
            continue
        if shutdown:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        with suppress(OSError):
            sock.close()


def _encode_host(host: str) -> str:
    return host if ":" in host else host.encode("idna").decode("ascii")


def _get_ws_proxy(host: str, port: int, secure: bool) -> str | None:
    if urllib.request.proxy_bypass(f"{host}:{port}"):
        return None
    proxies = urllib.request.getproxies()
    schemes = ("wss", "https", "socks") if secure else ("ws", "https", "http", "socks")
    for scheme in schemes:
        if (proxy := proxies.get(scheme)) is not None:
            if scheme == "socks" and proxy.startswith("http://"):
                return "socks5h://" + proxy[7:]
            return proxy
    return None


def _parse_proxy(proxy: str) -> _ProxySpec:
    from websockets.exceptions import InvalidProxy

    try:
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
            raise ValueError("invalid proxy URL")
        port = parsed.port or (443 if scheme == "https" else 80)
        host = _encode_host(parsed.hostname)
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in host):
            raise ValueError("hostname contains invalid characters")
        username, password = parsed.username, parsed.password
        if username is not None:
            if password is None:
                raise ValueError("username provided without password")
            username = urllib.parse.unquote(username, errors="strict")
            password = urllib.parse.unquote(password, errors="strict")
    except ValueError as exc:
        raise InvalidProxy(proxy, str(exc)) from exc
    return _ProxySpec(scheme, host, port, username, password)


def _negotiate_http_proxy(
    raw_sock: socket.socket,
    proxy: _ProxySpec,
    target_host: str,
    target_port: int,
    deadline: float,
) -> tuple[socket.socket, ssl.SSLContext | None]:
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidProxyMessage, InvalidProxyStatus
    from websockets.http11 import Response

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
        if proxy.username is not None and proxy.password is not None:
            cred = base64.b64encode(
                f"{proxy.username}:{proxy.password}".encode()
            ).decode("ascii")
            lines.append(f"Proxy-Authorization: Basic {cred}")
        sock.settimeout(_remaining_timeout(deadline))
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        bad_msg = "did not receive a valid HTTP response from proxy"
        buf = bytearray()
        while not buf.endswith(b"\r\n\r\n"):
            if len(buf) >= _MAX_PROXY_HEADER_BYTES:
                raise InvalidProxyMessage(bad_msg)
            sock.settimeout(_remaining_timeout(deadline))
            if not (chunk := sock.recv(1)):
                raise InvalidProxyMessage(bad_msg)
            buf.extend(chunk)
        parts = buf.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
        if (
            len(parts) < 2
            or parts[0] not in ("HTTP/1.0", "HTTP/1.1")
            or len(parts[1]) != 3
            or not (parts[1].isascii() and parts[1].isdigit())
        ):
            raise InvalidProxyMessage(bad_msg)
        status_code = int(parts[1])
        if not (200 <= status_code < 300):
            reason = parts[2] if len(parts) == 3 else ""
            raise InvalidProxyStatus(Response(status_code, reason, Headers()))
        sock.settimeout(None)
        return sock, proxy_ssl_ctx
    except BaseException:
        if sock is not raw_sock:
            _close_quietly(sock)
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
                with suppress(OSError):
                    os.write(wake_w, b"\x01")
            self._connect_wakes.clear()
            for sock in self._http_socks:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            self._http_socks.clear()
            ws_conns = list(self._ws_conns)
            self._ws_conns.clear()
        for ws in ws_conns:
            with suppress(OSError):
                ws.close_socket()

    def _resolve_host(self, host: str, port: int, deadline: float | None) -> list[Any]:
        global _DNS_TOTAL
        remaining = None if deadline is None else _remaining_timeout(deadline)
        done = threading.Event()
        job = _DnsJob(host=host, port=port, done=done)
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError(self._closed_error)
            self._resolve_wakes.add(done)
        try:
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
                        with suppress(ValueError):
                            _DNS_PENDING.remove(job)
                        raise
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
            with _DNS_COND:
                job.cancelled = True
                with suppress(ValueError):
                    _DNS_PENDING.remove(job)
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
            except BaseException as exc:
                _close_quietly(sock)
                if isinstance(exc, OSError):
                    last_err = exc
                    continue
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
                        ready = {key.data for key, _ in sel.select(remaining)}
                        if "wake" in ready or self._closed.is_set():
                            raise RuntimeError(self._closed_error)
                        if "sock" in ready:
                            break
                err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if err != 0:
                raise OSError(err, os.strerror(err))
        finally:
            with self._lock:
                self._connect_wakes.discard(wake_w)
            for fd in (wake_r, wake_w):
                with suppress(OSError):
                    os.close(fd)

    def _reraise_if_closed(self, exc: BaseException) -> None:
        if (
            self._closed.is_set()
            and isinstance(exc, Exception)
            and not isinstance(exc, RuntimeError)
        ):
            raise RuntimeError(self._closed_error) from exc

    def _open_tracked_socket(
        self,
        address: tuple[str, int],
        timeout: object = None,
        source_address: tuple[str, int] | None = None,
    ) -> tuple[socket.socket, socket.socket]:
        sock = self.create_connection(address, timeout, source_address)
        handle = self._register_http(sock)
        if handle is None:
            _close_quietly(sock, shutdown=True)
            raise RuntimeError(self._closed_error)
        return sock, handle

    def open_http(
        self, request: urllib.request.Request, timeout: float, max_bytes: int
    ) -> bytes:
        """Execute one HTTP request with its socket registered for shutdown abort."""
        self.check_open()
        call_socks: list[socket.socket] = []
        self._local.call_socks = call_socks
        try:
            with self._opener.open(request, timeout=timeout) as resp:
                body: bytes = resp.read(max_bytes)
        except Exception as exc:
            self._reraise_if_closed(exc)
            raise
        finally:
            self._unregister_http(call_socks)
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
        proxy_url = (
            _get_ws_proxy(ws_uri.host, ws_uri.port, ws_uri.secure)
            if proxy is True
            else proxy
        )
        spec = _parse_proxy(proxy_url) if proxy_url is not None else None
        deadline = time.monotonic() + open_timeout
        target = (spec.host, spec.port) if spec else (ws_uri.host, ws_uri.port)
        raw_sock, abort_handle = self._open_tracked_socket(
            target, _remaining_timeout(deadline)
        )
        raw_sock.settimeout(None)
        tunnel_sock: socket.socket = raw_sock
        proxy_ssl_ctx: ssl.SSLContext | None = None
        try:
            if spec is not None:
                tunnel_sock, proxy_ssl_ctx = _negotiate_http_proxy(
                    raw_sock, spec, ws_uri.host, ws_uri.port, deadline
                )
            ws = connect(
                url,
                sock=tunnel_sock,
                proxy=None,
                proxy_ssl=proxy_ssl_ctx if ws_uri.secure else None,
                open_timeout=_remaining_timeout(deadline),
                close_timeout=close_timeout,
                max_size=max_size,
                create_connection=self.ws_connection_type(),
            )
            if self._closed.is_set():
                with suppress(OSError):
                    ws.close_socket()
                raise RuntimeError(self._closed_error)
            return ws
        except BaseException as exc:
            _close_quietly(tunnel_sock, None if tunnel_sock is raw_sock else raw_sock)
            self._reraise_if_closed(exc)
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
                with tracker._lock:
                    closed = tracker._closed.is_set()
                    if not closed:
                        tracker._ws_conns.add(self)
                if closed:
                    super().close_socket()
                    raise RuntimeError(tracker._closed_error)

            def close(self, code: int = 1000, reason: str = "") -> None:
                try:
                    super().close(code, reason)
                finally:
                    with tracker._lock:
                        tracker._ws_conns.discard(self)

            def close_socket(self) -> None:
                with tracker._lock:
                    tracker._ws_conns.discard(self)
                super().close_socket()

        return _TrackedWs

    def _register_http(self, sock: socket.socket) -> socket.socket | None:
        handle = sock.dup()
        with self._lock:
            if self._closed.is_set():
                _close_quietly(handle)
                return None
            self._http_socks.add(handle)
        if (call_socks := getattr(self._local, "call_socks", None)) is not None:
            call_socks.append(handle)
        return handle

    def _unregister_http(self, socks: Iterable[socket.socket]) -> None:
        if not (handles := tuple(socks)):
            return
        with self._lock:
            self._http_socks.difference_update(handles)
        _close_quietly(*handles)

    def _build_opener(
        self, handlers: tuple[urllib.request.BaseHandler, ...]
    ) -> urllib.request.OpenerDirector:
        def create_sock(
            addr: tuple[str, int], timeout: object = None, src: Any = None
        ) -> socket.socket:
            return self._open_tracked_socket(addr, timeout, src)[0]

        def open_conn(
            cls: type[http.client.HTTPConnection], *args: Any, **kwargs: Any
        ) -> Any:
            conn: Any = cls(*args, **kwargs)
            conn._create_connection = create_sock
            return conn

        class _HttpHandler(urllib.request.HTTPHandler):
            http_open = lambda self, req: self.do_open(
                partial(open_conn, http.client.HTTPConnection), req
            )

        class _HttpsHandler(urllib.request.HTTPSHandler):
            https_open = lambda self, req: self.do_open(
                partial(open_conn, http.client.HTTPSConnection), req
            )

        return urllib.request.build_opener(*handlers, _HttpHandler(), _HttpsHandler())
