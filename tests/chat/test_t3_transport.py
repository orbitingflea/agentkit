"""Tests for abortable DNS resolution and tracked proxied WebSockets in `CloseTracker`."""

from __future__ import annotations

import base64
import importlib.util
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
from websockets.exceptions import (
    ConnectionClosed,
    InvalidProxy,
    InvalidProxyMessage,
    InvalidProxyStatus,
)
from websockets.sync.server import ServerConnection, serve

from agentkit.chat import _t3_transport
from agentkit.chat._t3_transport import CloseTracker
from agentkit.chat._zoom_web_cdp import CdpClient, CdpError


@pytest.fixture(scope="module")
def tls_materials(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    cert_dir = tmp_path_factory.mktemp("tls")
    cert = cert_dir / "localhost.crt"
    key = cert_dir / "localhost.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def _make_server_ssl(tls_materials: tuple[Path, Path]) -> ssl.SSLContext:
    cert, key = tls_materials
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))
    return ctx


def _patch_client_ssl(
    monkeypatch: pytest.MonkeyPatch, tls_materials: tuple[Path, Path]
) -> None:
    cert, _ = tls_materials
    real_create = ssl.create_default_context

    def _trusted_context(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        ctx = real_create(*args, **kwargs)
        ctx.load_verify_locations(cafile=str(cert))
        return ctx

    monkeypatch.setattr(ssl, "create_default_context", _trusted_context)


def _relay(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(4096)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _ConnectProxy:
    def __init__(
        self,
        *,
        mode: str = "tunnel",
        server_ssl: ssl.SSLContext | None = None,
        status_response: bytes | None = None,
    ) -> None:
        self.mode = mode
        self.server_ssl = server_ssl
        self.status_response = status_response
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.stage_reached = threading.Event()
        self._release = threading.Event()
        self._stop = threading.Event()
        self._held: list[socket.socket] = []
        self._lock = threading.Lock()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.1)
        self.port = self._listener.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        scheme = "https" if self.server_ssl is not None else "http"
        return f"{scheme}://127.0.0.1:{self.port}"

    def _track(self, sock: socket.socket) -> None:
        with self._lock:
            self._held.append(sock)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(None)
            self._track(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, raw_conn: socket.socket) -> None:
        conn: socket.socket = raw_conn
        upstream: socket.socket | None = None
        try:
            if self.mode == "stall_proxy_tls":
                self.stage_reached.set()
                self._release.wait(10.0)
                return
            if self.server_ssl is not None:
                conn = self.server_ssl.wrap_socket(raw_conn, server_side=True)
                self._track(conn)
            buf = bytearray()
            while not buf.endswith(b"\r\n\r\n"):
                chunk = conn.recv(1)
                if not chunk:
                    return
                buf.extend(chunk)
            lines = buf.decode("latin-1").split("\r\n")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            self.requests.append((lines[0], headers))
            if self.mode == "stall_connect":
                self.stage_reached.set()
                self._release.wait(10.0)
                return
            if self.status_response is not None:
                conn.sendall(self.status_response)
                return
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if self.mode == "stall_after_connect":
                self.stage_reached.set()
                self._release.wait(10.0)
                return
            target = lines[0].split(" ")[1]
            host, _, port_str = target.rpartition(":")
            upstream = socket.create_connection(
                (host.strip("[]"), int(port_str)), timeout=5.0
            )
            self._track(upstream)
            t1 = threading.Thread(target=_relay, args=(conn, upstream), daemon=True)
            t2 = threading.Thread(target=_relay, args=(upstream, conn), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
        except OSError:
            pass
        finally:
            for sock in (upstream, conn, raw_conn):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

    def close(self) -> None:
        self._stop.set()
        self._release.set()
        try:
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._listener.close()
        self._thread.join(timeout=2.0)
        with self._lock:
            socks = list(self._held)
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


@contextmanager
def _echo_ws_server(
    server_ssl: ssl.SSLContext | None = None,
) -> Generator[tuple[str, int]]:
    def _echo(ws: ServerConnection) -> None:
        for msg in ws:
            ws.send(f"echo:{msg}")

    server = serve(_echo, "127.0.0.1", 0, ssl=server_ssl)
    port = server.socket.getsockname()[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    scheme = "wss" if server_ssl is not None else "ws"
    try:
        yield f"{scheme}://127.0.0.1:{port}/ws", port
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


@pytest.mark.parametrize("mode", ["http", "ws", "ws_proxy", "cdp"])
def test_close_aborts_stalled_dns_resolution(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    entered = threading.Event()
    release = threading.Event()
    real_getaddrinfo = socket.getaddrinfo

    def stalled_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if host in ("stalled.invalid", "localhost"):
            entered.set()
            release.wait(10.0)
            raise socket.gaierror("stalled lookup released")
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", stalled_getaddrinfo)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")

    if mode == "cdp":
        cdp = CdpClient("http://localhost:9222")
        errors: list[Exception] = []

        def _run_cdp() -> None:
            try:
                cdp.connect()
            except CdpError as exc:
                errors.append(exc)

        worker = threading.Thread(target=_run_cdp, daemon=True)
        worker.start()
        started = time.monotonic()
        try:
            assert entered.wait(5.0)
            cdp.close()
            worker.join(timeout=2.0)
        finally:
            release.set()
            cdp.close()
            worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert time.monotonic() - started < 2.0
        assert len(errors) == 1
        return

    tracker = CloseTracker(urllib.request.ProxyHandler({}))

    def _close_once_entered() -> None:
        if entered.wait(5.0):
            tracker.close()

    closer = threading.Thread(target=_close_once_entered, daemon=True)
    closer.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            if mode == "http":
                tracker.open_http(
                    urllib.request.Request("http://stalled.invalid:8787/ping"),
                    timeout=10.0,
                    max_bytes=1024,
                )
            elif mode == "ws":
                tracker.connect_ws(
                    "ws://stalled.invalid:8787/ws",
                    open_timeout=10.0,
                    close_timeout=1.0,
                    max_size=1024,
                    proxy=None,
                )
            else:
                tracker.connect_ws(
                    "ws://127.0.0.1:8787/ws",
                    open_timeout=10.0,
                    close_timeout=1.0,
                    max_size=1024,
                    proxy="http://stalled.invalid:8080",
                )
    finally:
        release.set()
        closer.join(timeout=2.0)
        tracker.close()
    assert entered.is_set()
    assert time.monotonic() - started < 2.0


def test_stalled_dns_respects_deadline_and_does_not_block_concurrent_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    real_getaddrinfo = socket.getaddrinfo

    def selective_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if host == "stalled.invalid":
            entered.set()
            release.wait(10.0)
            raise socket.gaierror("stalled")
        if host == "fast.invalid":
            return real_getaddrinfo("127.0.0.1", port, *args, **kwargs)
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", selective_getaddrinfo)
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    slow_tracker = CloseTracker()
    fast_tracker = CloseTracker()
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            slow_tracker.create_connection(("stalled.invalid", 80), timeout=0.15)
        assert entered.is_set()
        assert time.monotonic() - started < 1.5

        sock = fast_tracker.create_connection(("fast.invalid", port), timeout=2.0)
        try:
            assert sock.getpeername() == ("127.0.0.1", port)
        finally:
            sock.close()
    finally:
        release.set()
        listener.close()
        slow_tracker.close()
        fast_tracker.close()


def test_dns_resolver_reuses_idle_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_getaddrinfo = socket.getaddrinfo
    worker_ids: list[int] = []

    def tracking_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        worker_ids.append(threading.get_ident())
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", tracking_getaddrinfo)
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    tracker = CloseTracker()
    try:
        tracker.create_connection(("127.0.0.1", port), timeout=2.0).close()
        before = sum(
            1 for t in threading.enumerate() if t.name == "agentkit-dns-resolver"
        )
        worker_ids.clear()
        for _ in range(10):
            tracker.create_connection(("127.0.0.1", port), timeout=2.0).close()
        after = sum(
            1 for t in threading.enumerate() if t.name == "agentkit-dns-resolver"
        )
        assert after <= before
    finally:
        listener.close()
        tracker.close()
    assert len(worker_ids) == 10
    assert len(set(worker_ids)) <= before


def test_dns_worker_idle_exit_does_not_strand_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_getaddrinfo = socket.getaddrinfo
    resolved = real_getaddrinfo("127.0.0.1", 80, 0, socket.SOCK_STREAM)
    main_thread = threading.current_thread()
    first_worker: threading.Thread | None = None
    worker_threads: set[threading.Thread] = set()
    worker_released_cond = threading.Event()
    resume_worker = threading.Event()
    paused_once = False
    starting_second = False

    class _HookedCondition(threading.Condition):
        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            nonlocal paused_once
            super().__exit__(exc_type, exc_val, exc_tb)
            current = threading.current_thread()
            if current is first_worker and not paused_once:
                paused_once = True
                worker_released_cond.set()
                resume_worker.wait(5.0)
            elif current is main_thread and starting_second:
                resume_worker.set()

    def fake_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal first_worker
        if host == "first.invalid":
            first_worker = threading.current_thread()
            worker_threads.add(first_worker)
            return resolved
        if host == "second.invalid":
            worker_threads.add(threading.current_thread())
            return resolved
        return real_getaddrinfo(host, port, *args, **kwargs)

    spec = importlib.util.spec_from_file_location(
        "_isolated_t3_transport", _t3_transport.__file__
    )
    assert spec is not None and spec.loader is not None
    isolated: Any = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = isolated
    try:
        spec.loader.exec_module(isolated)
    finally:
        sys.modules.pop(spec.name, None)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    isolated._DNS_COND = _HookedCondition()
    isolated._DNS_MAX_WORKERS = 1
    isolated._DNS_IDLE_TIMEOUT = 0.0

    tracker = isolated.CloseTracker()
    try:
        assert (
            tracker._resolve_host("first.invalid", 80, time.monotonic() + 2.0)
            == resolved
        )
        assert worker_released_cond.wait(2.0)
        starting_second = True
        assert (
            tracker._resolve_host("second.invalid", 80, time.monotonic() + 0.5)
            == resolved
        )
    finally:
        resume_worker.set()
        for worker in list(worker_threads):
            worker.join(timeout=2.0)
        tracker.close()
    assert isolated._DNS_TOTAL == 0


def test_connect_ws_through_http_proxy_with_auth_and_close_abort() -> None:
    proxy = _ConnectProxy()
    tracker = CloseTracker()
    try:
        with _echo_ws_server() as (ws_url, ws_port):
            proxy_url = f"http://alice:s%40cret@127.0.0.1:{proxy.port}"
            ws = tracker.connect_ws(
                ws_url,
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024 * 1024,
                proxy=proxy_url,
            )
            with ws:
                ws.send("hello")
                assert ws.recv(timeout=2.0) == "echo:hello"
                tracker.close()
                with pytest.raises((ConnectionClosed, OSError)):
                    ws.recv(timeout=2.0)
            assert len(proxy.requests) == 1
            req_line, headers = proxy.requests[0]
            assert req_line == f"CONNECT 127.0.0.1:{ws_port} HTTP/1.1"
            expected_auth = base64.b64encode(b"alice:s@cret").decode("ascii")
            assert headers.get("proxy-authorization") == f"Basic {expected_auth}"
    finally:
        tracker.close()
        proxy.close()


@pytest.mark.parametrize("target_tls", [False, True], ids=["ws", "wss"])
def test_connect_ws_through_https_proxy_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tls_materials: tuple[Path, Path],
    target_tls: bool,
) -> None:
    _patch_client_ssl(monkeypatch, tls_materials)
    proxy_ssl = _make_server_ssl(tls_materials)
    target_ssl = _make_server_ssl(tls_materials) if target_tls else None
    proxy = _ConnectProxy(server_ssl=proxy_ssl)
    tracker = CloseTracker()
    try:
        with _echo_ws_server(server_ssl=target_ssl) as (ws_url, _):
            ws = tracker.connect_ws(
                ws_url,
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024 * 1024,
                proxy=proxy.url,
            )
            with ws:
                ws.send("ping")
                assert ws.recv(timeout=2.0) == "echo:ping"
                tracker.close()
                with pytest.raises((ConnectionClosed, OSError)):
                    ws.recv(timeout=2.0)
            assert len(proxy.requests) == 1
    finally:
        tracker.close()
        proxy.close()


@pytest.mark.parametrize(
    ("proxy_tls", "target_tls", "mode"),
    [
        (False, False, "stall_connect"),
        (False, False, "stall_after_connect"),
        (False, True, "stall_after_connect"),
        (True, False, "stall_proxy_tls"),
        (True, True, "stall_connect"),
        (True, True, "stall_after_connect"),
    ],
    ids=[
        "http_connect",
        "http_ws_upgrade",
        "http_wss_tls",
        "https_proxy_tls",
        "https_connect",
        "https_wss_inner_tls",
    ],
)
def test_close_aborts_stalled_proxied_ws_setup(
    monkeypatch: pytest.MonkeyPatch,
    tls_materials: tuple[Path, Path],
    proxy_tls: bool,
    target_tls: bool,
    mode: str,
) -> None:
    if proxy_tls or target_tls:
        _patch_client_ssl(monkeypatch, tls_materials)
    proxy_ssl = _make_server_ssl(tls_materials) if proxy_tls else None
    proxy = _ConnectProxy(mode=mode, server_ssl=proxy_ssl)
    tracker = CloseTracker()

    def _close_on_stall() -> None:
        if proxy.stage_reached.wait(5.0):
            time.sleep(0.05)
            tracker.close()

    closer = threading.Thread(target=_close_on_stall, daemon=True)
    closer.start()
    scheme = "wss" if target_tls else "ws"
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            tracker.connect_ws(
                f"{scheme}://127.0.0.1:8787/ws",
                open_timeout=10.0,
                close_timeout=1.0,
                max_size=1024,
                proxy=proxy.url,
            )
    finally:
        closer.join(timeout=2.0)
        tracker.close()
        proxy.close()
    assert proxy.stage_reached.is_set()
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize(
    ("status", "raw"),
    [
        (
            407,
            (
                b"HTTP/1.1 407 Proxy Auth Required\r\n"
                b"Set-Cookie: SECRET-COOKIE\r\n\r\nSECRET-BODY"
            ),
        ),
        (502, b"HTTP/1.1 502 Bad Gateway\r\n\r\n"),
    ],
)
def test_proxied_ws_status_errors_are_sanitized(status: int, raw: bytes) -> None:
    proxy = _ConnectProxy(status_response=raw)
    tracker = CloseTracker()
    try:
        with pytest.raises(InvalidProxyStatus) as excinfo:
            tracker.connect_ws(
                "ws://127.0.0.1:8787/ws",
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024,
                proxy=proxy.url,
            )
        assert excinfo.value.response.status_code == status
        assert "SECRET" not in str(excinfo.value)
        assert dict(excinfo.value.response.headers) == {}
    finally:
        tracker.close()
        proxy.close()


@pytest.mark.parametrize(
    "bad_raw", [b"", b"NOT-HTTP\r\n\r\n", b"HTTP/1.1 20\xb2 OK\r\n\r\n"]
)
def test_proxied_ws_malformed_response_raises_invalid_proxy_message(
    bad_raw: bytes,
) -> None:
    proxy = _ConnectProxy(status_response=bad_raw)
    tracker = CloseTracker()
    try:
        with pytest.raises(InvalidProxyMessage):
            tracker.connect_ws(
                "ws://127.0.0.1:8787/ws",
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024,
                proxy=proxy.url,
            )
    finally:
        tracker.close()
        proxy.close()


@pytest.mark.parametrize(
    "bad_proxy",
    [
        "socks5://127.0.0.1:1080",
        "http://user@127.0.0.1:8080",
        "http://127.0.0.1:8080/path",
        "http://[::1:8080",
        "ftp://127.0.0.1:21",
    ],
)
def test_connect_ws_rejects_invalid_or_unsupported_proxy(bad_proxy: str) -> None:
    tracker = CloseTracker()
    try:
        with pytest.raises(InvalidProxy):
            tracker.connect_ws(
                "ws://127.0.0.1:8787/ws",
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024,
                proxy=bad_proxy,
            )
    finally:
        tracker.close()


def test_connect_ws_uses_env_proxy_and_honors_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy = _ConnectProxy()
    tracker = CloseTracker()
    try:
        with _echo_ws_server() as (ws_url, _):
            monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)
            monkeypatch.setattr(
                urllib.request, "getproxies", lambda: {"http": proxy.url}
            )
            with tracker.connect_ws(
                ws_url,
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024 * 1024,
                proxy=True,
            ) as ws:
                ws.send("env")
                assert ws.recv(timeout=2.0) == "echo:env"
            assert len(proxy.requests) == 1

            monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: True)
            with tracker.connect_ws(
                ws_url,
                open_timeout=5.0,
                close_timeout=1.0,
                max_size=1024 * 1024,
                proxy=True,
            ) as ws:
                ws.send("direct")
                assert ws.recv(timeout=2.0) == "echo:direct"
            assert len(proxy.requests) == 1
    finally:
        tracker.close()
        proxy.close()
