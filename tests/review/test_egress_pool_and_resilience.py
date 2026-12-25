"""Tests for egress proxy SSL caching, keep-alive pooling, bounded observation, and resilience."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from agentkit.review._egress import PrivacyProxyServer, http_wire
from agentkit.review._egress import proxy as proxy_mod
from agentkit.review._egress.github_http import _OBSERVE_RESPONSE_CAP
from agentkit.review._egress.http_pool import UpstreamConnectionPool


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, host: str = "api.github.com") -> None:
        super().__init__(host, timeout=10.0)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _write_host(hcw: Any, runs_db: Path, extra_toml: str = "") -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=extra_toml,
    )


class _LocalTLSServer:
    """Real TLS HTTP/1.1 keep-alive upstream server for pool and resilience tests."""

    def __init__(self, td: Path, sans: tuple[str, ...] = ("api.github.com",)) -> None:
        key = td / "srv.key"
        cert = td / "srv.crt"
        ext = td / "ext.cnf"
        san_line = ",".join(f"DNS:{h}" for h in sans)
        ext.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
            f"[dn]\nCN={sans[0]}\n[v3]\nsubjectAltName={san_line}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-config",
                str(ext),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.cert_path = cert
        self._ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._ctx.load_cert_chain(str(cert), str(key))
        self._srv = socket.create_server(("127.0.0.1", 0))
        self._srv.settimeout(0.1)
        self.port = self._srv.getsockname()[1]
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.handshakes = 0
        self.requests = 0
        self.conns: list[socket.socket] = []
        self.drop_next_mid_request = False
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def close_idle(self, *, rst: bool = False) -> None:
        with self._lock:
            socks = list(self.conns)
        for sock in socks:
            with contextlib.suppress(OSError):
                if rst:
                    sock.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                sock.shutdown(socket.SHUT_RDWR)
                sock.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._serve, args=(raw,), daemon=True).start()

    def _serve(self, raw: socket.socket) -> None:
        try:
            raw.settimeout(10.0)
            tls = self._ctx.wrap_socket(raw, server_side=True)
        except OSError:
            with contextlib.suppress(OSError):
                raw.close()
            return
        with self._lock:
            self.handshakes += 1
            self.conns.append(tls)
        try:
            rfile = tls.makefile("rb")
            while not self._stop.is_set():
                line = rfile.readline()
                if not line:
                    break
                parts = line.decode("latin-1").strip().split(" ")
                if len(parts) != 3:
                    break
                method, target, _ = parts
                cl = 0
                while True:
                    h = rfile.readline()
                    if not h or h in (b"\r\n", b"\n"):
                        break
                    k, _, v = h.decode("latin-1").partition(":")
                    if k.strip().lower() == "content-length":
                        cl = int(v.strip())
                if cl:
                    rfile.read(cl)
                with self._lock:
                    self.requests += 1
                    drop_now = self.drop_next_mid_request
                    if drop_now:
                        self.drop_next_mid_request = False
                if drop_now:
                    break
                if target == "/big-bin":
                    total = 4 * 1024 * 1024
                    tls.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                        f"Content-Length: {total}\r\n\r\n".encode("ascii")
                    )
                    chunk = b"X" * (64 * 1024)
                    for _ in range(total // len(chunk)):
                        tls.sendall(chunk)
                elif target == "/big-chunked-json":
                    total = _OBSERVE_RESPONSE_CAP + 128 * 1024
                    tls.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        b"Transfer-Encoding: chunked\r\n\r\n"
                    )
                    chunk = b"a" * (64 * 1024)
                    sent = 0
                    while sent < total:
                        part = chunk[: min(len(chunk), total - sent)]
                        tls.sendall(
                            f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n"
                        )
                        sent += len(part)
                    tls.sendall(b"0\r\n\r\n")
                elif method == "HEAD":
                    tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n")
                else:
                    body = json.dumps(
                        {"id": "R_POOL_1", "nameWithOwner": "acme/pool"}
                    ).encode("utf-8")
                    tls.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
                    )
        except OSError:
            pass
        finally:
            with self._lock, contextlib.suppress(ValueError):
                self.conns.remove(tls)
            with contextlib.suppress(OSError):
                tls.close()

    def close(self) -> None:
        self._stop.set()
        self.close_idle()
        with contextlib.suppress(OSError):
            self._srv.close()


def _proxy_request(
    sock_path: Path, method: str, target: str, host: str = "api.github.com"
) -> tuple[int, dict[str, str], bytes]:
    conn = _UnixHTTPConnection(sock_path, host=host)
    conn.request(method, target)
    resp = conn.getresponse()
    headers = {k.lower(): v for k, v in resp.getheaders()}
    body = resp.read()
    status = resp.status
    conn.close()
    return status, headers, body


def _patch_https_port(
    monkeypatch: pytest.MonkeyPatch, port: int, hosts: set[str], ips: set[str]
) -> None:
    orig_create = socket.create_connection
    orig_connect = socket.socket.connect

    def fake_create(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        host, p = address
        if p == 443 and host in hosts:
            return orig_create(("127.0.0.1", port), *args, **kwargs)
        return orig_create(address, *args, **kwargs)

    def fake_connect(self: socket.socket, address: Any) -> Any:
        if (
            isinstance(address, tuple)
            and len(address) >= 2
            and address[1] == 443
            and address[0] in ips
        ):
            return orig_connect(self, ("127.0.0.1", port))
        return orig_connect(self, address)

    monkeypatch.setattr(socket, "create_connection", fake_create)
    monkeypatch.setattr(socket.socket, "connect", fake_connect)


def test_default_ssl_context_cached_and_respects_cert_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _LocalTLSServer(tmp_path)
    try:
        monkeypatch.setenv("SSL_CERT_FILE", str(srv.cert_path))
        ctx1 = http_wire._default_ssl_context()
        ctx2 = http_wire._default_ssl_context()
        assert ctx1 is ctx2

        other = tmp_path / "other.crt"
        other.write_bytes(srv.cert_path.read_bytes())
        monkeypatch.setenv("SSL_CERT_FILE", str(other))
        ctx3 = http_wire._default_ssl_context()
        assert ctx3 is not ctx1
    finally:
        srv.close()


@contextlib.contextmanager
def _running_proxy(host_toml: Path, *, client_timeout: float = 10.0) -> Any:
    with tempfile.TemporaryDirectory(dir="/tmp") as sock_td:
        sock_path = Path(sock_td) / "proxy.sock"
        srv = PrivacyProxyServer(
            sock_path, host_config=host_toml, client_timeout=client_timeout
        )
        thread = threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            yield srv, sock_path
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5.0)


def test_keep_alive_pool_reuses_tls_recovers_stale_and_honors_head(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tls_srv = _LocalTLSServer(tmp_path, sans=("api.github.com",))
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_srv.cert_path))
    _patch_https_port(monkeypatch, tls_srv.port, {"api.github.com"}, set())
    host_toml = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    try:
        with _running_proxy(host_toml) as (srv, sock_path):
            for _ in range(5):
                assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
            assert tls_srv.handshakes == 1
            assert srv.node_cache.get("R_POOL_1") == "acme/pool"

            status, hdrs, body = _proxy_request(sock_path, "HEAD", "/repos/acme/pool")
            assert status == 200 and hdrs["content-length"] == "999" and body == b""
            assert tls_srv.handshakes == 1

            tls_srv.close_idle(rst=False)
            time.sleep(0.03)
            assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
            assert tls_srv.handshakes == 2

            tls_srv.close_idle(rst=True)
            time.sleep(0.03)
            assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
            assert tls_srv.handshakes == 3

            tls_srv.drop_next_mid_request = True
            assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
            assert tls_srv.handshakes == 4
    finally:
        tls_srv.close()


def test_keep_alive_pool_respects_dns_rotation_and_rebinding(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tls_srv = _LocalTLSServer(tmp_path, sans=("rebind.example.org",))
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_srv.cert_path))
    _patch_https_port(
        monkeypatch, tls_srv.port, set(), {"93.184.216.34", "93.184.216.35"}
    )
    current_ip = ["93.184.216.34"]

    def fake_getaddrinfo(
        host: str, port: int, *_args: Any, **_kwargs: Any
    ) -> list[tuple[Any, ...]]:
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                (current_ip[0], port),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    host_toml = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    try:
        with _running_proxy(host_toml) as (_srv, sock_path):
            for _ in range(2):
                assert (
                    _proxy_request(sock_path, "GET", "/file", "rebind.example.org")[0]
                    == 200
                )
            assert tls_srv.handshakes == 1

            current_ip[0] = "93.184.216.35"
            assert (
                _proxy_request(sock_path, "GET", "/file", "rebind.example.org")[0]
                == 200
            )
            assert tls_srv.handshakes == 2

            current_ip[0] = "127.0.0.1"
            assert (
                _proxy_request(sock_path, "GET", "/file", "rebind.example.org")[0]
                == 403
            )
            assert tls_srv.handshakes == 2
    finally:
        tls_srv.close()


def test_allowed_host_streams_binary_and_caps_chunked_json_observation(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tls_srv = _LocalTLSServer(tmp_path, sans=("api.github.com",))
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_srv.cert_path))
    _patch_https_port(monkeypatch, tls_srv.port, {"api.github.com"}, set())
    host_toml = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    try:
        with _running_proxy(host_toml) as (srv, sock_path):
            observe_spy = Mock(wraps=srv.node_cache.observe_response)
            monkeypatch.setattr(srv.node_cache, "observe_response", observe_spy)

            status, _, body = _proxy_request(sock_path, "GET", "/big-bin")
            assert status == 200 and len(body) == 4 * 1024 * 1024
            observe_spy.assert_not_called()

            status, _, body_json = _proxy_request(sock_path, "GET", "/big-chunked-json")
            assert (
                status == 200 and len(body_json) == _OBSERVE_RESPONSE_CAP + 128 * 1024
            )
            observe_spy.assert_not_called()

            assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
            observe_spy.assert_called_once()
            assert srv.node_cache.get("R_POOL_1") == "acme/pool"
    finally:
        tls_srv.close()


def test_effective_allowed_hosts_stat_cache_and_live_reload(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = _write_host(
        host_config_writer,
        tmp_path / "runs.sqlite",
        extra_toml='[privacy_check]\nproxy_allowed_hosts = ["api.github.com"]\n',
    )
    load_spy = Mock(wraps=proxy_mod.load_host_config)
    monkeypatch.setattr(proxy_mod, "load_host_config", load_spy)

    with tempfile.TemporaryDirectory(dir="/tmp") as sock_td:
        sock_path = Path(sock_td) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=host_toml, extra_allowed_hosts=("extra.local",)
        ) as srv:
            for _ in range(10):
                assert srv.effective_allowed_hosts() == frozenset(
                    {"api.github.com", "extra.local"}
                )
            assert load_spy.call_count == 1

            updated = host_toml.read_text(encoding="utf-8").replace(
                '["api.github.com"]', '["api.github.com", "ghe.example.com"]'
            )
            host_toml.write_text(updated, encoding="utf-8")
            assert srv.effective_allowed_hosts() == frozenset(
                {"api.github.com", "ghe.example.com", "extra.local"}
            )
            assert load_spy.call_count == 2

            host_toml.unlink()
            assert srv.effective_allowed_hosts() == frozenset({"extra.local"})
            assert srv.effective_allowed_hosts() == frozenset({"extra.local"})
            assert load_spy.call_count == 2

            host_toml.write_text(updated, encoding="utf-8")
            assert srv.effective_allowed_hosts() == frozenset(
                {"api.github.com", "ghe.example.com", "extra.local"}
            )
            assert load_spy.call_count == 3


def test_dropped_and_stalled_clients_close_cleanly_without_leaks(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tls_srv = _LocalTLSServer(tmp_path, sans=("api.github.com",))
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_srv.cert_path))
    _patch_https_port(monkeypatch, tls_srv.port, {"api.github.com"}, set())
    host_toml = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    try:
        with _running_proxy(host_toml, client_timeout=0.25) as (_srv, sock_path):
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                for _ in range(5):
                    raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    raw.connect(str(sock_path))
                    raw.sendall(
                        b"GET /big-bin HTTP/1.1\r\nHost: api.github.com\r\n\r\n"
                    )
                    raw.recv(4096)
                    raw.close()

                base_threads = threading.active_count()
                stalled_idle: list[socket.socket] = []
                for _ in range(4):
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(str(sock_path))
                    s.sendall(b"GET /repos/acme/pool HTTP/1.1\r\nHost: api.")
                    stalled_idle.append(s)

                stalled_mid = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                stalled_mid.connect(str(sock_path))
                stalled_mid.sendall(
                    b"GET /big-bin HTTP/1.1\r\nHost: api.github.com\r\n\r\n"
                )
                stalled_mid.recv(1024)

                time.sleep(0.7)
                assert threading.active_count() <= base_threads
                for s in stalled_idle:
                    s.close()
                stalled_mid.close()

            assert "Traceback" not in stderr_buf.getvalue()
            assert "BrokenPipeError" not in stderr_buf.getvalue()
            assert _proxy_request(sock_path, "GET", "/repos/acme/pool")[0] == 200
    finally:
        tls_srv.close()


def test_pool_evicts_expired_and_closes_all_on_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tls_srv = _LocalTLSServer(tmp_path, sans=("api.github.com",))
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_srv.cert_path))
    _patch_https_port(monkeypatch, tls_srv.port, {"api.github.com"}, set())
    pool = UpstreamConnectionPool(max_per_host=2, max_total=2, idle_timeout=0.1)
    try:
        req = http_wire.UpstreamRequest("GET", "api.github.com", "/ok", (), b"")
        r1 = pool.forward(req)
        assert not isinstance(r1.body, bytes)
        r1.body.read()
        r1.close()
        assert tls_srv.handshakes == 1

        time.sleep(0.15)
        r2 = pool.forward(req)
        assert not isinstance(r2.body, bytes)
        r2.body.read()
        r2.close()
        assert tls_srv.handshakes == 2
    finally:
        pool.close()
        tls_srv.close()
