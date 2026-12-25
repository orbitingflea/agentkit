"""Tests for public read-only proxy forwarding, credential stripping, and SSRF guards."""

from __future__ import annotations

import contextlib
import http.client
import socket
import ssl
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from agentkit.review._egress import (
    PrivacyProxyServer,
    UpstreamRequest,
    UpstreamResponse,
)
from agentkit.review._egress.http_wire import (
    default_https_forwarder,
    is_public_ip,
    resolve_public_addrs,
)

_PUBLIC_ADDR_INFO = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443))
]
_PRIVATE_ADDR_INFO = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.0.0.5", 443))
]


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, host: str) -> None:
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


@contextlib.contextmanager
def _fake_tls_upstream(
    monkeypatch: pytest.MonkeyPatch,
    response_body: bytes,
) -> Generator[tuple[list[tuple[int, Any]], list[str | None], bytearray], None, None]:
    connected: list[tuple[int, Any]] = []
    tls_hostnames: list[str | None] = []
    captured_wire = bytearray()
    real_socket = socket.socket
    client_pair, server_pair = socket.socketpair()

    class _FakeTcpSocket:
        def __init__(self, family: int, *_args: Any, **_kwargs: Any) -> None:
            self._family = family

        def settimeout(self, _timeout: float | None) -> None:
            return None

        def connect(self, addr: Any) -> None:
            connected.append((self._family, addr))

        def setsockopt(self, *_args: Any) -> None:
            return None

        def close(self) -> None:
            return None

    def fake_socket(family: int = socket.AF_INET, *args: Any, **kwargs: Any) -> Any:
        if family in (socket.AF_INET, socket.AF_INET6):
            return _FakeTcpSocket(family, *args, **kwargs)
        return real_socket(family, *args, **kwargs)

    class _FakeSSLContext:
        def wrap_socket(
            self, sock: Any, *, server_hostname: str | None = None
        ) -> socket.socket:
            tls_hostnames.append(server_hostname)
            sock.close()
            return client_pair

    monkeypatch.setattr(socket, "socket", fake_socket)
    monkeypatch.setattr(ssl, "create_default_context", lambda: _FakeSSLContext())

    def serve_once() -> None:
        try:
            while b"\r\n\r\n" not in captured_wire:
                chunk = server_pair.recv(4096)
                if not chunk:
                    break
                captured_wire.extend(chunk)
            if not captured_wire:
                return
            header = (
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(response_body)}\r\n\r\n"
            ).encode("ascii")
            server_pair.sendall(header + response_body)
        finally:
            server_pair.close()

    server_thread = threading.Thread(target=serve_once, daemon=True)
    server_thread.start()
    try:
        yield connected, tls_hostnames, captured_wire
    finally:
        client_pair.close()
        server_thread.join(timeout=5.0)


@pytest.mark.parametrize(
    "host,path,method",
    [
        ("tuf-repo-cdn.sigstore.dev", "/targets/trusted_root.json", "GET"),
        ("tuf-repo.github.com", "/targets/trusted_root.json", "GET"),
        ("tuf-repo-cdn.sigstore.dev", "/targets/trusted_root.json", "HEAD"),
        ("cdn.example.org:443", "/release/bundle.tar.gz?sig=abc", "GET"),
    ],
)
def test_proxy_allows_public_bodyless_reads_and_strips_credentials(
    host: str,
    path: str,
    method: str,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(
            200,
            "OK",
            (("Content-Type", "application/json"), ("Content-Length", "11")),
            b"" if method == "HEAD" else b'{"ok":true}',
        )

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, host)
            conn.request(
                method,
                path,
                headers={
                    "Authorization": "Bearer ghp_secret",
                    "Proxy-Authorization": "Basic c2VjcmV0",
                    "Cookie": "session=secret",
                    "X-API-Key": "custom-secret",
                    "X-Private": "private-value",
                    "Range": "bytes=0-10",
                    "If-Range": '"etag-1"',
                    "Accept-Encoding": "gzip",
                    "If-None-Match": '"etag-0"',
                },
            )
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == 200
    assert body == (b"" if method == "HEAD" else b'{"ok":true}')
    assert len(forwarded) == 1
    req = forwarded[0]
    assert req.host == host.split(":", 1)[0]
    assert req.target == path
    assert req.method == method
    assert req.resolved_addrs == (
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            ("93.184.216.34", 443),
        ),
    )
    lower_headers = {k.lower(): v for k, v in req.headers}
    assert "authorization" not in lower_headers
    assert "proxy-authorization" not in lower_headers
    assert "cookie" not in lower_headers
    assert "x-api-key" not in lower_headers
    assert "x-private" not in lower_headers
    assert lower_headers["range"] == "bytes=0-10"
    assert lower_headers["if-range"] == '"etag-1"'
    assert lower_headers["accept-encoding"] == "gzip"
    assert lower_headers["if-none-match"] == '"etag-0"'


@pytest.mark.parametrize(
    "method,body",
    [
        ("POST", b"{}"),
        ("PUT", b"data"),
        ("PATCH", b"data"),
        ("DELETE", b""),
        ("OPTIONS", b""),
        ("GET", b"non-empty-body"),
        ("HEAD", b"non-empty-body"),
    ],
)
def test_proxy_blocks_writes_and_bodied_reads_outside_allowed_hosts(
    method: str,
    body: bytes,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(200, "OK", (), b"")

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "tuf-repo-cdn.sigstore.dev")
            conn.request(method, "/targets/trusted_root.json", body=body or None)
            srv.handle_request()
            resp = conn.getresponse()
            resp.read()
            conn.close()

    assert resp.status == 403
    assert forwarded == []


@pytest.mark.parametrize(
    "host,resolved",
    [
        ("127.0.0.1", None),
        ("10.0.0.5", None),
        ("100.64.0.1", None),
        ("169.254.169.254", None),
        ("172.16.0.1", None),
        ("192.168.1.1", None),
        ("0.0.0.0", None),
        ("224.0.0.1", None),
        ("[::1]", None),
        ("[::1]:443", None),
        ("[fe80::1]", None),
        ("[fd12::1]", None),
        ("[::ffff:127.0.0.1]", None),
        ("localhost", None),
        ("sub.localhost", None),
        ("service.local", None),
        (
            "private.example.org",
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))],
        ),
        (
            "mixed.example.org",
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
            ],
        ),
        (
            "v6mapped.example.org",
            [
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("::ffff:169.254.169.254", 443, 0, 0),
                )
            ],
        ),
    ],
)
def test_proxy_blocks_non_public_and_local_targets(
    host: str,
    resolved: list[tuple[Any, ...]] | None,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if resolved is not None:
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: list(resolved))
    elif host == "localhost" or host.endswith((".localhost", ".local")):

        def no_dns(*_args: Any, **_kwargs: Any) -> list[tuple[Any, ...]]:
            raise AssertionError("unexpected DNS lookup for local hostname")

        monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(200, "OK", (), b"")

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, host)
            conn.request("GET", "/secret")
            srv.handle_request()
            resp = conn.getresponse()
            resp.read()
            conn.close()

    assert resp.status == 403
    assert forwarded == []


def test_proxy_resolves_once_pins_ip_and_strips_creds_on_wire(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"z" * (192 * 1024)
    dns_calls = 0

    def rebinding_getaddrinfo(
        host: str, port: int, *_args: Any, **_kwargs: Any
    ) -> list[tuple[Any, ...]]:
        nonlocal dns_calls
        dns_calls += 1
        ip = "93.184.216.34" if dns_calls == 1 else "127.0.0.1"
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", rebinding_getaddrinfo)
    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    with (
        _fake_tls_upstream(monkeypatch, payload) as (
            connected_targets,
            tls_hostnames,
            captured_wire,
        ),
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
    ):
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(sock_path, host_config=config) as srv:
            conn = _UnixHTTPConnection(sock_path, "rebind.example.org")
            conn.request(
                "GET",
                "/targets/trusted_root.json",
                headers={
                    "Authorization": "Bearer secret-token",
                    "Cookie": "sid=secret",
                    "Range": "bytes=0-",
                },
            )
            srv.handle_request()
            resp = conn.getresponse()
            received = resp.read()
            conn.close()

    assert resp.status == 200
    assert received == payload
    assert dns_calls == 1
    assert connected_targets == [(socket.AF_INET, ("93.184.216.34", 443))]
    assert tls_hostnames == ["rebind.example.org"]
    wire_text = captured_wire.decode("latin-1")
    assert "GET /targets/trusted_root.json HTTP/1.1\r\n" in wire_text
    assert "Host: rebind.example.org\r\n" in wire_text
    assert "Range: bytes=0-\r\n" in wire_text
    assert "authorization" not in wire_text.lower()
    assert "cookie" not in wire_text.lower()


def test_default_https_forwarder_uses_pinned_addrs_without_extra_dns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dns_calls = 0

    def counting_getaddrinfo(
        host: str, port: int, *_args: Any, **_kwargs: Any
    ) -> list[tuple[Any, ...]]:
        nonlocal dns_calls
        dns_calls += 1
        return list(_PUBLIC_ADDR_INFO)

    monkeypatch.setattr(socket, "getaddrinfo", counting_getaddrinfo)
    addrs = resolve_public_addrs("rebind.example.org", 443)
    assert dns_calls == 1

    with _fake_tls_upstream(monkeypatch, b"ok") as (connected, tls_hostnames, _wire):
        resp = default_https_forwarder(
            UpstreamRequest(
                "GET", "rebind.example.org", "/ok", (), b"", resolved_addrs=addrs
            )
        )
        try:
            assert resp.status == 200
            assert not isinstance(resp.body, bytes)
            assert resp.body.read() == b"ok"
        finally:
            resp.close()

    assert dns_calls == 1
    assert connected == [(socket.AF_INET, ("93.184.216.34", 443))]
    assert tls_hostnames == ["rebind.example.org"]


@pytest.mark.parametrize("via_config", [True, False])
def test_proxy_allows_private_network_explicitly_allowed_host(
    via_config: bool,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **kw: list(_PRIVATE_ADDR_INFO)
    )
    extra_toml = (
        '[privacy_check]\nproxy_allowed_hosts = ["api.github.com", "ghe.example.com"]\n'
        if via_config
        else ""
    )
    config = _write_host(
        host_config_writer, tmp_path / "runs.sqlite", extra_toml=extra_toml
    )
    extra_hosts = () if via_config else ("ghe.example.com",)

    with (
        _fake_tls_upstream(monkeypatch, b'{"login":"octocat"}') as (
            connected,
            tls_hostnames,
            captured_wire,
        ),
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
    ):
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, extra_allowed_hosts=extra_hosts
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "ghe.example.com")
            conn.request(
                "GET",
                "/api/v3/user",
                headers={"Authorization": "Bearer ghe-token"},
            )
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == 200
    assert body == b'{"login":"octocat"}'
    assert connected == [(socket.AF_INET, ("10.0.0.5", 443))]
    assert tls_hostnames == ["ghe.example.com"]
    assert "Authorization: Bearer ghe-token\r\n" in captured_wire.decode("latin-1")


def test_dns_failure_returns_502(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(200, "OK", (), b"ok")

    def fail_dns(*_args: Any, **_kwargs: Any) -> list[tuple[Any, ...]]:
        raise socket.gaierror("name resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)
    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "missing.example.invalid")
            conn.request("GET", "/missing")
            srv.handle_request()
            resp = conn.getresponse()
            resp.read()
            conn.close()

    assert resp.status == 502
    assert forwarded == []


@pytest.mark.parametrize(
    "addr,expected",
    [
        ("1.1.1.1", True),
        ("140.82.121.6", True),
        ("2606:4700:4700::1111", True),
        ("::ffff:8.8.8.8", True),
        ("127.0.0.1", False),
        ("10.0.0.1", False),
        ("100.64.0.1", False),
        ("169.254.169.254", False),
        ("172.16.0.1", False),
        ("192.168.1.1", False),
        ("0.0.0.0", False),
        ("224.0.0.1", False),
        ("240.0.0.1", False),
        ("::1", False),
        ("::", False),
        ("::ffff:127.0.0.1", False),
        ("64:ff9b::127.0.0.1", False),
        ("fe80::1", False),
        ("fe80::1%eth0", False),
        ("fc00::1", False),
        ("ff02::1", False),
        ("2001:db8::1", False),
        ("2002:7f00:0001::1", False),
        ("2002:0101:0101::1", False),
        ("not-an-ip", False),
    ],
)
def test_is_public_ip_classification(addr: str, expected: bool) -> None:
    assert is_public_ip(addr) is expected


@pytest.mark.parametrize(
    "host_header",
    [
        "[2606:4700:4700::1111]",
        "[2606:4700:4700::1111]:443",
        "[2606:4700:4700::1111]:80",
    ],
)
def test_proxy_allows_public_bracketed_ipv6_reads(
    host_header: str,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v6_addr = (
        socket.AF_INET6,
        socket.SOCK_STREAM,
        socket.IPPROTO_TCP,
        "",
        ("2606:4700:4700::1111", 443, 0, 0),
    )
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [v6_addr])
    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    with (
        _fake_tls_upstream(monkeypatch, b"ipv6-ok") as (
            connected,
            tls_hostnames,
            captured_wire,
        ),
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
    ):
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(sock_path, host_config=config) as srv:
            conn = _UnixHTTPConnection(sock_path, host_header)
            conn.request("GET", "/v6")
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == 200
    assert body == b"ipv6-ok"
    assert connected == [(socket.AF_INET6, ("2606:4700:4700::1111", 443, 0, 0))]
    assert tls_hostnames == ["2606:4700:4700::1111"]
    assert "Host: [2606:4700:4700::1111]\r\n" in captured_wire.decode("latin-1")


@pytest.mark.parametrize(
    "host_header,expected_status",
    [
        ("[2606:4700:4700::1111]:8443", 403),
        ("[not-an-ipv6]", 400),
        ("[2606:4700:4700::1111]extra", 400),
        ("[]", 400),
    ],
)
def test_proxy_rejects_disallowed_port_or_malformed_bracketed_ipv6(
    host_header: str,
    expected_status: int,
    tmp_path: Path,
    host_config_writer: Any,
) -> None:
    forwarded: list[UpstreamRequest] = []
    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path,
            host_config=config,
            forwarder=lambda req: (
                forwarded.append(req) or UpstreamResponse(200, "OK", (), b"")
            ),
        ) as srv:
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            raw.connect(str(sock_path))
            raw.sendall(
                f"GET /v6 HTTP/1.1\r\nHost: {host_header}\r\n\r\n".encode("latin-1")
            )
            srv.handle_request()
            with http.client.HTTPResponse(raw) as resp:
                resp.begin()
                assert resp.status == expected_status
            raw.close()
    assert forwarded == []
