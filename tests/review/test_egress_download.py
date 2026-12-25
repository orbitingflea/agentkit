"""End-to-end streaming download and redirect handling through the Unix-socket proxy."""

from __future__ import annotations

import http.client
import io
import socket
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest

from agentkit.review._egress import (
    PrivacyProxyServer,
    UpstreamRequest,
    UpstreamResponse,
    http_wire,
)

_PUBLIC_ADDR_INFO = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443))
]


def _resolve_literal_or_public(
    host: str, port: int, *_args: Any, **_kwargs: Any
) -> list[tuple[Any, ...]]:
    """Return a literal local address unchanged, as the real lookup does."""
    if host in ("127.0.0.1", "::1"):
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (host, port))]
    return list(_PUBLIC_ADDR_INFO)


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, host: str = "api.github.com") -> None:
        super().__init__(host, timeout=10.0)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _write_host(hcw: Any, runs_db: Path) -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_conditional_range_download_streams_public_host(
    monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    data = b"x" * (256 * 1024)
    if chunked:
        wire = b"Transfer-Encoding: chunked\r\n\r\n40000\r\n" + data + b"\r\n0\r\n\r\n"
    else:
        wire = b"Content-Length: 262144\r\n\r\n" + data
    upstream = Mock()
    upstream.makefile.return_value = io.BytesIO(
        b"HTTP/1.1 206 Partial Content\r\n" + wire
    )
    response = http.client.HTTPResponse(upstream)
    response.begin()
    connection = Mock()
    connection.getresponse.return_value = response

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    monkeypatch.setattr(
        http_wire, "_PinnedHTTPSConnection", Mock(return_value=connection)
    )
    reads = Mock(wraps=response.read)
    monkeypatch.setattr(response, "read", reads)

    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with (
            PrivacyProxyServer(
                path,
                host_config=Path(folder) / "missing.toml",
                extra_allowed_hosts=["api.github.com"],
            ) as proxy,
            socket.socket(socket.AF_UNIX) as client,
        ):
            client.settimeout(5)
            client.connect(str(path))
            client.sendall(
                b"GET /file HTTP/1.1\r\n"
                b"Host: storage.example.com\r\n"
                b"Authorization: Bearer secret\r\n"
                b"Cookie: session=secret\r\n"
                b"Range: bytes=1-\r\n"
                b'If-Range: "version"\r\n\r\n'
            )
            proxy.handle_request()
            with http.client.HTTPResponse(client) as result:
                result.begin()
                assert result.status == 206
                assert result.read() == data

    assert len(reads.call_args_list) > 1
    assert all(c.args and 0 < c.args[0] < len(data) for c in reads.call_args_list)
    put_calls: list[Any] = connection.putheader.call_args_list
    assert call("Range", "bytes=1-") in put_calls
    assert call("If-Range", '"version"') in put_calls
    sent_names = {c.args[0].lower() for c in put_calls}
    assert "authorization" not in sent_names
    assert "cookie" not in sent_names


@pytest.mark.parametrize("chunked", [False, True])
def test_redirected_conditional_range_download_streams_and_pins(
    monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    data = b"y" * (256 * 1024)
    if chunked:
        wire = b"Transfer-Encoding: chunked\r\n\r\n40000\r\n" + data + b"\r\n0\r\n\r\n"
    else:
        wire = b"Content-Length: 262144\r\n\r\n" + data
    upstream = Mock()
    upstream.makefile.return_value = io.BytesIO(
        b"HTTP/1.1 206 Partial Content\r\n" + wire
    )
    download_resp = http.client.HTTPResponse(upstream)
    download_resp.begin()

    redirect_resp = Mock(status=302, reason="Found")
    redirect_resp.getheaders.return_value = [
        ("Location", "https://storage.example.com/archive.zip?sig=1")
    ]
    allowed_conn = Mock()
    allowed_conn.getresponse.return_value = redirect_resp
    pinned_conn = Mock()
    pinned_conn.getresponse.return_value = download_resp

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    monkeypatch.setattr(http.client, "HTTPSConnection", Mock(return_value=allowed_conn))
    pinned_cls = Mock(return_value=pinned_conn)
    monkeypatch.setattr(http_wire, "_PinnedHTTPSConnection", pinned_cls)
    reads = Mock(wraps=download_resp.read)
    monkeypatch.setattr(download_resp, "read", reads)

    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with (
            PrivacyProxyServer(
                path,
                host_config=Path(folder) / "missing.toml",
                extra_allowed_hosts=["api.github.com"],
            ) as proxy,
            socket.socket(socket.AF_UNIX) as client,
        ):
            client.settimeout(5)
            client.connect(str(path))
            client.sendall(
                b"GET /repos/acme/app/actions/artifacts/7/zip HTTP/1.1\r\n"
                b"Host: api.github.com\r\n"
                b"Authorization: Bearer gh-secret\r\n"
                b"Cookie: sid=secret\r\n"
                b"Range: bytes=1-\r\n"
                b'If-Range: "version"\r\n\r\n'
            )
            proxy.handle_request()
            with http.client.HTTPResponse(client) as result:
                result.begin()
                assert result.status == 206
                assert result.read() == data

    assert len(reads.call_args_list) > 1
    assert all(c.args and 0 < c.args[0] < len(data) for c in reads.call_args_list)
    redirect_resp.close.assert_called_once()
    allowed_conn.close.assert_called_once()
    pinned_cls.assert_called_once()
    assert pinned_cls.call_args.args[:2] == ("storage.example.com", 443)
    assert (
        call("Authorization", "Bearer gh-secret")
        in allowed_conn.putheader.call_args_list
    )
    pinned_puts: list[Any] = pinned_conn.putheader.call_args_list
    assert call("Range", "bytes=1-") in pinned_puts
    assert call("If-Range", '"version"') in pinned_puts
    pinned_names = {c.args[0].lower() for c in pinned_puts}
    assert "authorization" not in pinned_names
    assert "cookie" not in pinned_names


@pytest.mark.parametrize(
    "start_host,method,hops,extra_allowed",
    [
        (
            "api.github.com",
            "GET",
            [("storage.example.com", "/archive%20name?part=a%2Bb&part=c+d", False)],
            (),
        ),
        (
            "api.github.com",
            "GET",
            [
                ("relay.example.com", "/logs", False),
                ("storage.example.com", "/run.zip?sig=1", True),
            ],
            (),
        ),
        (
            "api.github.com",
            "HEAD",
            [("storage.example.com", "/bundle.tar.gz", False)],
            (),
        ),
        (
            "cdn.example.org",
            "GET",
            [("mirror.example.org", "/targets/root.json", False)],
            (),
        ),
        (
            "cdn.example.org",
            "GET",
            [("cdn.example.org", "/targets/v2.json", False)],
            (),
        ),
        (
            "api.github.com",
            "GET",
            [
                ("codeload.github.com", "/octocat/repo/legacy.zip/main", False),
                ("codeload.github.com", "/octocat/repo/v2.zip/main", False),
            ],
            ("codeload.github.com",),
        ),
        (
            "api.github.com",
            "GET",
            [("github.com", "/acme/app", False)],
            (),
        ),
        (
            "cdn.example.org",
            "GET",
            [("api.github.com", "/repos/acme/app", False)],
            (),
        ),
    ],
)
def test_proxy_follows_public_https_redirects(
    start_host: str,
    method: str,
    hops: list[tuple[str, str, bool]],
    extra_allowed: tuple[str, ...],
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        step = len(forwarded)
        forwarded.append(req)
        if step < len(hops):
            next_host, next_target, explicit_443 = hops[step]
            port = ":443" if explicit_443 else ""
            return UpstreamResponse(
                302,
                "Found",
                (("Location", f"https://{next_host}{port}{next_target}"),),
                b"redirecting",
            )
        return UpstreamResponse(
            200,
            "OK",
            (("Content-Length", "8"),),
            b"" if method == "HEAD" else b"download",
        )

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    allowed = {"api.github.com", "uploads.github.com", "github.com", *extra_allowed}
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path,
            host_config=config,
            extra_allowed_hosts=extra_allowed,
            forwarder=forward,
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, start_host)
            conn.request(
                method,
                "/repos/acme/app/actions/artifacts/7/zip",
                headers={
                    "Authorization": "Bearer gh-token",
                    "Proxy-Authorization": "Basic c2VjcmV0",
                    "Cookie": "sid=secret",
                    "X-API-Key": "custom-secret",
                    "X-Private": "private-value",
                    "Range": "bytes=0-7",
                    "Accept-Encoding": "gzip",
                },
            )
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            content_length = resp.getheader("Content-Length")
            conn.close()

    assert resp.status == 200
    assert content_length == "8"
    assert body == (b"" if method == "HEAD" else b"download")
    assert [(r.host, r.target) for r in forwarded[1:]] == [(h, t) for h, t, _ in hops]
    if start_host in allowed:
        assert dict(forwarded[0].headers)["Authorization"] == "Bearer gh-token"
        assert forwarded[0].resolved_addrs is None
    else:
        assert forwarded[0].resolved_addrs is not None
    for req in forwarded[1:]:
        assert req.method == method
        assert not req.body
        if req.host in allowed:
            assert req.resolved_addrs is None
        else:
            assert req.resolved_addrs is not None
        lower_headers = {k.lower(): v for k, v in req.headers}
        assert "authorization" not in lower_headers
        assert "proxy-authorization" not in lower_headers
        assert "cookie" not in lower_headers
        assert "x-api-key" not in lower_headers
        assert "x-private" not in lower_headers
        assert lower_headers["range"] == "bytes=0-7"
        assert lower_headers["accept-encoding"] == "gzip"


def test_redirect_to_private_allowed_host_streams_without_node_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b'{"node_id":"R_123","pad":"' + (b"a" * (256 * 1024)) + b'"}'
    upstream = Mock()
    upstream.makefile.return_value = io.BytesIO(
        f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode("ascii")
        + payload
    )
    download_resp = http.client.HTTPResponse(upstream)
    download_resp.begin()

    redirect_resp = Mock(status=302, reason="Found")
    redirect_resp.getheaders.return_value = [
        ("Location", "https://downloads.ghe.example.com/archive.zip")
    ]
    first_conn = Mock()
    first_conn.getresponse.return_value = redirect_resp
    second_conn = Mock()
    second_conn.getresponse.return_value = download_resp

    def fail_public_resolve(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("allowed redirect host must not run public IP validation")

    https_cls = Mock(side_effect=[first_conn, second_conn])
    pinned_cls = Mock()
    monkeypatch.setattr(http.client, "HTTPSConnection", https_cls)
    monkeypatch.setattr(http_wire, "_PinnedHTTPSConnection", pinned_cls)
    monkeypatch.setattr(
        "agentkit.review._egress.proxy.resolve_public_addrs", fail_public_resolve
    )
    reads = Mock(wraps=download_resp.read)
    monkeypatch.setattr(download_resp, "read", reads)

    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with (
            PrivacyProxyServer(
                path,
                host_config=Path(folder) / "missing.toml",
                extra_allowed_hosts=[
                    "ghe.example.com",
                    "downloads.ghe.example.com",
                ],
            ) as proxy,
            socket.socket(socket.AF_UNIX) as client,
        ):
            client.settimeout(5)
            client.connect(str(path))
            client.sendall(
                b"GET /repos/acme/app/zipball/main HTTP/1.1\r\n"
                b"Host: ghe.example.com\r\n"
                b"Authorization: Bearer ghe-secret\r\n"
                b"Cookie: sid=secret\r\n"
                b"Range: bytes=0-\r\n\r\n"
            )
            proxy.handle_request()
            with http.client.HTTPResponse(client) as result:
                result.begin()
                assert result.status == 200
                assert result.read() == payload
            assert proxy.node_cache.get("R_123") is None

    assert len(reads.call_args_list) > 1
    assert all(c.args and 0 < c.args[0] < len(payload) for c in reads.call_args_list)
    pinned_cls.assert_not_called()
    assert [c.args[:2] for c in https_cls.call_args_list] == [
        ("ghe.example.com", 443),
        ("downloads.ghe.example.com", 443),
    ]
    second_puts: list[Any] = second_conn.putheader.call_args_list
    assert call("Range", "bytes=0-") in second_puts
    second_names = {c.args[0].lower() for c in second_puts}
    assert "authorization" not in second_names
    assert "cookie" not in second_names


@pytest.mark.parametrize(
    "start_host,method,body,location",
    [
        ("api.github.com", "GET", b"", "https://api.github.com/repos/new"),
        ("api.github.com", "GET", b"", "https://api.github.com./repos/new"),
        ("github.com", "GET", b"", "https://github.com/acme/app"),
        ("api.github.com", "GET", b"", "http://storage.example.com/file"),
        ("api.github.com", "GET", b"", "https://storage.example.com:8443/file"),
        ("api.github.com", "GET", b"", "/relative/path"),
        ("api.github.com", "GET", b"", "https://storage.example.com@localhost/file"),
        ("api.github.com", "POST", b"", "https://storage.example.com/file"),
        ("api.github.com", "GET", b"payload", "https://storage.example.com/file"),
    ],
)
def test_proxy_preserves_unfollowed_redirects(
    start_host: str,
    method: str,
    body: bytes,
    location: str,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(
            307, "Temporary Redirect", (("Location", location),), b""
        )

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, start_host)
            conn.request(
                method, "/repos/acme/app/actions/artifacts/7/zip", body=body or None
            )
            srv.handle_request()
            resp = conn.getresponse()
            resp.read()
            conn.close()

    assert resp.status == 307
    assert resp.getheader("Location") == location
    assert len(forwarded) == 1


@pytest.mark.parametrize(
    "start_host,location,dns_for_target",
    [
        ("api.github.com", "https://127.0.0.1/secret", None),
        ("api.github.com", "https://localhost/secret", None),
        ("api.github.com", "https://[::1]/secret", None),
        ("api.github.com", "https://service.local/secret", None),
        (
            "api.github.com",
            "https://private.example.org/secret",
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))],
        ),
        (
            "cdn.example.org",
            "https://private.example.org/secret",
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))],
        ),
    ],
)
def test_proxy_blocks_private_and_local_redirect_targets(
    start_host: str,
    location: str,
    dns_for_target: list[tuple[Any, ...]] | None,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getaddrinfo(
        host: str, port: int, *_args: Any, **_kwargs: Any
    ) -> list[tuple[Any, ...]]:
        if host == "private.example.org" and dns_for_target is not None:
            return list(dns_for_target)
        return _resolve_literal_or_public(host, port)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(302, "Found", (("Location", location),), b"")

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, start_host)
            conn.request("GET", "/download")
            srv.handle_request()
            resp = conn.getresponse()
            resp.read()
            conn.close()

    assert resp.status == 403
    assert len(forwarded) == 1


@pytest.mark.parametrize("redirect_count,expected_status", [(10, 200), (11, 502)])
def test_proxy_bounds_redirect_hops(
    redirect_count: int,
    expected_status: int,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        step = len(forwarded)
        forwarded.append(req)
        if step < redirect_count:
            return UpstreamResponse(
                302,
                "Found",
                (("Location", f"https://hop{step + 1}.example.org/file"),),
                b"",
            )
        return UpstreamResponse(200, "OK", (), b"done")

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "api.github.com")
            conn.request("GET", "/download")
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == expected_status
    assert len(forwarded) == 11
    if expected_status == 200:
        assert body == b"done"
    else:
        assert b"too many redirects" in body


def test_proxy_redacts_redirect_hop_exception_detail(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    calls = 0

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return UpstreamResponse(
                302,
                "Found",
                (
                    (
                        "Location",
                        "https://storage.example.com/archive.zip?sig=secret_token_123",
                    ),
                ),
                b"",
            )
        raise http.client.InvalidURL(
            "URL can't contain control characters: /archive.zip?sig=secret_token_123"
        )

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "api.github.com")
            conn.request("GET", "/repos/acme/app/actions/artifacts/7/zip")
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == 502
    assert b"InvalidURL" in body
    assert b"secret_token_123" not in body


def test_proxy_head_error_responses_omit_body_on_wire(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", _resolve_literal_or_public)
    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")

    def loop_redirect(req: UpstreamRequest) -> UpstreamResponse:
        return UpstreamResponse(
            302, "Found", (("Location", "https://hop.example.org/loop"),), b""
        )

    def send_raw_head(srv: PrivacyProxyServer, sock_path: Path, host: str) -> bytes:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
            raw.connect(str(sock_path))
            raw.sendall(
                f"HEAD /file HTTP/1.1\r\nHost: {host}\r\n\r\n".encode("latin-1")
            )
            srv.handle_request()
            chunks: list[bytes] = []
            while chunk := raw.recv(4096):
                chunks.append(chunk)
            return b"".join(chunks)

    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=loop_redirect
        ) as srv:
            raw_502 = send_raw_head(srv, sock_path, "api.github.com")
            raw_403 = send_raw_head(srv, sock_path, "127.0.0.1")

    head_502, sep_502, body_502 = raw_502.partition(b"\r\n\r\n")
    assert sep_502 == b"\r\n\r\n"
    assert head_502.startswith(b"HTTP/1.1 502 Bad Gateway")
    assert body_502 == b""

    head_403, sep_403, body_403 = raw_403.partition(b"\r\n\r\n")
    assert sep_403 == b"\r\n\r\n"
    assert head_403.startswith(b"HTTP/1.1 403 Forbidden")
    assert body_403 == b""


@pytest.mark.parametrize(
    "relative_loc,expected_host,expected_target",
    [
        ("/v2/archive.zip?sig=2", "storage.example.com", "/v2/archive.zip?sig=2"),
        ("part2.zip", "storage.example.com", "/dir/part2.zip"),
        ("//cdn2.example.com/final.zip", "cdn2.example.com", "/final.zip"),
    ],
)
def test_proxy_follows_relative_redirect_after_cross_host_hop(
    relative_loc: str,
    expected_host: str,
    expected_target: str,
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: list(_PUBLIC_ADDR_INFO))
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        if len(forwarded) == 1:
            return UpstreamResponse(
                302,
                "Found",
                (("Location", "https://storage.example.com/dir/part1.zip?sig=1"),),
                b"",
            )
        if len(forwarded) == 2:
            return UpstreamResponse(
                302,
                "Found",
                (("Location", relative_loc),),
                b"",
            )
        return UpstreamResponse(200, "OK", (), b"final-bytes")

    config = _write_host(host_config_writer, tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path, host_config=config, forwarder=forward
        ) as srv:
            conn = _UnixHTTPConnection(sock_path, "api.github.com")
            conn.request(
                "GET",
                "/repos/acme/app/actions/artifacts/7/zip",
                headers={"Authorization": "Bearer secret"},
            )
            srv.handle_request()
            resp = conn.getresponse()
            body = resp.read()
            conn.close()

    assert resp.status == 200
    assert body == b"final-bytes"
    assert [(r.host, r.target) for r in forwarded] == [
        ("api.github.com", "/repos/acme/app/actions/artifacts/7/zip"),
        ("storage.example.com", "/dir/part1.zip?sig=1"),
        (expected_host, expected_target),
    ]
    assert all(
        "authorization" not in {k.lower() for k, _ in r.headers} for r in forwarded[1:]
    )
