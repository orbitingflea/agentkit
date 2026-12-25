"""Tests for bounded observe buffering and streaming on allowed-host responses."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import socket
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentkit.review._egress import (
    PrivacyProxyServer,
    UpstreamRequest,
    UpstreamResponse,
)
from agentkit.review._egress.github_http import _OBSERVE_RESPONSE_CAP


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, host: str = "api.github.com") -> None:
        super().__init__(host, timeout=10.0)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _chunked(data: bytes, size: int = 64 * 1024, *, finish: bool = True) -> bytes:
    parts = [
        f"{len(p):x}\r\n".encode("ascii") + p + b"\r\n"
        for i in range(0, len(data), size)
        for p in (data[i : i + size],)
    ]
    return b"".join(parts) + (b"0\r\n\r\n" if finish else b"")


def _make_response(
    body: bytes,
    *,
    content_type: str | None,
    chunked: bool,
    declared_len: int | None = None,
    finish: bool = True,
) -> http.client.HTTPResponse:
    ct = f"Content-Type: {content_type}\r\n".encode("ascii") if content_type else b""
    if chunked:
        framing = b"Transfer-Encoding: chunked\r\n\r\n" + _chunked(body, finish=finish)
    else:
        length = len(body) if declared_len is None else declared_len
        framing = f"Content-Length: {length}\r\n\r\n".encode("ascii") + body
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\n" + ct + framing)
    resp = http.client.HTTPResponse(sock)
    resp.begin()
    return resp


@contextlib.contextmanager
def _serve(
    upstream: http.client.HTTPResponse,
) -> Generator[tuple[PrivacyProxyServer, Path, io.StringIO], None, None]:
    stderr_buf = io.StringIO()

    def forward(_req: UpstreamRequest) -> UpstreamResponse:
        return UpstreamResponse(
            upstream.status, upstream.reason, tuple(upstream.getheaders()), upstream
        )

    with (
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
        contextlib.redirect_stderr(stderr_buf),
    ):
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path,
            host_config=Path(folder) / "missing.toml",
            extra_allowed_hosts=("api.github.com",),
            forwarder=forward,
        ) as srv:
            thread = threading.Thread(
                target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
            )
            thread.start()
            try:
                yield srv, sock_path, stderr_buf
            finally:
                srv.shutdown()
                thread.join(timeout=5.0)


def _get(
    sock_path: Path, path: str
) -> tuple[http.client.HTTPResponse, _UnixHTTPConnection]:
    conn = _UnixHTTPConnection(sock_path)
    conn.request("GET", path)
    return conn.getresponse(), conn


@pytest.mark.parametrize(
    "content_type,chunked,size",
    [
        ("application/octet-stream", False, 256 * 1024),
        ("application/octet-stream", True, 256 * 1024),
        ("text/plain; charset=utf-8", False, 256 * 1024),
        ("application/json", False, _OBSERVE_RESPONSE_CAP + 128 * 1024),
        ("application/vnd.github+json", False, _OBSERVE_RESPONSE_CAP + 128 * 1024),
        ("application/json", True, _OBSERVE_RESPONSE_CAP + 256 * 1024),
    ],
)
def test_observe_streams_non_json_and_oversized_responses(
    content_type: str, chunked: bool, size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b'{"node_id":"SKIP_ME","pad":"' + b"x" * (size - 30) + b'"}'
    upstream = _make_response(payload, content_type=content_type, chunked=chunked)
    reads = Mock(wraps=upstream.read)
    monkeypatch.setattr(upstream, "read", reads)

    with _serve(upstream) as (srv, sock_path, stderr_buf):
        resp, conn = _get(sock_path, "/repos/acme/app/releases/assets/1")
        got = resp.read()
        conn.close()
        assert resp.status == 200 and got == payload
        if chunked:
            assert resp.getheader("Transfer-Encoding") == "chunked"
        assert srv.node_cache.get("SKIP_ME") is None
        assert len(reads.call_args_list) > 1
        assert all(c.args and 0 < c.args[0] <= 64 * 1024 for c in reads.call_args_list)
        assert stderr_buf.getvalue() == ""


@pytest.mark.parametrize(
    "content_type,chunked,total_len",
    [
        ("application/json; charset=utf-8", False, 64),
        ("application/vnd.github+json", True, 64),
        (None, False, 64),
        ("application/json", True, _OBSERVE_RESPONSE_CAP),
    ],
)
def test_observe_caches_node_ids_for_json_and_untyped_up_to_cap(
    content_type: str | None, chunked: bool, total_len: int
) -> None:
    prefix, suffix = b'{"node_id":"PR_OK","pad":"', b'"}'
    payload = prefix + b"z" * (total_len - len(prefix) - len(suffix)) + suffix
    upstream = _make_response(payload, content_type=content_type, chunked=chunked)

    with _serve(upstream) as (srv, sock_path, stderr_buf):
        resp, conn = _get(sock_path, "/repos/acme/app/pulls/7")
        got = resp.read()
        conn.close()
        assert resp.status == 200 and got == payload
        assert srv.node_cache.get("PR_OK") == "acme/app"
        assert stderr_buf.getvalue() == ""


@pytest.mark.parametrize(
    "content_type,chunked",
    [("application/json", False), (None, False), ("application/json", True)],
)
def test_dropped_upstream_on_observed_response_returns_502(
    content_type: str | None, chunked: bool
) -> None:
    upstream = _make_response(
        b'{"node_id":"PARTIAL"}',
        content_type=content_type,
        chunked=chunked,
        declared_len=4096,
        finish=False,
    )

    with _serve(upstream) as (srv, sock_path, stderr_buf):
        resp, conn = _get(sock_path, "/repos/acme/app/pulls/1")
        err = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 502 and "IncompleteRead" in err["message"]
        assert srv.node_cache.get("PARTIAL") is None
        assert stderr_buf.getvalue() == ""


@pytest.mark.parametrize(
    "content_type,chunked,body_bytes,declared_len",
    [
        ("application/octet-stream", False, 128 * 1024, 512 * 1024),
        ("application/octet-stream", True, 128 * 1024, None),
        ("application/json", True, _OBSERVE_RESPONSE_CAP + 128 * 1024, None),
    ],
)
def test_dropped_upstream_on_streamed_response_signals_incomplete_read(
    content_type: str, chunked: bool, body_bytes: int, declared_len: int | None
) -> None:
    upstream = _make_response(
        b"d" * body_bytes,
        content_type=content_type,
        chunked=chunked,
        declared_len=declared_len,
        finish=False,
    )

    with _serve(upstream) as (_srv, sock_path, stderr_buf):
        resp, conn = _get(sock_path, "/repos/acme/app/releases/assets/9")
        assert resp.status == 200
        with pytest.raises(http.client.IncompleteRead):
            resp.read()
        conn.close()
        assert stderr_buf.getvalue() == ""
