"""Tests for SSLContext caching, host.toml stat-caching, and client socket handling."""

from __future__ import annotations

import contextlib
import io
import os
import socket
import ssl
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from agentkit.review._egress import (
    PrivacyProxyServer,
    UpstreamRequest,
    UpstreamResponse,
    http_wire,
)
from agentkit.review._egress import proxy as proxy_mod


def _write_host(hcw: Any, runs_db: Path, allowed_hosts: list[str]) -> Path:
    hosts_toml = ", ".join(f'"{host}"' for host in allowed_hosts)
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=f"[privacy_check]\nproxy_allowed_hosts = [{hosts_toml}]\n",
    )


@contextlib.contextmanager
def _serve_proxy(
    host_toml: Path,
    forwarder: http_wire.UpstreamForwarder,
    *,
    client_timeout: float | None = 30.0,
) -> Generator[tuple[PrivacyProxyServer, Path, io.StringIO], None, None]:
    stderr_buf = io.StringIO()
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
        contextlib.redirect_stderr(stderr_buf),
    ):
        sock_path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(
            sock_path,
            host_config=host_toml,
            forwarder=forwarder,
            client_timeout=client_timeout,
        ) as srv:
            thread = threading.Thread(
                target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
            )
            thread.start()
            try:
                yield srv, sock_path, stderr_buf
            finally:
                srv.shutdown()
                thread.join(timeout=5.0)


def test_default_ssl_context_caches_invalidates_and_respects_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(http_wire, "_SSL_CONTEXT_CACHE", None)
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(b"")
    ca_dir_a, ca_dir_b = tmp_path / "certs-a", tmp_path / "certs-b"
    ca_dir_a.mkdir()
    ca_dir_b.mkdir()
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir_a))

    ctx1 = http_wire._default_ssl_context()
    assert http_wire._default_ssl_context() is ctx1

    ca_file.write_bytes(b"\n")
    ctx2 = http_wire._default_ssl_context()
    assert ctx2 is not ctx1 and http_wire._default_ssl_context() is ctx2

    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir_b))
    ctx3 = http_wire._default_ssl_context()
    assert ctx3 is not ctx2

    monkeypatch.delenv("SSL_CERT_FILE")
    ctx4 = http_wire._default_ssl_context()
    assert ctx4 is not ctx3 and http_wire._default_ssl_context() is ctx4

    created: list[object] = []
    monkeypatch.setattr(
        ssl,
        "create_default_context",
        lambda: created.append(object()) or created[-1],
    )
    m1, m2 = http_wire._default_ssl_context(), http_wire._default_ssl_context()
    assert m1 is not m2 and created == [m1, m2]


def test_effective_allowed_hosts_stat_cache_and_live_reload(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_db = tmp_path / "runs.sqlite"
    host_toml = _write_host(host_config_writer, runs_db, ["api.github.com"])
    load_calls = 0
    real_load = proxy_mod.load_host_config

    def counting_load(path: Path | None = None) -> Any:
        nonlocal load_calls
        load_calls += 1
        return real_load(path)

    monkeypatch.setattr(proxy_mod, "load_host_config", counting_load)

    with (
        tempfile.TemporaryDirectory(dir="/tmp") as folder,
        PrivacyProxyServer(
            Path(folder) / "proxy.sock",
            host_config=host_toml,
            extra_allowed_hosts=("extra.example.com",),
            forwarder=lambda _req: UpstreamResponse(200, "OK", (), b""),
        ) as srv,
    ):
        expected = frozenset({"api.github.com", "extra.example.com"})
        assert srv.effective_allowed_hosts() == expected
        assert srv.effective_allowed_hosts() == expected
        assert load_calls == 1

        _write_host(host_config_writer, runs_db, ["api.github.com", "ghe.example.com"])
        reloaded = frozenset({"api.github.com", "ghe.example.com", "extra.example.com"})
        assert srv.effective_allowed_hosts() == reloaded
        assert srv.effective_allowed_hosts() == reloaded
        assert load_calls == 2

        staged = host_toml.with_suffix(".toml.new")
        staged.write_text(
            host_toml.read_text(encoding="utf-8").replace(
                "ghe.example.com", "ghe2.example.com"
            ),
            encoding="utf-8",
        )
        os.replace(staged, host_toml)
        assert srv.effective_allowed_hosts() == frozenset(
            {"api.github.com", "ghe2.example.com", "extra.example.com"}
        )
        assert load_calls == 3

        host_toml.unlink()
        assert srv.effective_allowed_hosts() == frozenset({"extra.example.com"})
        assert load_calls == 3


def test_proxy_names_the_error_when_host_config_breaks_while_it_runs(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer, tmp_path / "runs.sqlite", ["api.github.com"]
    )
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(200, "OK", (), b"ok")

    with _serve_proxy(host_toml, forward) as (_srv, sock_path, _stderr_buf):
        host_toml.write_text("[privacy_check\n", encoding="utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(5.0)
            client.connect(str(sock_path))
            client.sendall(b"GET /repos/o/r HTTP/1.1\r\nHost: api.github.com\r\n\r\n")
            reply = client.makefile("rb").read()
    assert reply.startswith(b"HTTP/1.1 503")
    assert b"config error" in reply and b"host.toml" in reply
    assert forwarded == []


def test_proxy_client_timeout_validation_and_stalled_clients(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer, tmp_path / "runs.sqlite", ["api.github.com"]
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        sock_path = Path(folder) / "proxy.sock"
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="client_timeout"):
                PrivacyProxyServer(sock_path, host_config=host_toml, client_timeout=bad)

    with _serve_proxy(
        host_toml,
        lambda _req: UpstreamResponse(200, "OK", (), b"ok"),
        client_timeout=0.15,
    ) as (_srv, sock_path, stderr_buf):
        baseline = threading.active_count()
        stalled: list[socket.socket] = []
        try:
            for _ in range(6):
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.connect(str(sock_path))
                client.sendall(b"GET /stalled HTTP/1.1\r\n")
                stalled.append(client)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and threading.active_count() > baseline:
                time.sleep(0.05)
            assert threading.active_count() <= baseline
        finally:
            for client in stalled:
                client.close()
    assert stderr_buf.getvalue() == ""


def test_proxy_suppresses_broken_pipe_and_closes_upstream_on_client_drop(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer, tmp_path / "runs.sqlite", ["api.github.com"]
    )
    closed = threading.Event()
    big_body = b"x" * (2 * 1024 * 1024)

    def forward(_req: UpstreamRequest) -> UpstreamResponse:
        conn = Mock()
        conn.close.side_effect = closed.set
        return UpstreamResponse(
            200,
            "OK",
            (("Content-Length", str(len(big_body))),),
            big_body,
            connection=conn,
        )

    with _serve_proxy(host_toml, forward) as (srv, sock_path, stderr_buf):
        assert srv.client_timeout == 30.0
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(sock_path))
            client.sendall(b"GET /large HTTP/1.1\r\nHost: api.github.com\r\n\r\n")
            assert client.recv(16).startswith(b"HTTP/1.1 200")
        assert closed.wait(timeout=5.0)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(sock_path))
            client.sendall(b"GET /truncated HTTP/1.1\r\n")
        time.sleep(0.1)
    assert stderr_buf.getvalue() == ""
