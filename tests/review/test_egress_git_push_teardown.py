"""Regression tests for git-push-gate listener socket teardown."""

from __future__ import annotations

import io
import socket
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest
from egress_support import (
    GATE_ALL_REMOTES,
    check_git,
    check_push,
    commit,
    init_pair,
    leak_runner,
)

from agentkit.review._egress import git_push


def _short_sock_path() -> tuple[tempfile.TemporaryDirectory[str], Path]:
    td = tempfile.TemporaryDirectory(prefix="ar-pgt-", dir="/tmp")
    return td, Path(td.name) / "g.sock"


def test_serve_hook_socket_wakes_on_shutdown_after_request() -> None:
    td, sock_path = _short_sock_path()
    with td, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(sock_path))
        srv.listen(4)
        assert srv.gettimeout() is None

        seen: list[tuple[str, str, bytes]] = []
        err = io.StringIO()

        def _on_invocation(remote_name: str, remote_url: str, body: bytes) -> bool:
            seen.append((remote_name, remote_url, body))
            return True

        listener = threading.Thread(
            target=git_push._serve_hook_socket,
            args=(srv, _on_invocation, err),
            daemon=True,
        )
        listener.start()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(sock_path))
            client.sendall(b"origin\thttps://example.com/r.git\nrefs/heads/main\n")
            client.shutdown(socket.SHUT_WR)
            assert client.recv(16) == b"OK"

        srv.shutdown(socket.SHUT_RDWR)
        listener.join(timeout=2.0)
        assert not listener.is_alive()
        assert seen == [("origin", "https://example.com/r.git", b"refs/heads/main\n")]
        assert err.getvalue() == ""


def test_serve_hook_socket_exits_when_shutdown_precedes_accept() -> None:
    td, sock_path = _short_sock_path()
    with td, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(sock_path))
        srv.listen(4)
        srv.shutdown(socket.SHUT_RDWR)

        listener = threading.Thread(
            target=git_push._serve_hook_socket,
            args=(srv, lambda _n, _u, _b: True, io.StringIO()),
            daemon=True,
        )
        listener.start()
        listener.join(timeout=2.0)
        assert not listener.is_alive()


def test_run_git_push_gate_wakes_blocking_listener_via_shutdown(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare, work = init_pair(tmp_path)
    commit(work, "a.txt", "clean\n", "init")
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    observed_timeouts: list[float | None] = []
    shutdown_hows: list[int] = []

    class _TrackingSocket(socket.socket):
        def listen(self, backlog: int = 0) -> None:
            super().listen(backlog)
            observed_timeouts.append(self.gettimeout())

        def shutdown(self, how: int) -> None:
            shutdown_hows.append(how)
            super().shutdown(how)

    monkeypatch.setattr(git_push.socket, "socket", _TrackingSocket)

    # Missing real_git triggers OSError before any hook connects; listener still wakes via shutdown.
    rc, err = check_git(
        host_toml,
        leak_runner(),
        ["-C", str(work), "push", "origin", "main"],
        real_git=str(tmp_path / "does-not-exist-git"),
    )
    assert rc == 1
    assert "failed to run git push" in err
    assert observed_timeouts == [None]
    assert shutdown_hows == [socket.SHUT_RDWR]

    # Normal push uses blocking accept (no polling timeout) and wakes listener via shutdown.
    rc, err = check_push(host_toml, leak_runner(), work, "origin", "main")
    assert rc == 0, err
    assert observed_timeouts == [None, None]
    assert shutdown_hows == [socket.SHUT_RDWR, socket.SHUT_RDWR]
