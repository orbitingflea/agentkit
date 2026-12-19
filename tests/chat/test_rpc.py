"""Unit tests for shared Unix RPC server and client (_rpc.py)."""

from __future__ import annotations

import array
import contextlib
import json
import os
import socket
import stat
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat._attachments import open_regular_file_fd
from agentkit.chat._rpc import (
    IPCError,
    UnixRpcServer,
    prepare_socket_path,
    recv_request,
    send_command,
)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


@contextlib.contextmanager
def _short_sock(tmp_path: Path, name: str = "rpc.sock") -> Generator[Path]:
    candidate = tmp_path / name
    if len(str(candidate)) < 95:
        yield candidate
        return
    with tempfile.TemporaryDirectory(prefix="ac-rpc-", dir="/tmp") as td:
        yield Path(td) / name


def test_rpc_roundtrip_permissions_and_attachments(tmp_path: Path) -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []

    def handler(principal: str, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        if cmd == "post":
            files = [(name, fp.read().decode("utf-8")) for name, fp in args["files"]]
            seen.append((principal, cmd, {"text": args["text"], "files": files}))
            return {"count": len(files)}
        seen.append((principal, cmd, args))
        return {"echo": args.get("msg", "")}

    sample = tmp_path / "note.txt"
    sample.write_text("hello attachment", encoding="utf-8")

    with _short_sock(tmp_path) as sock_path:
        with UnixRpcServer(sock_path, handler, unlink_socket=True) as srv:
            mode = stat.S_IMODE(os.lstat(srv.socket_path).st_mode)
            assert mode == 0o600

            res = send_command(srv.socket_path, "tok-1", "ping", {"msg": "hi"})
            assert res == {"echo": "hi"}

            name, fd = open_regular_file_fd(str(sample))
            try:
                res2 = send_command(
                    srv.socket_path,
                    "tok-1",
                    "post",
                    {"text": "see file", "files": [name]},
                    fds=[fd],
                )
            finally:
                os.close(fd)
            assert res2 == {"count": 1}
            assert seen[-1] == (
                "tok-1",
                "post",
                {"text": "see file", "files": [("note.txt", "hello attachment")]},
            )

            # Unexpected FDs on a non-file command are rejected cleanly.
            name2, fd2 = open_regular_file_fd(str(sample))
            try:
                with pytest.raises(IPCError, match="unexpected file descriptors"):
                    send_command(
                        srv.socket_path, "tok-1", "ping", {"files": [name2]}, fds=[fd2]
                    )
            finally:
                os.close(fd2)

        assert not Path(sock_path).exists()


def test_rpc_enter_request_gate_runs_before_handler(tmp_path: Path) -> None:
    @contextlib.contextmanager
    def gate(token: str, cmd: str, args: dict[str, Any]) -> Generator[str]:
        if token != "good-token":
            raise PermissionError("unauthorized token")
        yield f"session:{token}"

    def handler(principal: str, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"principal": principal, "cmd": cmd}

    with (
        _short_sock(tmp_path) as sock_path,
        UnixRpcServer(sock_path, handler, enter_request=gate) as srv,
    ):
        assert send_command(srv.socket_path, "good-token", "read", {}) == {
            "principal": "session:good-token",
            "cmd": "read",
        }
        with pytest.raises(IPCError, match="unauthorized token"):
            send_command(srv.socket_path, "bad-token", "read", {})


def test_rpc_stalled_client_times_out_without_hanging_close_or_leaking_fds(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"payload")

    with _short_sock(tmp_path) as sock_path:
        base_fds = _open_fd_count()
        srv = UnixRpcServer(
            sock_path,
            lambda _p, _c, _a: {"ok": True},
            io_timeout=0.15,
            unlink_socket=True,
        )
        # Connect a stalled client that sends partial JSON + an SCM_RIGHTS FD and hangs.
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        _, sent_fd = open_regular_file_fd(str(sample))
        try:
            client.connect(srv.socket_path)
            anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [sent_fd]))]
            client.sendmsg([b'{"token":"x","cmd":"post"'], anc)
            os.close(sent_fd)
            sent_fd = -1

            start = time.monotonic()
            srv.close()
            elapsed = time.monotonic() - start
            # Close must finish once the stalled connection hits io_timeout.
            assert elapsed < 1.5
        finally:
            if sent_fd >= 0:
                os.close(sent_fd)
            client.close()

        assert _open_fd_count() == base_fds


def test_rpc_close_drains_in_flight_handler(tmp_path: Path) -> None:
    started = threading.Event()
    allow_finish = threading.Event()

    def slow_handler(_p: str, _c: str, _a: dict[str, Any]) -> dict[str, Any]:
        started.set()
        assert allow_finish.wait(timeout=2.0)
        return {"done": True}

    with _short_sock(tmp_path) as sock_path:
        srv = UnixRpcServer(sock_path, slow_handler, io_timeout=5.0, unlink_socket=True)
        out: list[dict[str, Any]] = []
        client_thread = threading.Thread(
            target=lambda: out.append(send_command(srv.socket_path, "tok", "work", {}))
        )
        client_thread.start()
        assert started.wait(timeout=2.0)

        closed = threading.Event()
        closer = threading.Thread(target=lambda: (srv.close(), closed.set()))
        closer.start()
        time.sleep(0.05)
        assert not closed.is_set()

        allow_finish.set()
        client_thread.join(timeout=2.0)
        closer.join(timeout=2.0)
        assert out == [{"done": True}]
        assert closed.is_set()
        # Idempotent second close.
        srv.close()


def test_rpc_prepare_socket_path_and_inode_safe_unlink(tmp_path: Path) -> None:
    # Rejects symlinks and regular files.
    target = tmp_path / "real.txt"
    target.write_text("x", encoding="utf-8")
    link = tmp_path / "link.sock"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        prepare_socket_path(link)
    with pytest.raises(ValueError, match="not a socket"):
        prepare_socket_path(target)

    # Cleans up a stale bound socket with no listener.
    with _short_sock(tmp_path, "stale.sock") as stale_path:
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(stale_path))
        stale.close()
        assert stale_path.exists()
        assert prepare_socket_path(stale_path) == stale_path.absolute()
        assert not stale_path.exists()

    # Rejects an actively listening socket; preserves replacement socket on unlink.
    with _short_sock(tmp_path, "live.sock") as live_path:
        srv = UnixRpcServer(
            live_path,
            lambda _p, _c, _a: {},
            prepare_path=True,
            unlink_socket=True,
        )
        with pytest.raises(RuntimeError, match="already in use"):
            prepare_socket_path(live_path)

        # Replace socket path with another file before closing: inode check keeps it.
        live_path.unlink()
        live_path.write_text("replacement", encoding="utf-8")
        srv.close()
        assert live_path.read_text(encoding="utf-8") == "replacement"


def test_recv_request_splits_first_line_and_rejects_bad_json(tmp_path: Path) -> None:
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s1.sendall(b'{"a":1}\nextra')
        s1.shutdown(socket.SHUT_WR)
        raw, fds = recv_request(s2)
        assert raw == b'{"a":1}\n'
        assert fds == []
    finally:
        s1.close()
        s2.close()

    with (
        _short_sock(tmp_path, "bad.sock") as sock_path,
        UnixRpcServer(sock_path, lambda _p, _c, _a: {}) as srv,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock,
    ):
        sock.connect(srv.socket_path)
        sock.sendall(b"not-json\n")
        resp = json.loads(sock.recv(4096).decode("utf-8"))
        assert resp["ok"] is False
        assert "invalid JSON" in resp["error"]
