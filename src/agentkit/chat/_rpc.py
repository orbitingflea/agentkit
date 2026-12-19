"""Shared local Unix-socket JSON + `SCM_RIGHTS` FD RPC server and client."""

from __future__ import annotations

import array
import contextlib
import json
import logging
import os
import socket
import socketserver
import stat
import threading
from collections.abc import Callable, Collection, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Self

from agentkit.chat._attachments import close_fds, open_ipc_attachments
from agentkit.chat._validate import seconds

logger = logging.getLogger(__name__)

MAX_LINE_BYTES = 16 * 1024 * 1024
MAX_IPC_FDS = 16
DEFAULT_IO_TIMEOUT = 30.0
DEFAULT_FILE_COMMANDS = frozenset({"post", "open-thread"})

RpcHandler = Callable[[str, str, dict[str, Any]], dict[str, Any]]
RequestGate = Callable[[str, str, dict[str, Any]], AbstractContextManager[str]]

_FD_ITEMSIZE = array.array("i").itemsize
_CMSG_CLOEXEC = getattr(socket, "MSG_CMSG_CLOEXEC", 0)

__all__ = [
    "DEFAULT_FILE_COMMANDS",
    "DEFAULT_IO_TIMEOUT",
    "MAX_IPC_FDS",
    "MAX_LINE_BYTES",
    "IPCError",
    "RequestGate",
    "RpcHandler",
    "UnixRpcServer",
    "prepare_socket_path",
    "recv_request",
    "send_command",
]


class IPCError(RuntimeError):
    """Raised when a local Unix RPC request fails."""


def recv_request(sock: socket.socket) -> tuple[bytes, list[int]]:
    """Read one newline-terminated JSON request and any `SCM_RIGHTS` fds."""
    buf = bytearray()
    fds: list[int] = []
    cmsg_space = socket.CMSG_SPACE(MAX_IPC_FDS * _FD_ITEMSIZE)
    try:
        while True:
            chunk, ancdata, flags, _ = sock.recvmsg(65536, cmsg_space, _CMSG_CLOEXEC)
            for cmsg_level, cmsg_type, cmsg_data in ancdata:
                if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                    received = array.array("i")
                    usable = len(cmsg_data) - (len(cmsg_data) % _FD_ITEMSIZE)
                    received.frombytes(cmsg_data[:usable])
                    for fd in received:
                        if not _CMSG_CLOEXEC:
                            os.set_inheritable(fd, False)
                        fds.append(fd)
            if flags & socket.MSG_CTRUNC or len(fds) > MAX_IPC_FDS:
                raise ValueError(f"too many attached files (max {MAX_IPC_FDS})")
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk or len(buf) > MAX_LINE_BYTES:
                break
    except BaseException:
        close_fds(fds)
        raise
    nl = buf.find(b"\n")
    raw = bytes(buf[: nl + 1] if nl >= 0 else buf)
    if len(raw) > MAX_LINE_BYTES:
        close_fds(fds)
    return raw, fds


def prepare_socket_path(socket_path: str | Path) -> Path:
    """Validate and clean a stale fixed Unix socket path before binding."""
    path = Path(socket_path).absolute()
    if path.is_symlink():
        raise ValueError(f"Bridge socket path is a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return path
    if not stat.S_ISSOCK(mode):
        raise ValueError(f"Bridge socket path exists and is not a socket: {path}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            path.unlink(missing_ok=True)
            return path
        except (BlockingIOError, TimeoutError):
            pass
    raise RuntimeError("Bridge socket is already in use")


class _TrackedUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[socketserver.BaseRequestHandler],
        owner: UnixRpcServer,
    ) -> None:
        self._owner = owner
        super().__init__(server_address, handler_cls)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._owner._begin_conn():
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.shutdown_request(request)
            self._owner._finish_conn()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._owner._finish_conn()


class UnixRpcServer:
    """0o600 Unix-socket JSON+FD RPC server with per-connection timeout and drain.

    Accepted sockets get `io_timeout`, `_in_flight` tracks every active
    connection through socket close, and `close()` drains `_in_flight` to zero
    before returning.
    """

    def __init__(
        self,
        socket_path: str | Path,
        handler: RpcHandler,
        *,
        io_timeout: float = DEFAULT_IO_TIMEOUT,
        file_commands: Collection[str] = DEFAULT_FILE_COMMANDS,
        enter_request: RequestGate | None = None,
        prepare_path: bool = False,
        unlink_socket: bool = False,
        thread_name: str = "agentkit-chat-rpc",
        closed_error: str = "RPC server is closed",
        serve_poll_interval: float = 0.05,
    ) -> None:
        self._io_timeout = seconds(io_timeout, "io_timeout")
        self._handler = handler
        self._file_commands = frozenset(file_commands)
        self._enter_request = enter_request
        self._unlink_socket = unlink_socket
        self._closed_error = closed_error
        self._cond = threading.Condition(threading.Lock())
        self._in_flight = 0
        self._closed = False
        self._close_done = False

        path = (
            prepare_socket_path(socket_path)
            if prepare_path
            else Path(socket_path).absolute()
        )
        self._socket_path = str(path)
        self._sock_id: tuple[int, int] | None = None
        server: _TrackedUnixServer | None = None
        try:
            server = _TrackedUnixServer(self._socket_path, self._handler_class(), self)
            st = path.lstat()
            self._sock_id = (st.st_dev, st.st_ino)
            os.chmod(self._socket_path, 0o600)
            self._server = server
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": serve_poll_interval},
                name=thread_name,
                daemon=True,
            )
            self._thread.start()
        except BaseException:
            if self._unlink_socket:
                self._unlink_own_socket()
            if server is not None:
                server.server_close()
            raise

    @property
    def socket_path(self) -> str:
        """Absolute filesystem path of the bound Unix socket."""
        return self._socket_path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _begin_conn(self) -> bool:
        with self._cond:
            if self._closed:
                return False
            self._in_flight += 1
            return True

    def _finish_conn(self) -> None:
        with self._cond:
            self._in_flight -= 1
            if self._in_flight == 0:
                self._cond.notify_all()

    def close(self) -> None:
        """Stop accepting connections, optionally unlink socket, and drain in-flight."""
        with self._cond:
            if self._closed:
                while not self._close_done:
                    self._cond.wait()
                return
            self._closed = True
        try:
            self._server.shutdown()
            if self._unlink_socket:
                self._unlink_own_socket()
            self._server.server_close()
            self._thread.join(timeout=2.0)
            with self._cond:
                while self._in_flight > 0:
                    self._cond.wait()
        finally:
            with self._cond:
                self._close_done = True
                self._cond.notify_all()

    def _unlink_own_socket(self) -> None:
        # Unlink before `server_close()`: the bound listener pins its inode,
        # so a replacement socket at this path can never share `_sock_id`.
        if self._sock_id is None:
            return
        path = Path(self._socket_path)
        try:
            st = path.lstat()
            if (st.st_dev, st.st_ino) == self._sock_id:
                path.unlink()
        except FileNotFoundError:
            pass

    def _handler_class(self) -> type[socketserver.BaseRequestHandler]:
        owner = self

        class RequestHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                fds: list[int] = []
                try:
                    self.request.settimeout(owner._io_timeout)
                    try:
                        raw, fds = recv_request(self.request)
                    except ValueError as exc:
                        resp: dict[str, Any] = {"ok": False, "error": str(exc)}
                    except (TimeoutError, OSError):
                        return
                    else:
                        if not raw:
                            return
                        if len(raw) > MAX_LINE_BYTES:
                            resp = {"ok": False, "error": "request too large"}
                        else:
                            resp = owner._dispatch(raw, fds)
                    with contextlib.suppress(TimeoutError, OSError):
                        self.request.sendall(
                            (json.dumps(resp, ensure_ascii=False) + "\n").encode(
                                "utf-8"
                            )
                        )
                finally:
                    close_fds(fds)

        return RequestHandler

    def _dispatch(self, raw: bytes, fds: list[int]) -> dict[str, Any]:
        try:
            req = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"ok": False, "error": f"invalid JSON: {exc}"}
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be a JSON object"}
        token = req.get("token")
        cmd = req.get("cmd")
        args = req.get("args")
        if not isinstance(token, str) or not isinstance(cmd, str):
            return {"ok": False, "error": "missing token or cmd"}
        if not isinstance(args, dict):
            return {"ok": False, "error": "args must be an object"}
        with self._cond:
            if self._closed:
                return {"ok": False, "error": self._closed_error}
        try:
            with contextlib.ExitStack() as stack:
                principal = (
                    stack.enter_context(self._enter_request(token, cmd, args))
                    if self._enter_request is not None
                    else token
                )
                if cmd in self._file_commands and ("files" in args or fds):
                    args = {
                        **args,
                        "files": open_ipc_attachments(
                            args.get("files", ()), fds, stack
                        ),
                    }
                elif fds:
                    raise ValueError("unexpected file descriptors")
                result = self._handler(principal, cmd, args)
        except Exception as exc:
            logger.debug("Unix RPC command failed", exc_info=True)
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "result": result}


def send_command(
    socket_path: str | Path,
    token: str,
    cmd: str,
    args: dict[str, Any],
    *,
    fds: Sequence[int] = (),
    io_timeout: float | None = None,
) -> dict[str, Any]:
    """Send one JSON command (and optional `SCM_RIGHTS` fds) to a Unix RPC socket."""
    if len(fds) > MAX_IPC_FDS:
        raise IPCError(f"too many attached files (max {MAX_IPC_FDS})")
    if io_timeout is not None:
        io_timeout = seconds(io_timeout, "io_timeout")
    payload = (
        json.dumps(
            {"token": token, "cmd": cmd, "args": args},
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    if len(payload) > MAX_LINE_BYTES:
        raise IPCError("request too large")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            if io_timeout is not None:
                sock.settimeout(io_timeout)
            sock.connect(str(socket_path))
            if fds:
                ancdata = [
                    (socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))
                ]
                sent = sock.sendmsg([payload[:1]], ancdata)
                if sent < len(payload):
                    sock.sendall(payload[sent:])
            else:
                sock.sendall(payload)
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as reader:
                raw = reader.readline(MAX_LINE_BYTES + 1)
    except OSError as exc:
        raise IPCError(f"IPC connection failed: {exc}") from exc
    if not raw:
        raise IPCError("empty response from Core IPC")
    if len(raw) > MAX_LINE_BYTES:
        raise IPCError("response too large")
    try:
        resp = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IPCError(f"malformed IPC response: {exc}") from exc
    if not isinstance(resp, dict):
        raise IPCError("malformed IPC response")
    if not resp.get("ok"):
        raise IPCError(str(resp.get("error", "unknown IPC error")))
    result = resp.get("result")
    if not isinstance(result, dict):
        raise IPCError("malformed IPC result")
    return result
