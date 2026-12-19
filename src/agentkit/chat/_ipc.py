"""Local Unix-socket IPC server and client for the neutral agent CLI."""

from __future__ import annotations

import contextlib
import secrets
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from agentkit.chat._attachments import (
    Attachment,
    FileInput,
    close_fds,
    open_ipc_attachments,
    open_regular_file_fd,
    resolve_attachments,
    validate_attachment_name,
)
from agentkit.chat._rpc import (
    DEFAULT_FILE_COMMANDS as _FILE_COMMANDS,
)
from agentkit.chat._rpc import (
    DEFAULT_IO_TIMEOUT,
    MAX_IPC_FDS,
    MAX_LINE_BYTES,
    IPCError,
    UnixRpcServer,
    recv_request,
    send_command,
)

__all__ = [
    "MAX_IPC_FDS",
    "MAX_LINE_BYTES",
    "Attachment",
    "CommandHandler",
    "FileInput",
    "IPCError",
    "IPCServer",
    "close_fds",
    "open_ipc_attachments",
    "open_regular_file_fd",
    "recv_request",
    "resolve_attachments",
    "send_command",
    "validate_attachment_name",
]

CommandHandler = Callable[[str, str, dict[str, Any]], dict[str, Any]]


class IPCServer:
    """Serves per-turn authenticated CLI calls over a 0o600 Unix domain socket.

    Each token stands for one runtime `session_id`; `handler(session_id, cmd, args)`
    runs the command.
    """

    def __init__(
        self,
        handler: CommandHandler,
        *,
        io_timeout: float = DEFAULT_IO_TIMEOUT,
    ) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._tokens: dict[str, str] = {}
        self._in_flight: dict[str, int] = {}
        self._closed = False
        self._close_done = False
        self._dir = Path(tempfile.mkdtemp(prefix="agentkit-chat-"))
        self.socket_path = str(self._dir / "core.sock")
        try:
            self._rpc = UnixRpcServer(
                self.socket_path,
                handler,
                io_timeout=io_timeout,
                file_commands=_FILE_COMMANDS,
                enter_request=self._enter_token,
                thread_name="agentkit-chat-ipc",
                closed_error="Router is closed",
            )
        except BaseException:
            shutil.rmtree(self._dir, ignore_errors=True)
            raise

    @contextlib.contextmanager
    def _enter_token(
        self, token: str, _cmd: str, _args: dict[str, Any]
    ) -> Generator[str]:
        with self._cond:
            session_id = self._tokens.get(token)
            if session_id is None:
                raise PermissionError("unauthorized or expired turn token")
            self._in_flight[token] = self._in_flight.get(token, 0) + 1
        try:
            yield session_id
        finally:
            with self._cond:
                remaining = self._in_flight[token] - 1
                if remaining == 0:
                    del self._in_flight[token]
                else:
                    self._in_flight[token] = remaining
                self._cond.notify_all()

    def issue_token(self, session_id: str) -> str:
        """Return a new token that runs commands as `session_id`."""
        token = secrets.token_urlsafe(24)
        with self._cond:
            if self._closed:
                raise RuntimeError("Router is closed")
            self._tokens[token] = session_id
        return token

    def revoke_token(self, token: str) -> None:
        """Invalidate `token` and wait for its in-flight commands to finish."""
        with self._cond:
            self._tokens.pop(token, None)
            while self._in_flight.get(token, 0) > 0:
                self._cond.wait()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                while not self._close_done:
                    self._cond.wait()
                return
            self._closed = True
            self._tokens.clear()
        try:
            self._rpc.close()
            shutil.rmtree(self._dir, ignore_errors=True)
        finally:
            with self._cond:
                self._close_done = True
                self._cond.notify_all()
