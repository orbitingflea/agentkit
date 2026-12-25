"""Local Unix-socket IPC server and client for the neutral agent CLI."""

from __future__ import annotations

import contextlib
import secrets
import shutil
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from agentkit.chat._lifecycle import Lifecycle
from agentkit.chat._rpc import DEFAULT_IO_TIMEOUT, UnixRpcServer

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
        self._in_flight: Counter[str] = Counter()
        self._life = Lifecycle(self._cond, "Router")
        self._dir = Path(tempfile.mkdtemp(prefix="agentkit-chat-"))
        self.socket_path = str(self._dir / "core.sock")
        try:
            self._rpc = UnixRpcServer(
                self.socket_path,
                handler,
                io_timeout=io_timeout,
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
            self._in_flight[token] += 1
        try:
            yield session_id
        finally:
            with self._cond:
                self._in_flight[token] -= 1
                if not self._in_flight[token]:
                    del self._in_flight[token]
                self._cond.notify_all()

    def issue_token(self, session_id: str) -> str:
        """Return a new token that runs commands as `session_id`."""
        token = secrets.token_urlsafe(24)
        with self._life.enter(), self._cond:
            self._tokens[token] = session_id
        return token

    def revoke_token(self, token: str) -> None:
        """Invalidate `token` and wait for its in-flight commands to finish."""
        with self._cond:
            self._tokens.pop(token, None)
            while self._in_flight[token]:
                self._cond.wait()

    def close(self) -> None:
        self._life.close(on_mark=self._tokens.clear, after_mark=self._cleanup)

    def _cleanup(self) -> None:
        self._rpc.close()
        shutil.rmtree(self._dir, ignore_errors=True)
