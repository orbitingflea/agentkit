"""Local `0o600` Unix socket bridge for `agentkit-chat-t3` commands."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Self

from agentkit.chat._router import Router
from agentkit.chat._rpc import DEFAULT_IO_TIMEOUT, UnixRpcServer

# Commands a caller may run without any subscribed chat thread; `open-thread`
# also needs `resolve_open_project`.
_EXTERNAL_COMMANDS = frozenset(
    {"list", "read", "open-thread", "subscribe", "unsubscribe"}
)


class T3Bridge:
    """Local `0o600` Unix socket bridge running `agentkit-chat-t3` commands on a `Router`.

    `T3CODE_THREAD_ID` is the caller's session ID.

    Trusted single-user local host model: the `0o600` socket restricts access to
    the owning Unix user, who already has filesystem access to `data_dir`, so
    `T3CODE_THREAD_ID` serves as a thread routing key rather than a cross-agent
    sandbox boundary.
    """

    def __init__(
        self,
        router: Router,
        *,
        socket_path: str | Path,
        resolve_open_project: Callable[[str | None], str] | None = None,
        validate_bind_session: Callable[[str], None] | None = None,
        io_timeout: float = DEFAULT_IO_TIMEOUT,
    ) -> None:
        """`resolve_open_project(channel)` picks the channel for `open-thread`;
        `validate_bind_session` checks a session before it subscribes."""
        self._router = router
        self._resolve_open_project = resolve_open_project
        self._validate_bind_session = validate_bind_session
        self._rpc = UnixRpcServer(
            socket_path,
            self._handle,
            io_timeout=io_timeout,
            enter_request=self._authorize,
            prepare_path=True,
            unlink_socket=True,
            thread_name="agentkit-chat-t3-bridge",
            closed_error="T3 bridge is closed",
        )

    @property
    def socket_path(self) -> str:
        return self._rpc.socket_path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._rpc.close()

    @contextlib.contextmanager
    def _authorize(
        self, t3_thread_id: str, cmd: str, args: dict[str, Any]
    ) -> Generator[str]:
        subscribed = bool(t3_thread_id and self._router.subscriptions_for(t3_thread_id))
        if not subscribed and not self._allow_unsubscribed(cmd, args):
            raise PermissionError(f"unknown T3 thread: {t3_thread_id!r}")
        yield t3_thread_id

    def _handle(
        self, t3_thread_id: str, cmd: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._router.dispatch_command(
            t3_thread_id,
            cmd,
            args,
            resolve_channel=self._resolve_query_channel,
            resolve_open_project=self._resolve_open_project,
            validate_session=self._validate_bind_session,
        )

    def _allow_unsubscribed(self, cmd: str, args: dict[str, Any]) -> bool:
        if cmd == "post":
            channel = args.get("channel")
            thread = args.get("thread")
            return (
                isinstance(channel, str)
                and isinstance(thread, str)
                and bool(thread)
                and self._router.match_external(channel) is not None
            )
        if cmd == "open-thread":
            channel = args.get("channel")
            if (
                isinstance(channel, str)
                and self._router.match_external(channel) is not None
            ):
                return True
            return self._resolve_open_project is not None
        return cmd in _EXTERNAL_COMMANDS

    def _resolve_query_channel(self, channel: str | None) -> str | None:
        if channel is None or self._resolve_open_project is None:
            return channel
        if any(item.id == channel for item in self._router.core.list_channels()):
            return channel
        return self._resolve_open_project(channel)
