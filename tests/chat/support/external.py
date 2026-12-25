"""Fake external chat backend for router and listing tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from agentkit.chat import Channel, ExternalNotFoundError, Thread
from agentkit.chat._listing import ListStatus
from agentkit.chat._types import ListedThread, ThreadPage


class FakeExternal:
    def __init__(
        self,
        prefix: str,
        label: str,
        rows: Sequence[ListedThread] = (),
        *,
        texts: Mapping[str, str] | None = None,
        fail: str | None = None,
    ) -> None:
        self.prefix = prefix
        self._label = label
        self._rows = rows
        self._texts = texts or {}
        self._fail = fail
        self.calls: list[tuple[str | None, ListStatus, int | None]] = []
        self.posts: list[tuple[str, str, str]] = []

    def list_channels(self) -> list[Channel]:
        return [Channel(self.prefix, self._label)]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        self.calls.append((channel, status, limit))
        if self._fail is not None:
            raise RuntimeError(self._fail)
        return ThreadPage(
            tuple(
                row
                for row in self._rows
                if status in ("all", row.status)
                and channel in (None, self.prefix, row.channel_id)
            ),
            complete=True,
        )

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        if self._fail is not None:
            raise RuntimeError(self._fail)
        if ref not in self._texts:
            raise ExternalNotFoundError(f"Unknown thread: {ref!r}")
        return self._texts[ref]

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        return Thread("ext-1", "ext-1", title)

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        self.posts.append((ref, channel, text))
        return "m-1"
