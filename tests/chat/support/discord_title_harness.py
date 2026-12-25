"""Fake Discord client and adapter harness for title/rename/status tests."""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat import discord as discord_mod
from agentkit.chat._discord_names import strip_status_prefix
from agentkit.chat._discord_wire import DISCORD_EPOCH_MS
from agentkit.chat._store import ThreadStore
from agentkit.chat.discord import DiscordAdapter
from support.chat import chat, wait_until
from support.discord_harness import ClientLifecycle, http_error

GUILD_ID = 1
PARENT_ID = 2
TITLE_PROJECT = f"discord-{GUILD_ID}-{PARENT_ID}"
_CLOCK_START = 1_700_000_000.0
_ids = itertools.count(10_000)
BELL = "\U0001f514 "


def snowflake_at(ts: float) -> int:
    ms = max(1, round(ts * 1000.0) - DISCORD_EPOCH_MS)
    return (ms << 22) | (next(_ids) & ((1 << 22) - 1))


class Clock:
    def __init__(self, start: float = _CLOCK_START) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class FakeThread:
    def __init__(self, name: str, *, created_at: float = _CLOCK_START) -> None:
        self.id = snowflake_at(created_at)
        self.name = name
        self.parent_id = PARENT_ID
        self.guild: Any = SimpleNamespace(id=GUILD_ID)
        self.type = discord.ChannelType.public_thread
        self.archived = False
        self.edits: list[str] = []
        self.errors: list[Exception] = []
        self.gate: asyncio.Event | None = None
        self.edit_started = threading.Event()

    async def edit(self, *, name: str) -> None:
        self.edit_started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.errors:
            raise self.errors.pop(0)
        self.edits.append(name)
        self.name = name

    async def send(self, content: str | None = None, **_: Any) -> Any:
        return SimpleNamespace(id=next(_ids))

    async def history(self, **_: Any) -> AsyncIterator[Any]:
        if False:
            yield None


@dataclass
class TitleGuild:
    id: int = GUILD_ID
    channels: list[Any] = field(default_factory=lambda: [SimpleNamespace(id=PARENT_ID)])
    active: list[FakeThread] = field(default_factory=list)

    async def active_threads(self) -> list[FakeThread]:
        return list(self.active)


class TitleClient(ClientLifecycle):
    on_message: Any
    on_raw_thread_update: Any
    on_ready: Any

    def __init__(self) -> None:
        super().__init__()
        self.user = SimpleNamespace(id=next(_ids))
        self.guild = TitleGuild()
        self.guilds = [self.guild]
        self.threads: dict[int, FakeThread] = {}
        self.cached = True
        self.fetches = 0
        self.fetch_gate: asyncio.Event | None = None

    def get_channel(self, channel_id: int) -> FakeThread | None:
        return self.threads.get(channel_id) if self.cached else None

    async def fetch_channel(self, channel_id: int) -> FakeThread:
        self.fetches += 1
        if self.fetch_gate is not None:
            await self.fetch_gate.wait()
        thread = self.threads.get(channel_id)
        if thread is None:
            raise http_error(discord.NotFound, 404, 10003)
        return thread


async def _idle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)
    await asyncio.sleep(0.015)
    for _ in range(10):
        await asyncio.sleep(0)


@dataclass
class TitleHarness:
    adapter: DiscordAdapter
    client: TitleClient
    core: Core
    router: Router
    clock: Clock
    worker: threading.Thread | None = None

    def start(self) -> None:
        self.worker = threading.Thread(target=self.adapter.run, daemon=True)
        self.worker.start()
        assert self.client.started.wait(timeout=30)

    def call(self, coro: Any) -> Any:
        assert self.client.loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self.client.loop).result(5)

    def thread(self, name: str = "topic") -> FakeThread:
        thread = FakeThread(name, created_at=self.clock.now)
        self.client.threads[thread.id] = thread
        self.router.on_message(
            TITLE_PROJECT, str(thread.id), "hi", strip_status_prefix(name)
        )
        self.adapter.bind(self.router)
        return thread

    def status(self, thread: FakeThread, status: str | None) -> None:
        self.adapter.set_status(TITLE_PROJECT, str(thread.id), status)
        if self.client.loop is not None:
            self.call(_idle())

    def poke(self, thread: FakeThread, *, after: float = 0.0, name: str = "") -> None:
        """Advance the clock, then send an unarchived thread update."""
        self.clock.now += after
        data = {"name": name or thread.name, "thread_metadata": {"archived": False}}
        payload = SimpleNamespace(
            thread_id=thread.id,
            thread_type=discord.ChannelType.public_thread,
            guild_id=GUILD_ID,
            parent_id=PARENT_ID,
            data=data,
        )
        self.call(self.client.on_raw_thread_update(payload))
        gate_blocked = (thread.gate is not None and not thread.gate.is_set()) or (
            self.client.fetch_gate is not None and not self.client.fetch_gate.is_set()
        )
        if gate_blocked:
            self.call(_idle())
        else:
            self.wait_idle(thread)

    def wake(self, thread: FakeThread) -> None:
        """Send an unarchived thread update without a name hint to re-trigger sync."""
        payload = SimpleNamespace(
            thread_id=thread.id,
            thread_type=discord.ChannelType.public_thread,
            guild_id=GUILD_ID,
            parent_id=PARENT_ID,
            data={"thread_metadata": {"archived": False}},
        )
        self.call(self.client.on_raw_thread_update(payload))

    def wait_idle(self, thread: FakeThread, *, timeout: float = 5.0) -> None:
        """Step the loop and wait until `NameSync` finishes active work for `thread`."""
        key = str(thread.id)
        deadline = time.monotonic() + timeout
        while True:
            self.call(_idle())
            if not self.adapter.is_name_busy(key):
                return
            assert time.monotonic() < deadline
            time.sleep(0.005)

    def title(self, thread: FakeThread) -> str:
        threads = self.core.list_threads(TITLE_PROJECT)
        return next(item.title for item in threads if item.key == str(thread.id))

    def message(self, channel: Any, text: str = "hi", *, mention: bool = True) -> Any:
        """Deliver a user message in `channel`; return a thread the bot created."""
        created: list[FakeThread] = []

        async def create_thread(*, name: str) -> FakeThread:
            thread = FakeThread(name, created_at=self.clock.now)
            self.client.threads[thread.id] = thread
            created.append(thread)
            return thread

        user = self.client.user
        message = SimpleNamespace(
            id=next(_ids),
            guild=self.client.guild,
            author=SimpleNamespace(id=7, bot=False, display_name="alice"),
            content=f"<@{user.id}> {text}" if mention else text,
            mentions=[user] if mention else [],
            attachments=[],
            type=discord.MessageType.default,
            channel=channel,
            reference=None,
            create_thread=create_thread,
        )
        self.call(self.client.on_message(message))
        return created[0] if created else None

    def mention(self, text: str) -> FakeThread:
        """Mention the bot in the parent channel so it opens a new thread."""
        parent = SimpleNamespace(id=PARENT_ID, type=discord.ChannelType.text)
        thread = self.message(parent, text)
        assert thread is not None
        return thread


@contextmanager
def running_title(
    tmp_path: Path, *, start: bool = True, **kwargs: Any
) -> Generator[TitleHarness]:
    clock = Clock()
    client = TitleClient()
    opts: dict[str, Any] = {"clock": clock, "data_dir": tmp_path, **kwargs}
    adapter = DiscordAdapter(
        token="t",
        guild_ids=[GUILD_ID],
        client_factory=lambda: client,
        **opts,
    )
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        adapter.bind(router)
        h = TitleHarness(adapter, client, core, router, clock)
        if start:
            h.start()
        try:
            yield h
        finally:
            began = time.monotonic()
            adapter.stop()
            if h.worker is not None:
                h.worker.join(timeout=30)
                assert not h.worker.is_alive()
            assert time.monotonic() - began < 2


async def make_event() -> asyncio.Event:
    return asyncio.Event()


async def set_event(event: asyncio.Event) -> None:
    event.set()


__all__ = [
    "BELL",
    "GUILD_ID",
    "PARENT_ID",
    "TITLE_PROJECT",
    "Clock",
    "FakeThread",
    "TitleClient",
    "TitleGuild",
    "TitleHarness",
    "http_error",
    "make_event",
    "running_title",
    "set_event",
    "snowflake_at",
    "wait_until",
]


def rename_by_human(
    h: TitleHarness, thread: FakeThread, title: str | None, **kw: Any
) -> bool:
    found = h.core.find_thread_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def title_auto_of(tmp_path: Path, thread: FakeThread) -> int | None:
    found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return found.title_auto


def name_view(h: TitleHarness, thread: FakeThread) -> Any:
    return h.adapter.inspect_name(str(thread.id))


def short_port_timeout(monkeypatch: pytest.MonkeyPatch, timeout: float = 0.05) -> None:
    real = discord_mod.DiscordPort
    monkeypatch.setattr(
        discord_mod,
        "DiscordPort",
        lambda client, place_of, *, io_timeout=timeout: real(
            client, place_of, io_timeout=timeout
        ),
    )
