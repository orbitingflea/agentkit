"""Fake Discord client, channels, messages, and running harness for tests."""

from __future__ import annotations

import asyncio
import itertools
import threading
from collections.abc import AsyncIterator, Collection, Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import discord

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat._discord_wire import DISCORD_EPOCH_MS
from agentkit.chat._taskboard import TaskItem
from agentkit.chat.discord import DiscordAdapter, RespondMode
from agentkit.chat.testing import TurnCallback
from support.chat import chat, wait_until

DEFAULT_PROJECT = "discord"
_ids = itertools.count(10_000)


class HTTPError(Exception):
    """Lightweight HTTP error stub with a `.status` attribute."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


def http_error(cls: type[discord.HTTPException], status: int, code: int) -> Any:
    """Build a `discord.HTTPException` subclass with `status` and API `code`."""
    response = SimpleNamespace(status=status, reason="error")
    return cls(response, {"code": code, "message": "error"})


class FakeUser:
    def __init__(self, name: str, *, bot: bool = False) -> None:
        self.id = next(_ids)
        self.display_name = name
        self.bot = bot


class FakeSent:
    def __init__(self, content: str | None, files: list[discord.File]) -> None:
        self.id = next(_ids)
        self.content = content
        self.files = files
        assert not any(upload.fp.closed for upload in files)

    @property
    def names(self) -> list[str]:
        return [upload.filename for upload in self.files]

    def is_system(self) -> bool:
        return False


class FakeGuild:
    def __init__(self, guild_id: int) -> None:
        self.id = guild_id
        self.filesize_limit: int | None = 8 * 1024 * 1024
        self.channels: list[FakeChannel] = []
        self.active: list[FakeChannel] = []

    async def active_threads(self) -> list[FakeChannel]:
        return list(self.active)


class FakeChannel:
    def __init__(
        self,
        client: FakeClient,
        *,
        name: str,
        guild: FakeGuild | None,
        kind: discord.ChannelType,
        channel_id: int | None = None,
        parent_id: int | None = None,
    ) -> None:
        self.id = next(_ids) if channel_id is None else channel_id
        self.name = name
        self.guild = guild
        self.type = kind
        self.parent_id = parent_id
        self.archived = False
        self.sent: list[FakeSent] = []
        self.pending_files: list[discord.File] = []
        self.send_kwargs: list[dict[str, Any]] = []
        self.send_errors: list[Exception | None] = []
        self.edits: list[tuple[int, str]] = []
        self.edit_errors: dict[int, Exception] = {}
        self.deletes: list[int] = []
        self.delete_errors: dict[int, Exception] = {}
        self.hang = False
        self.typings = 0
        self.typing_errors: list[Exception] = []
        self.messages: list[Any] = []
        self.history_calls: list[dict[str, Any]] = []
        self.history_errors: list[Exception] = []
        self.history_entered = threading.Event()
        self.history_gate: asyncio.Event | None = None
        client.channels[self.id] = self
        if guild is not None and parent_id is None:
            guild.channels.append(self)

    async def send(
        self,
        content: str | None = None,
        *,
        files: list[discord.File] | None = None,
        **kwargs: Any,
    ) -> FakeSent:
        self.pending_files = list(files or [])
        if self.send_errors:
            err = self.send_errors.pop(0)
            if err is not None:
                raise err
        if self.hang:
            await asyncio.Event().wait()
        message = FakeSent(content, files or [])
        self.sent.append(message)
        self.send_kwargs.append(kwargs)
        return message

    async def typing(self) -> None:
        self.typings += 1
        if self.typing_errors:
            raise self.typing_errors.pop(0)

    def get_partial_message(self, message_id: int) -> SimpleNamespace:
        async def edit(*, content: str) -> None:
            err = self.edit_errors.pop(message_id, None)
            if err is not None:
                raise err
            self.edits.append((message_id, content))

        async def delete() -> None:
            err = self.delete_errors.pop(message_id, None)
            if err is not None:
                raise err
            self.deletes.append(message_id)

        return SimpleNamespace(edit=edit, delete=delete)

    async def history(
        self,
        *,
        limit: int | None = 100,
        after: Any = None,
        before: Any = None,
        oldest_first: bool | None = None,
    ) -> AsyncIterator[Any]:
        after_id = None if after is None else after.id
        before_id = None if before is None else before.id
        call: dict[str, Any] = {
            "after": after_id,
            "oldest_first": oldest_first,
            "limit": limit,
        }
        if before_id is not None:
            call["before"] = before_id
        self.history_calls.append(call)
        self.history_entered.set()
        if self.history_gate is not None:
            await self.history_gate.wait()
        if self.history_errors:
            raise self.history_errors.pop(0)
        items = [
            msg
            for msg in self.messages
            if (after_id is None or msg.id > after_id)
            and (before_id is None or msg.id < before_id)
        ]
        items.sort(key=lambda msg: msg.id, reverse=not oldest_first)
        if limit is not None:
            items = items[:limit]
        for msg in items:
            yield msg

    @property
    def texts(self) -> list[str]:
        return [message.content or "" for message in self.sent]


class ParentChannel(FakeChannel):
    """Fake parent channel supporting `create_thread` for open-thread tests."""

    def __init__(
        self, h: Harness, kind: discord.ChannelType = discord.ChannelType.text
    ) -> None:
        super().__init__(h.client, name="ops", guild=h.guild, kind=kind)
        self.harness = h
        self.fail = False
        self.created: list[tuple[str, discord.ChannelType]] = []

    async def create_thread(
        self, *, name: str, type: discord.ChannelType
    ) -> FakeChannel:
        if self.fail:
            raise RuntimeError("discord down")
        self.created.append((name, type))
        h = self.harness
        return FakeChannel(
            h.client, name=name, guild=h.guild, kind=type, parent_id=self.id
        )


class FakeMessage:
    def __init__(
        self,
        client: FakeClient,
        channel: Any,
        author: FakeUser,
        content: str,
        *,
        mentions: list[FakeUser],
        attachments: list[SimpleNamespace],
        kind: discord.MessageType,
    ) -> None:
        self._client = client
        self.id = next(_ids)
        self.channel = channel
        self.guild = channel.guild
        self.author = author
        self.content = content
        self.mentions = mentions
        self.attachments = attachments
        self.type = kind
        self.reference: Any = None

    def is_system(self) -> bool:
        return self.type not in (discord.MessageType.default, discord.MessageType.reply)

    async def create_thread(self, *, name: str) -> FakeChannel:
        self._client.create_entered.set()
        if self._client.create_gate is not None:
            await self._client.create_gate.wait()
        thread = FakeChannel(
            self._client,
            name=name,
            guild=self.guild,
            kind=discord.ChannelType.public_thread,
            channel_id=self.id,
            parent_id=self.channel.id,
        )
        self._client.created.append(thread)
        return thread


class ClientLifecycle:
    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.started = threading.Event()
        self._closed: asyncio.Event | None = None

    async def __aenter__(self) -> Self:
        self._closed = asyncio.Event()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def start(self, token: str) -> None:
        assert self._closed is not None
        self.tokens.append(token)
        self.loop = asyncio.get_running_loop()
        self.started.set()
        await self._closed.wait()

    async def close(self) -> None:
        if self._closed is not None:
            self._closed.set()

    async def wait_until_ready(self) -> None:
        pass


class FakeClient(ClientLifecycle):
    def __init__(self) -> None:
        super().__init__()
        self.user = FakeUser("Bot", bot=True)
        self.channels: dict[int, FakeChannel] = {}
        self.guilds: list[FakeGuild] = []
        self.created: list[FakeChannel] = []
        self.create_entered = threading.Event()
        self.create_gate: asyncio.Event | None = None

    def get_partial_messageable(self, channel_id: int) -> FakeChannel:
        return self.channels[channel_id]

    def get_channel(self, channel_id: int) -> FakeChannel | None:
        return self.channels.get(channel_id)

    def get_guild(self, guild_id: int) -> FakeGuild | None:
        return next((guild for guild in self.guilds if guild.id == guild_id), None)

    async def fetch_channel(self, channel_id: int) -> FakeChannel:
        return self.channels[channel_id]


@dataclass
class Harness:
    client: FakeClient
    adapter: DiscordAdapter
    core: Core
    router: Router
    runtime: MockRuntime
    guild: FakeGuild
    channel: FakeChannel
    alice: FakeUser

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        assert self.client.loop is not None
        return self.client.loop

    def thread(
        self,
        name: str = "existing",
        *,
        kind: discord.ChannelType = discord.ChannelType.public_thread,
        channel_id: int | None = None,
    ) -> FakeChannel:
        return FakeChannel(
            self.client,
            name=name,
            guild=self.guild,
            kind=kind,
            channel_id=channel_id,
            parent_id=self.channel.id,
        )

    def project(self, channel: FakeChannel | None = None) -> str:
        channel = channel or self.channel
        assert channel.guild is not None
        parent = channel.id if channel.parent_id is None else channel.parent_id
        return f"{DEFAULT_PROJECT}-{channel.guild.id}-{parent}"

    def message(
        self,
        content: str = "",
        *,
        channel: Any = None,
        author: FakeUser | None = None,
        mention: bool = False,
        attachments: tuple[str, ...] = (),
        kind: discord.MessageType = discord.MessageType.default,
    ) -> FakeMessage:
        bot = self.client.user
        return FakeMessage(
            self.client,
            channel or self.channel,
            author or self.alice,
            f"<@{bot.id}> {content}" if mention else content,
            mentions=[bot] if mention else [],
            attachments=[SimpleNamespace(url=url) for url in attachments],
            kind=kind,
        )

    def fire(self, event: str, *args: Any) -> Future[None]:
        handler = getattr(self.client, f"on_{event}")
        return asyncio.run_coroutine_threadsafe(handler(*args), self.loop)

    def deliver(self, message: FakeMessage) -> None:
        self.fire("message", message).result(timeout=30)

    def drain(self) -> None:
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), self.loop).result(5)

    def update(self, thread: FakeChannel, **data: Any) -> Future[None]:
        assert thread.guild is not None
        payload = SimpleNamespace(
            thread_id=thread.id,
            thread_type=thread.type,
            guild_id=thread.guild.id,
            parent_id=thread.parent_id,
            data=data,
        )
        return self.fire("raw_thread_update", payload)

    def summaries(self, channel: FakeChannel | None = None) -> list[Any]:
        return self.core.list_threads(self.project(channel))

    def user_texts(self, thread: FakeChannel) -> list[str]:
        return [
            msg.text
            for msg in self.core.list_messages(self.project(thread), str(thread.id))
            if msg.role == "user"
        ]


def sf(ms: int, *, low: int = 0) -> int:
    """Build a synthetic Discord snowflake offset by `ms` milliseconds."""
    return (((1_770_000_000_000 - DISCORD_EPOCH_MS) + ms) << 22) | low


def tagged(h: Harness, *texts: str, user: FakeUser | None = None) -> list[str]:
    """Prefix each text with `[<name> <<@id>>] ` matching inbound formatting."""
    author = user or h.alice
    return [f"[{author.display_name} <@{author.id}>] {t}" for t in texts]


def make_task(task_id: str, **kw: Any) -> TaskItem:
    """Build a `TaskItem` with sensible defaults for taskboard tests."""
    return TaskItem(
        id=task_id,
        title=kw.pop("title", f"Task {task_id}"),
        state=kw.pop("state", "todo"),
        **kw,
    )


def walk_buttons(view: Any) -> list[discord.ui.Button[Any]]:
    """Collect all `discord.ui.Button` children from a Components V2 view."""
    return [
        item for item in view.walk_children() if isinstance(item, discord.ui.Button)
    ]


def walk_texts(view: Any) -> list[str]:
    """Collect all `TextDisplay.content` strings from a Components V2 view."""
    return [
        item.content
        for item in view.walk_children()
        if isinstance(item, discord.ui.TextDisplay)
    ]


@contextmanager
def running(
    data_dir: Path,
    *,
    client: FakeClient | None = None,
    guild_ids: Collection[int] = (1,),
    guilds: Sequence[FakeGuild] | None = None,
    allowed_user_ids: Collection[int] | None = None,
    respond: RespondMode = "all",
    channel_id: int | None = None,
    default_channel_id: int | None = None,
    on_turn: TurnCallback | None = None,
    send_timeout: float = 5.0,
    taskboard: Any = None,
) -> Generator[Harness]:
    """Run a `DiscordAdapter` backed by `FakeClient` via `client_factory`."""
    active_client = client or FakeClient()
    runtime = MockRuntime(on_turn)
    adapter = DiscordAdapter(
        token="discord-secret",
        guild_ids=guild_ids,
        allowed_user_ids=allowed_user_ids,
        respond=respond,
        default_channel_id=default_channel_id,
        send_timeout=send_timeout,
        taskboard=taskboard,
        client_factory=lambda: active_client,
    )
    if guilds is not None:
        active_client.guilds.extend(guilds)
        guild = guilds[0]
    else:
        guild = FakeGuild(1)
        active_client.guilds.append(guild)
    channel = FakeChannel(
        active_client,
        name="general",
        guild=guild,
        kind=discord.ChannelType.text,
        channel_id=channel_id,
    )
    with chat(data_dir, adapter, runtime) as (core, router):
        adapter.bind(router)
        worker = threading.Thread(target=adapter.run, daemon=True)
        worker.start()
        assert active_client.started.wait(timeout=30)
        try:
            yield Harness(
                active_client,
                adapter,
                core,
                router,
                runtime,
                guild,
                channel,
                FakeUser("alice"),
            )
        finally:
            adapter.stop()
            worker.join(timeout=30)
            assert not worker.is_alive()


__all__ = [
    "DEFAULT_PROJECT",
    "FakeChannel",
    "FakeClient",
    "FakeGuild",
    "FakeMessage",
    "FakeSent",
    "FakeUser",
    "HTTPError",
    "Harness",
    "ParentChannel",
    "http_error",
    "make_task",
    "running",
    "sf",
    "tagged",
    "wait_until",
    "walk_buttons",
    "walk_texts",
]


def gate_active(
    h: Harness, snapshot: bool = False
) -> tuple[threading.Event, asyncio.Event]:
    entered, gate = threading.Event(), asyncio.Event()

    async def slow_active() -> list[FakeChannel]:
        snap = list(h.guild.active) if snapshot else []
        entered.set()
        await gate.wait()
        return snap

    h.guild.active_threads = slow_active
    return entered, gate
