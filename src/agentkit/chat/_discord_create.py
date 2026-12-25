"""Discord thread creation gate (`ThreadCreator`) and channel lookup helpers (Spec B1)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from agentkit.chat._discord_directory import ThreadIndex
from agentkit.chat._discord_events import MessageEvent
from agentkit.chat._discord_names import Place, type_value
from agentkit.chat._discord_settings import DiscordSettings
from agentkit.chat._discord_wire import PARENT_CHANNEL_TYPES, thread_title
from agentkit.chat._names import NameSync
from agentkit.chat._router import Ingested
from agentkit.chat._types import Channel

if TYPE_CHECKING:
    from agentkit.chat._core import Core

_NO_THREADS_MSG = (
    "Discord channel cannot hold new threads "
    "(only text and announcement channels are supported): "
)


class ThreadCreator:
    """Sole owner of per-parent `creating` gates, B1 creation paths, and channel lookups."""

    __slots__ = ("_creating", "_epoch", "_index", "_mark", "_names", "_settings")

    def __init__(
        self,
        settings: DiscordSettings,
        index: ThreadIndex,
        names: NameSync,
        get_epoch: Callable[[], int],
        mark_created: Callable[[int, int, float], None],
    ) -> None:
        self._settings, self._index, self._names = settings, index, names
        self._epoch, self._mark = get_epoch, mark_created
        self._creating: dict[int, set[asyncio.Event]] = {}

    def clear(self) -> None:
        for gates in self._creating.values():
            for gate in gates:
                gate.set()
        self._creating.clear()

    def is_creating(self, parent_id: int) -> bool:
        return parent_id in self._creating

    def add_gate(self, parent_id: int, gate: asyncio.Event) -> None:
        self._creating.setdefault(parent_id, set()).add(gate)

    def release_gate(self, parent_id: int, gate: asyncio.Event) -> None:
        if (gates := self._creating.get(parent_id)) is not None:
            gates.discard(gate)
            if not gates:
                self._creating.pop(parent_id, None)
        gate.set()

    async def await_creations(self, parent_id: int) -> None:
        while gates := self._creating.get(parent_id):
            await next(iter(gates)).wait()

    def _register(
        self, project: str, place: Place, thread: Any, epoch: int, mono: float
    ) -> str:
        key = str(thread.id)
        self._index.add_known_key(project, key)
        self._index.remember_place(key, place)
        self._names.created(key, thread.name)
        self._mark(thread.id, epoch, mono)
        return key

    async def create_thread(
        self,
        client: Any,
        project: str,
        place: Place,
        name: str,
        gate: asyncio.Event,
        expired: threading.Event | None = None,
    ) -> str:
        def _check_active() -> None:
            if gate.is_set() or (expired is not None and expired.is_set()):
                raise RuntimeError("Discord thread creation was cancelled")

        _check_active()
        gid, pid = place
        self.add_gate(pid, gate)
        if (core := self._index.core) is None:
            raise RuntimeError("Discord adapter is not bound to a Core")
        await client.wait_until_ready()
        _check_active()
        parent = client.get_channel(pid) or await client.fetch_channel(pid)
        _check_active()
        kind = type_value(getattr(parent, "type", None))
        if (
            getattr(getattr(parent, "guild", None), "id", None) != gid
            or kind not in PARENT_CHANNEL_TYPES
        ):
            raise ValueError(f"{_NO_THREADS_MSG}{project!r}")
        import discord

        ep = self._epoch()
        ct = discord.ChannelType
        thread = await parent.create_thread(
            name=name, type=ct.news_thread if kind == 5 else ct.public_thread
        )
        _check_active()
        await self._index.ensure_project_loaded(core, project)
        _check_active()
        return self._register(project, place, thread, ep, time.monotonic())

    async def handle_starter(
        self,
        core: Core,
        ev: MessageEvent,
        ingest: Callable[..., Awaitable[Ingested | None]],
    ) -> tuple[Any, Ingested | None]:
        pid = ev.channel_id
        place = (ev.parsed.guild_id, pid)
        project, gate = self._index.channel_project(*place), asyncio.Event()
        self.add_gate(pid, gate)
        ch: Any = None
        ing: Ingested | None = None
        try:
            await self._index.ensure_project_loaded(core, project)
            ch = await ev.message.create_thread(
                name=thread_title(ev.parsed.clean, fallback=ev.parsed.author_name)
            )
            fields = {k: v for k, v in ev.parsed.fields.items() if k != "ext_id"}
            ing = await ingest(
                ch,
                project,
                ch.id,
                ch.name,
                ev.parsed.body,
                fields,
                adoption_floor=ch.id,
            )
            if ing is not None:
                mono = max(ev.received_mono, time.monotonic())
                self._register(project, place, ch, ev.epoch, mono)
        finally:
            self.release_gate(pid, gate)
        return ch, ing

    async def resolve_channel(self, client: Any, channel_id: int) -> str:
        await client.wait_until_ready()
        ch = client.get_channel(channel_id) or await client.fetch_channel(channel_id)
        gid = getattr(getattr(ch, "guild", None), "id", None)
        if not isinstance(gid, int) or gid not in self._settings.guild_ids:
            raise ValueError(
                f"Discord channel is not in an allowed guild: {channel_id}"
            )
        if type_value(getattr(ch, "type", None)) not in PARENT_CHANNEL_TYPES:
            raise ValueError(f"{_NO_THREADS_MSG}{channel_id}")
        return self._index.channel_project(gid, channel_id)

    async def list_channels(self, client: Any) -> list[Channel]:
        if not client.is_ready():
            return []
        return sorted(
            (
                Channel(self._index.channel_project(g.id, ch.id), f"#{ch.name}")
                for g in client.guilds
                if g.id in self._settings.guild_ids
                for ch in g.channels
                if type_value(getattr(ch, "type", None)) in PARENT_CHANNEL_TYPES
            ),
            key=lambda item: item.id,
        )
