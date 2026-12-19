"""Unit tests for Discord and NameSync support seams."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import wait_until
from support.discord_harness import FakeClient, running
from support.discord_title_harness import BELL, running_title
from support.names_fakes import (
    FakeClock,
    FakePlatformPort,
    FakeSource,
    settle_names,
)

from agentkit.chat._discord_names import DiscordCodec
from agentkit.chat._names import EntryView, Limits, NameSync
from agentkit.chat.discord import DiscordAdapter


def test_name_sync_inspect_returns_read_only_entry_view(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock()
        source = FakeSource(titles={"k1": "Alpha"}, autos={"k1": 0})
        port = FakePlatformPort(clock)
        port.wire["k1"] = "Alpha"
        sync = NameSync(
            DiscordCodec(strip=True),
            source,
            limits=Limits(delay=30.0, unblock_delay=60.0, hold=0.0, pacer_rate=100.0),
            data_dir=tmp_path,
            clock=clock,
        )
        assert sync.inspect("k1") is None
        sync.start(port)
        try:
            sync.desire("k1", BELL)
            clock.now += 31.0
            sync.wake("k1")
            await settle_names(sync)
            view = sync.inspect("k1")
            assert isinstance(view, EntryView)
            assert view.badge == BELL
            assert not view.need_write
            assert len(view.slots) == 1
            assert view.park is None
            assert not view.adopting
            assert port.wire["k1"] == f"{BELL}Alpha"
        finally:
            await sync.stop()

    asyncio.run(run())


def test_discord_adapter_client_factory_injection_and_validation(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="client_factory"):
        DiscordAdapter(token="t", guild_ids=[1], client_factory=cast(Any, "bad"))

    injected = FakeClient()
    with running(tmp_path / "main", client=injected) as h:
        assert h.client is injected
        h.deliver(h.message("hello", mention=True))
        (thread,) = h.client.created
        h.core.post(h.project(), str(thread.id), "bot reply")
        wait_until(lambda: thread.texts == ["bot reply"])

    with running_title(tmp_path / "title", reconcile_status=True) as th:
        assert not hasattr(th.adapter, "names")
        t = th.thread("topic")
        th.status(t, "blocked")
        th.poke(t, after=31)
        assert t.name == f"{BELL}topic"
        view = th.adapter.inspect_name(str(t.id))
        assert (
            isinstance(view, EntryView) and view.badge == BELL and not view.need_write
        )
        assert str(t.id) in th.adapter.name_keys()
        assert not th.adapter.is_name_busy(str(t.id))
