"""Tests for Discord cross-channel listing and excluded-guild isolation."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import discord
import pytest
from support.discord_harness import FakeChannel, FakeClient, FakeGuild, running

from agentkit.chat import Channel, Thread
from agentkit.chat._store import ThreadStore


class _ReadyClient(FakeClient):
    ready = True

    def is_ready(self) -> bool:
        return self.ready


def _from_worker(call: Any) -> Any:
    out: list[Any] = []
    worker = threading.Thread(target=lambda: out.append(call()))
    worker.start()
    worker.join(timeout=5)
    return out[0]


def test_discord_list_channels_labels_allowed_parent_channels(tmp_path: Path) -> None:
    client = _ReadyClient()
    store = ThreadStore(tmp_path)
    store.save(
        "discord-2-99",
        Thread("x1", "k-x1", "k-x1", "", "open", title_shown=("k-x1",)),
    )
    store.append_message("discord-2-99", "x1", "user", "other guild")
    with running(tmp_path, client=client) as h:
        news = FakeChannel(
            client, name="news", guild=h.guild, kind=discord.ChannelType.news
        )
        FakeChannel(client, name="voice", guild=h.guild, kind=discord.ChannelType.voice)
        other = FakeGuild(2)
        client.guilds.append(other)
        FakeChannel(client, name="far", guild=other, kind=discord.ChannelType.text)
        expected = sorted(
            [
                Channel(h.project(), f"#{h.channel.name}"),
                Channel(h.project(news), "#news"),
            ],
            key=lambda item: item.id,
        )
        assert _from_worker(h.adapter.list_channels) == expected
        # Excluded guilds stay hidden even when their threads are on disk.
        assert _from_worker(h.core.list_channels) == expected
        assert h.core.list_all_threads() == []
        assert _from_worker(h.core.format_thread_list) == "\n".join(
            f"{item.label} ({item.id})" for item in expected
        )
        for call in (h.core.resolve_thread, h.core.read_thread):
            with pytest.raises(ValueError, match="Unknown thread: 'x1'"):
                call("x1")
        with pytest.raises(ValueError, match="Unknown thread 'x1' in channel"):
            h.core.resolve_thread("x1", channel="discord-2-99")
        client.ready = False
        assert _from_worker(h.adapter.list_channels) == []
    assert h.adapter.list_channels() == []
