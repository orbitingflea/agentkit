"""Tests for `DiscordAdapter.create_thread` and its inbound-event gate."""

from __future__ import annotations

from pathlib import Path

import discord
import pytest
from support.discord_harness import (
    FakeChannel,
    FakeGuild,
    ParentChannel,
    running,
    wait_until,
)


def test_open_thread_in_text_channel_routes_unmentioned_replies(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        parent = ParentChannel(h)
        h.deliver(h.message("older", mention=True, channel=parent))
        (older,) = h.client.created
        h.adapter.bind(h.router)  # drop cached keys, as after a restart

        summary = h.router.open_thread(h.project(parent), "  Next\n step ", "Kickoff")

        assert parent.created == [("Next step", discord.ChannelType.public_thread)]
        thread = h.client.channels[int(summary.key)]
        assert (summary.title, thread.texts) == ("Next step", ["Kickoff"])
        h.deliver(h.message("sure", channel=thread))
        h.deliver(h.message("still here", channel=older))
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [f"{tag} sure"]
        assert h.user_texts(older) == [f"{tag} older", f"{tag} still here"]


def test_open_thread_in_news_channel_uses_news_threads(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        news = ParentChannel(h, discord.ChannelType.news)
        h.router.open_thread(h.project(news), "Update", "Posted")
        assert news.created == [("Update", discord.ChannelType.news_thread)]


def test_create_thread_rejects_bad_places_and_releases_gate(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        voice = FakeChannel(
            h.client, name="voice", guild=h.guild, kind=discord.ChannelType.voice
        )
        parent = ParentChannel(h)
        h.deliver(h.message("existing", mention=True, channel=parent))
        (existing,) = h.client.created
        parent.fail = True
        with pytest.raises(ValueError, match="not in an allowed guild"):
            h.router.open_thread(f"discord-2-{parent.id}", "T", "x")
        with pytest.raises(ValueError, match="cannot hold new threads"):
            h.router.open_thread(h.project(voice), "T", "x")
        with pytest.raises(RuntimeError, match="discord down"):
            h.router.open_thread(h.project(parent), "T", "x")
        with pytest.raises(ValueError, match="title must be non-empty"):
            h.adapter.create_thread(h.project(parent), " ").__enter__()
        assert len(h.summaries(parent)) == 1 and h.summaries(voice) == []
        # A leaked creation gate on `parent` would block thread events under `parent`.
        h.deliver(h.message("after failed create", channel=existing))
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(existing) == [
            f"{tag} existing",
            f"{tag} after failed create",
        ]
        existing.name = "Renamed"
        h.update(existing, name="Renamed").result(timeout=5)
        wait_until(lambda: [s.title for s in h.summaries(parent)] == ["Renamed"])


def test_create_gate_holds_inbound_events_but_not_sends(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        parent = ParentChannel(h)
        project = h.project(parent)
        with h.adapter.create_thread(project, "Gate") as key:
            thread = h.client.channels[int(key)]
            early = h.fire("message", h.message("early", channel=thread))
            thread.name = "Renamed"
            renamed = h.update(thread, name="Renamed")
            h.drain()
            assert not early.done() and not renamed.done()
            assert h.adapter.send(project, key, "opener")
            h.router.bind_thread(project, key, "ext-1", title="Gate")
            h.drain()
            assert not early.done()
        early.result(timeout=5)
        renamed.result(timeout=5)
        assert h.user_texts(thread) == [f"[alice <@{h.alice.id}>] early"]
        wait_until(lambda: [s.title for s in h.summaries(parent)] == ["Renamed"])
        assert thread.texts == ["opener"]


def test_resolve_channel_project_checks_guild_and_channel_type(
    tmp_path: Path,
) -> None:
    with running(tmp_path, channel_id=555, default_channel_id=555) as h:
        news = ParentChannel(h, discord.ChannelType.news)
        assert h.adapter.resolve_channel_project() == h.project()
        assert h.adapter.resolve_channel_project(news.id) == h.project(news)
        assert h.adapter.resolve_channel_project(str(news.id)) == h.project(news)
        assert h.adapter.resolve_channel_project(h.project(news)) == h.project(news)
        with pytest.raises(ValueError, match="not in an allowed guild"):
            h.adapter.resolve_channel_project(f"discord-2-{news.id}")
        forum = FakeChannel(
            h.client, name="f", guild=h.guild, kind=discord.ChannelType.forum
        )
        for channel in (h.thread(), forum):
            with pytest.raises(ValueError, match="cannot hold new threads"):
                h.adapter.resolve_channel_project(channel.id)
        foreign = FakeChannel(
            h.client, name="x", guild=FakeGuild(2), kind=discord.ChannelType.text
        )
        dm = FakeChannel(
            h.client, name="dm", guild=None, kind=discord.ChannelType.private
        )
        for channel in (foreign, dm):
            with pytest.raises(ValueError, match="not in an allowed guild"):
                h.adapter.resolve_channel_project(channel.id)
        for bad in (0, -1, True):
            with pytest.raises(ValueError, match="positive integer"):
                h.adapter.resolve_channel_project(bad)
    with (
        running(tmp_path / "plain") as h,
        pytest.raises(ValueError, match="no default_channel_id"),
    ):
        h.adapter.resolve_channel_project()
