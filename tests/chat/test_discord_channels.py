"""Tests for Discord guild/user/channel boundaries, thread lifecycle, and config."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import discord
import pytest
from support.chat import is_msg_id
from support.discord_harness import (
    DEFAULT_PROJECT,
    FakeChannel,
    FakeClient,
    FakeGuild,
    FakeUser,
    running,
    wait_until,
)

from agentkit.chat import Channel, Thread
from agentkit.chat._store import ThreadStore
from agentkit.chat.discord import DiscordAdapter


def test_guild_allowlist_is_enforced(tmp_path: Path) -> None:
    with running(tmp_path, guild_ids=[1]) as h:
        other = FakeChannel(
            h.client,
            name="other",
            guild=FakeGuild(2),
            kind=discord.ChannelType.text,
        )
        h.deliver(h.message("elsewhere", mention=True, channel=other))
        assert h.client.created == []
        h.deliver(h.message("here", mention=True))
        assert len(h.client.created) == 1


def test_user_allowlist_is_enforced(tmp_path: Path) -> None:
    bob = FakeUser("bob")
    with running(tmp_path, allowed_user_ids=[bob.id]) as h:
        h.deliver(h.message("from alice", mention=True))
        assert h.client.created == []
        h.deliver(h.message("from bob", mention=True, author=bob))
        (thread,) = h.client.created
        h.deliver(h.message("alice again", channel=thread))
        h.deliver(h.message("bob again", channel=thread, author=bob))
        tag = f"[bob <@{bob.id}>]"
        assert h.user_texts(thread) == [f"{tag} from bob", f"{tag} bob again"]


def test_threads_are_stored_per_channel_and_guild(tmp_path: Path) -> None:
    with running(tmp_path, guild_ids=[1, 2]) as h:
        same_guild = FakeChannel(
            h.client, name="random", guild=h.guild, kind=discord.ChannelType.text
        )
        other_guild = FakeChannel(
            h.client, name="general", guild=FakeGuild(2), kind=discord.ChannelType.text
        )
        channels = (h.channel, same_guild, other_guild, h.channel)
        for channel in channels:
            h.deliver(h.message(f"in {channel.id}", mention=True, channel=channel))
        first, second, third, sibling = h.client.created
        assert len({h.project(thread) for thread in (first, second, third)}) == 3
        assert h.project(third) == f"{DEFAULT_PROJECT}-2-{other_guild.id}"
        prompts = [text for _, text, _ in h.runtime.calls]
        tag = f"[alice <@{h.alice.id}>]"
        first_ids = [
            h.core.list_messages(h.project(t), str(t.id))[0].id
            for t in (first, second, third, sibling)
        ]
        assert all(is_msg_id(mid, 1) for mid in first_ids)
        assert prompts[:3] == [
            f"[{mid}] {tag} in {c.id}" for mid, c in zip(first_ids[:3], channels[:3])
        ]
        assert prompts[3] == (
            "Other open threads in this project:\n"
            f"- [{first.id}] in {h.channel.id}\n\n"
            f"[{first_ids[3]}] {tag} in {h.channel.id}"
        )
        # Reads cross channels and guilds; the first turn lists only this channel.
        for thread in (second, third):
            assert h.core.read(
                h.project(thread), str(thread.id), target_key=str(first.id)
            ).endswith(f"user: {tag} in {h.channel.id}")
        assert h.core.read(
            h.project(sibling), str(sibling.id), target_key=str(first.id)
        ).endswith(f"user: {tag} in {h.channel.id}")


def test_private_threads_are_ignored(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        private = h.thread("secret", kind=discord.ChannelType.private_thread)
        h.deliver(h.message("private help", mention=True, channel=private))
        h.deliver(h.message("more", channel=private))
        h.update(private, name="renamed", thread_metadata={"archived": True}).result(5)
        assert h.client.created == []
        assert h.summaries() == []
        assert h.runtime.calls == []


@pytest.mark.parametrize(
    "kind", [discord.ChannelType.voice, discord.ChannelType.stage_voice]
)
def test_voice_and_stage_channel_mentions_are_ignored(
    tmp_path: Path, kind: discord.ChannelType
) -> None:
    with running(tmp_path) as h:
        voice = FakeChannel(h.client, name="lounge", guild=h.guild, kind=kind)
        h.deliver(h.message("hello", mention=True, channel=voice))
        assert h.client.created == []
        assert h.runtime.calls == []


@pytest.mark.parametrize("bad_project", [".", "..", "team/backend", "a\\b", "bad\x00p"])
def test_adapter_rejects_invalid_project_prefix(bad_project: str) -> None:
    with pytest.raises(ValueError, match="Invalid project"):
        DiscordAdapter(token="t", guild_ids=[1], project=bad_project)


def test_raw_thread_rename_and_archive_update_core(tmp_path: Path) -> None:
    with running(tmp_path, guild_ids=[1, 2]) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        archived = {"archived": True}
        h.update(h.thread("stranger"), name="b", thread_metadata=archived).result(5)
        elsewhere = FakeChannel(
            h.client,
            name="topic",
            guild=FakeGuild(3),
            kind=discord.ChannelType.public_thread,
            channel_id=thread.id,
            parent_id=h.channel.id,
        )
        h.update(elsewhere, name="b", thread_metadata=archived).result(5)
        h.client.channels[thread.id] = thread
        thread.name = "renamed"
        h.update(thread, name="renamed", thread_metadata={"archived": False}).result(5)
        wait_until(lambda: h.summaries()[0].title == "renamed")
        (summary,) = h.summaries()
        assert (summary.key, summary.title, summary.status) == (
            str(thread.id),
            "renamed",
            "open",
        )
        h.update(thread, name="renamed", thread_metadata=archived).result(5)
        assert h.summaries()[0].status == "done"
        h.deliver(h.message("back again", channel=thread))
        assert h.summaries()[0].status == "open"


def test_archive_waits_for_in_flight_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, queued, closed = threading.Event(), threading.Event(), threading.Event()

    def on_turn(session_id: str, text: str, env: Mapping[str, str]) -> None:
        if "follow 1" in text:
            entered.set()
            assert queued.wait(timeout=5)
            # An archive that skipped the thread lock would close the thread now,
            # and the queued "follow 2" would then reopen it.
            closed.wait(timeout=0.5)

    with running(tmp_path, on_turn=on_turn) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        real_close = h.core.on_close

        def spy_close(project: str, key: str) -> bool:
            result = real_close(project, key)
            closed.set()
            return result

        monkeypatch.setattr(h.core, "on_close", spy_close)
        first = h.fire("message", h.message("follow 1", channel=thread))
        assert entered.wait(timeout=5)
        second = h.fire("message", h.message("follow 2", channel=thread))
        archive = h.update(thread, name="start", thread_metadata={"archived": True})
        h.drain()
        queued.set()
        for future in (first, second, archive):
            future.result(timeout=5)
        assert len(h.user_texts(thread)) == 3
        assert h.summaries()[0].status == "done"


def test_ready_closes_threads_archived_while_offline(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("gone", mention=True))
        h.deliver(h.message("alive", mention=True))
        gone, alive = h.client.created
        channel_id = h.channel.id
        alive_text = f"[alice <@{h.alice.id}>] alive"
    with running(tmp_path, client=FakeClient(), channel_id=channel_id) as h:
        live = h.thread("alive", channel_id=alive.id)
        h.guild.active = [live]
        h.fire("ready").result(timeout=5)
        status = {summary.key: summary.status for summary in h.summaries()}
        assert status == {str(gone.id): "done", str(alive.id): "open"}
        h.deliver(h.message("still here", channel=live))
        assert h.user_texts(live) == [alive_text, f"[alice <@{h.alice.id}>] still here"]


def test_ready_logs_reconcile_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail() -> list[FakeChannel]:
        raise RuntimeError("rest down")

    with running(tmp_path) as h:
        h.guild.active_threads = fail
        with caplog.at_level(logging.ERROR, logger="agentkit.chat.discord"):
            h.fire("ready").result(timeout=5)
        assert any("reconcile" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"token": ""}, ValueError),
        ({"token": 1}, TypeError),
        ({"project": ""}, ValueError),
        ({"send_timeout": 0}, ValueError),
        ({"send_timeout": True}, ValueError),
        ({"send_timeout": float("inf")}, ValueError),
        ({"guild_ids": None}, ValueError),
        ({"guild_ids": []}, ValueError),
        ({"guild_ids": "1"}, ValueError),
        ({"guild_ids": [0]}, ValueError),
        ({"guild_ids": [True]}, ValueError),
        ({"guild_ids": ["1"]}, ValueError),
        ({"allowed_user_ids": []}, ValueError),
        ({"allowed_user_ids": [-1]}, ValueError),
        ({"default_channel_id": 0}, ValueError),
        ({"default_channel_id": True}, ValueError),
        ({"default_channel_id": "5"}, ValueError),
        ({"taskboard": {"command": ["cmd"]}}, TypeError),
    ],
)
def test_adapter_rejects_invalid_config(
    kwargs: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        params: dict[str, Any] = {"token": "t", "guild_ids": [1], **kwargs}
        DiscordAdapter(**params)


def test_real_client_enables_message_content_and_blocks_mass_mentions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[discord.Client] = []
    real_client = discord.Client

    class SpyClient(real_client):
        async def __aenter__(self) -> Self:
            created.append(self)
            return self

        async def __aexit__(
            self, exc_type: object, exc_value: object, traceback: object
        ) -> None:
            _ = (exc_type, exc_value, traceback)

        async def start(self, token: str, **kwargs: Any) -> None:
            _ = (token, kwargs)

    monkeypatch.setattr(discord, "Client", SpyClient)
    DiscordAdapter(token="t", guild_ids=[1]).run()
    (client,) = created
    assert isinstance(client, real_client)
    assert client.intents.message_content
    assert client.intents.guild_messages
    assert client.allowed_mentions is not None
    assert not client.allowed_mentions.everyone
    assert not client.allowed_mentions.roles
    assert client.allowed_mentions.users


@pytest.mark.parametrize(
    "project", ["discord-2-5", "discord-1", "discord", "other-1-5", "discord-1-5-6"]
)
def test_send_and_edit_reject_projects_outside_allowed_guilds(project: str) -> None:
    adapter = DiscordAdapter(token="t", guild_ids=[1])
    with pytest.raises(ValueError, match="not in an allowed guild"):
        adapter.send(project, "123", "hi")
    with pytest.raises(ValueError, match="not in an allowed guild"):
        adapter.edit(project, "123", "456", "hi")
    with pytest.raises(ValueError, match="not in an allowed guild"):
        adapter.delete(project, "123", "456")


def test_send_and_edit_fail_when_not_running(tmp_path: Path) -> None:
    adapter = DiscordAdapter(token="t", guild_ids=[1])
    with pytest.raises(RuntimeError, match="not running"):
        adapter.send("discord-1-5", "123", "hi")
    with running(tmp_path) as h:
        pass
    with pytest.raises(RuntimeError, match="not running"):
        h.adapter.edit(h.project(), "123", "456", "hi")
    with pytest.raises(RuntimeError, match="not running"):
        h.adapter.delete(h.project(), "123", "456")


def test_discord_list_channels_labels_allowed_parent_channels(tmp_path: Path) -> None:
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
        assert _from_worker(h.core.list_channels) == expected
        assert h.core.list_all_threads() == []
        for call in (h.core.resolve_thread, h.core.read_thread):
            with pytest.raises(ValueError, match="Unknown thread: 'x1'"):
                call("x1")
        with pytest.raises(ValueError, match="Unknown thread 'x1' in channel"):
            h.core.resolve_thread("x1", channel="discord-2-99")
        client.ready = False
        assert _from_worker(h.adapter.list_channels) == []
    assert h.adapter.list_channels() == []
