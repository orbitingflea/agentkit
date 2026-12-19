"""Tests for Discord inbound formatting, mention routing, follow-ups, and replies."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest
from support.discord_harness import (
    DEFAULT_PROJECT,
    FakeChannel,
    FakeClient,
    FakeUser,
    running,
)

from agentkit.chat._discord_wire import format_inbound, strip_bot_mention, thread_title
from agentkit.chat.discord import DiscordAdapter


def test_strip_bot_mention() -> None:
    assert strip_bot_mention("<@42> hi <@!42> there ", 42) == "hi  there"
    assert strip_bot_mention("<@420> hi", 42) == "<@420> hi"
    assert strip_bot_mention("  <@42>  ", 42) == ""


def test_thread_title() -> None:
    assert thread_title("  hello\n\n  world\t!  ") == "hello world !"
    assert thread_title("x" * 150) == "x" * 100
    assert thread_title("x" * 99 + " y") == "x" * 99
    assert thread_title(" \n ", fallback="  alice\nsmith ") == "alice smith"
    assert thread_title("", fallback=" ") == "chat"
    assert thread_title("") == "chat"


def test_format_inbound() -> None:
    assert format_inbound("alice", "hi") == "[alice] hi"
    assert format_inbound("", "hi") == "hi"
    assert format_inbound("alice", "", ()) == ""
    assert format_inbound("alice", "see", ["https://x/a.png", "https://x/b"]) == (
        "[alice] see\n[attachment] https://x/a.png\n[attachment] https://x/b"
    )
    assert format_inbound("alice", "", ["https://x/a.png"]) == (
        "[alice] [attachment] https://x/a.png"
    )


def test_format_inbound_tags_author_id() -> None:
    assert format_inbound("alice", "hi", author_id=7) == "[alice <@7>] hi"
    assert format_inbound("", "hi", author_id=7) == "[<@7>] hi"
    assert format_inbound("alice", "hi", author_id=None) == "[alice] hi"
    assert format_inbound("alice", "", author_id=7) == ""
    assert format_inbound("", "", ["https://x/a.png"], author_id=7) == (
        "[<@7>] [attachment] https://x/a.png"
    )


def test_mention_in_channel_creates_thread_and_reaches_core(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        starter = h.message("  hello\n  there ", mention=True)
        h.deliver(starter)
        (thread,) = h.client.created
        assert (thread.id, thread.name) == (starter.id, "hello there")
        assert h.project() == f"{DEFAULT_PROJECT}-1-{h.channel.id}"
        assert h.user_texts(thread) == [f"[alice <@{h.alice.id}>] hello\n  there"]
        (summary,) = h.summaries()
        assert (summary.key, summary.title) == (str(thread.id), "hello there")
        assert h.client.tokens == ["discord-secret"]


def test_unaddressed_and_non_user_messages_are_ignored(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        dm = FakeChannel(
            h.client, name="dm", guild=None, kind=discord.ChannelType.private
        )
        h.deliver(h.message("no mention"))
        h.deliver(h.message("from a bot", mention=True, author=FakeUser("b", bot=True)))
        h.deliver(h.message("pin", mention=True, kind=discord.MessageType.pins_add))
        h.deliver(h.message("in a dm", mention=True, channel=dm))
        h.deliver(h.message("", mention=True))
        h.deliver(h.message("chatter", channel=h.thread()))
        assert h.client.created == []
        assert h.summaries() == []
        assert h.runtime.calls == []


def test_reply_and_attachment_only_mentions_are_routed(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(
            h.message("", mention=True, attachments=("https://cdn.example/a.png",))
        )
        h.deliver(h.message("a reply", mention=True, kind=discord.MessageType.reply))
        first, second = h.client.created
        assert first.name == "alice"
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(first) == [f"{tag} [attachment] https://cdn.example/a.png"]
        assert h.user_texts(second) == [f"{tag} a reply"]


def test_cold_cache_adopting_mention_and_followup_stay_ordered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        thread = h.thread("existing")
        entered = threading.Event()
        release = threading.Event()
        real_list = h.core.list_threads

        def slow_list(project: str) -> Any:
            if not entered.is_set():
                entered.set()
                assert release.wait(timeout=3.0)
            return real_list(project)

        monkeypatch.setattr(h.core, "list_threads", slow_list)
        f1 = h.fire("message", h.message("adopt", mention=True, channel=thread))
        assert entered.wait(timeout=2.0)
        f2 = h.fire("message", h.message("follow-up", channel=thread))
        release.set()
        f1.result(timeout=5)
        f2.result(timeout=5)
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [f"{tag} adopt", f"{tag} follow-up"]


def test_follow_ups_route_without_mention_in_arrival_order(tmp_path: Path) -> None:
    gate = threading.Event()

    def on_turn(session_id: str, text: str, env: Mapping[str, str]) -> None:
        if "follow 0" in text:
            assert gate.wait(timeout=5)

    with running(tmp_path, on_turn=on_turn) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        futures = [
            h.fire("message", h.message(f"follow {i}", channel=thread))
            for i in range(8)
        ]
        h.drain()
        gate.set()
        for future in futures:
            future.result(timeout=5)
        tag = f"[alice <@{h.alice.id}>]"
        expected = [f"{tag} start", *(f"{tag} follow {i}" for i in range(8))]
        assert h.user_texts(thread) == expected
        assert len(h.runtime.started) == 1


def test_follow_up_during_thread_creation_routes_after_starter(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.client.create_gate = gate = asyncio.Event()
        starter = h.message("start", mention=True)
        created = h.fire("message", starter)
        assert h.client.create_entered.wait(timeout=5)
        # Gateway delivers the new thread's first follow-up before the REST reply.
        thread = h.thread("start", channel_id=starter.id)
        follow = h.fire("message", h.message("follow", channel=thread))
        h.drain()
        h.loop.call_soon_threadsafe(gate.set)
        created.result(timeout=5)
        follow.result(timeout=5)
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [f"{tag} start", f"{tag} follow"]


def test_follow_up_after_restart_routes_uncached_threads_known_on_disk(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("first", mention=True))
        (old_thread,) = h.client.created
        channel_id = h.channel.id
        first = f"[alice <@{h.alice.id}>] first"
    restarted = FakeClient()
    with running(tmp_path, client=restarted, channel_id=channel_id) as h:
        thread = h.thread(old_thread.name, channel_id=old_thread.id)
        partial = SimpleNamespace(id=thread.id, type=None, guild=h.guild)
        h.deliver(h.message("second", channel=partial))
        assert h.user_texts(thread) == [first, f"[alice <@{h.alice.id}>] second"]
        assert h.runtime.started == []
        assert len(h.runtime.calls) == 1


def test_mention_adopts_existing_thread(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        thread = h.thread("design chat")
        h.deliver(h.message("ignored", channel=thread))
        h.deliver(h.message("please help", mention=True, channel=thread))
        h.deliver(h.message("more detail", channel=thread))
        assert h.client.created == []
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [f"{tag} please help", f"{tag} more detail"]
        (summary,) = h.summaries()
        assert summary.title == "design chat"


def test_runtime_failure_logs_and_posts_notice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def on_turn(session_id: str, text: str, env: Mapping[str, str]) -> None:
        if "explode" in text:
            raise RuntimeError("runtime down")

    with running(tmp_path, on_turn=on_turn) as h:
        with caplog.at_level(logging.ERROR, logger="agentkit.chat.discord"):
            h.deliver(h.message("explode", mention=True))
        (thread,) = h.client.created
        assert thread.texts == ["Failed to dispatch message to runtime."]
        assert any(
            record.exc_info and "runtime down" in str(record.exc_info[1])
            for record in caplog.records
        )
        h.deliver(h.message("still alive", channel=thread))
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [f"{tag} explode", f"{tag} still alive"]


def test_inbound_replies_reach_runtime_with_reply_tags(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        assert DiscordAdapter.supports_reply is True
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        lines = "".join(f"line {i}\n" for i in range(600))
        h.core.post(project, key, lines, author_id="sess-1")
        second_chunk = thread.sent[1].id
        bob = FakeUser("bob")
        cases: list[tuple[int, Any, discord.MessageType]] = [
            (second_chunk, None, discord.MessageType.reply),
            (
                1,
                SimpleNamespace(author=bob, content=" old\n text ", attachments=[]),
                discord.MessageType.reply,
            ),
            (
                2,
                SimpleNamespace(author=bob, content="", attachments=[object()]),
                discord.MessageType.reply,
            ),
            (3, SimpleNamespace(id=3, channel_id=4), discord.MessageType.reply),
            (5, None, discord.MessageType.default),
        ]
        for index, (ref_id, resolved, kind) in enumerate(cases):
            message = h.message(f"r{index}", channel=thread, kind=kind)
            message.reference = SimpleNamespace(message_id=ref_id, resolved=resolved)
            h.deliver(message)
        tag = f"[alice <@{h.alice.id}>]"
        msgs = h.core.list_messages(project, key)
        m_ids = [m.id for m in msgs]
        prompts = [text for _, text, _ in h.runtime.calls]
        assert prompts == [
            f"[{m_ids[0]}] {tag} topic",
            f'[{m_ids[2]} -> {m_ids[1]} "{" ".join(f"line {i}" for i in range(13))} lin..."] {tag} r0',
            f'[{m_ids[3]} reply bob "old text"] {tag} r1',
            f'[{m_ids[4]} reply bob "[attachment]"] {tag} r2',
            f"[{m_ids[5]}] {tag} r3",
            f"[{m_ids[6]}] {tag} r4",
        ]
        assert [m.reply_to for m in msgs] == [
            "",
            "",
            m_ids[1],
            "",
            "",
            "",
            "",
        ]


def test_reply_fallback_respects_allowed_user_ids(tmp_path: Path) -> None:
    alice = FakeUser("alice")
    mallory = FakeUser("mallory")
    bot_user = FakeUser("bot", bot=True)
    with running(tmp_path, allowed_user_ids=[alice.id]) as h:
        h.deliver(h.message("topic", author=alice, mention=True))
        (thread,) = h.client.created
        for ref_id, author, content in (
            (1, mallory, "untrusted text"),
            (2, bot_user, "bot summary"),
            (3, alice, "self note"),
        ):
            msg = h.message(
                f"re {ref_id}",
                channel=thread,
                author=alice,
                kind=discord.MessageType.reply,
            )
            msg.reference = SimpleNamespace(
                message_id=ref_id,
                resolved=SimpleNamespace(
                    author=author, content=content, attachments=[]
                ),
            )
            h.deliver(msg)
        tag = f"[alice <@{alice.id}>]"
        m_ids = [m.id for m in h.core.list_messages(h.project(), str(thread.id))]
        assert [text for _, text, _ in h.runtime.calls] == [
            f"[{m_ids[0]}] {tag} topic",
            f"[{m_ids[1]}] {tag} re 1",
            f'[{m_ids[2]} reply bot "bot summary"] {tag} re 2',
            f'[{m_ids[3]} reply alice "self note"] {tag} re 3',
        ]
