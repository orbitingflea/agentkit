"""Tests for Discord ready/reconnect backfill, watermarks, filtering, and snapshots."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest
from support.discord_harness import (
    FakeChannel,
    FakeClient,
    FakeGuild,
    FakeUser,
    Harness,
    ParentChannel,
    running,
    sf,
    tagged,
)


def _reply(
    h: Harness,
    thread: FakeChannel,
    text: str,
    target_id: int,
    *,
    resolved: Any = None,
    attachments: tuple[str, ...] = (),
) -> Any:
    msg = h.message(
        text, channel=thread, attachments=attachments, kind=discord.MessageType.reply
    )
    msg.reference = SimpleNamespace(message_id=target_id, resolved=resolved)
    return msg


def test_restart_backfills_missed_messages_in_order_with_attachments_and_replies(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        channel_id = h.channel.id
        tag = f"[alice <@{h.alice.id}>]"
        h.core.post(h.project(), str(thread.id), "bot reply")
        bot_msg_id = thread.sent[0].id

    with running(tmp_path, client=FakeClient(), channel_id=channel_id) as h:
        live = h.thread("start", channel_id=thread.id)
        h.guild.active = [live]
        bot_echo = h.message("bot reply", channel=live, author=h.client.user)
        bot_echo.id = bot_msg_id
        missed_1 = _reply(
            h,
            live,
            "first missed",
            bot_msg_id,
            attachments=("https://cdn.example/log.txt",),
        )
        missed_2 = _reply(h, live, f"<@{h.client.user.id}> second missed", missed_1.id)
        unrecorded = SimpleNamespace(
            author=SimpleNamespace(id=h.alice.id, bot=False, display_name="alice"),
            content="older context",
            attachments=[],
        )
        missed_3 = _reply(h, live, "third missed", 999_999, resolved=unrecorded)
        live.messages = [missed_3, bot_echo, missed_1, missed_2]

        h.fire("ready").result(timeout=5)
        assert h.user_texts(live) == [
            f"{tag} start",
            *tagged(
                h,
                "first missed\n[attachment] https://cdn.example/log.txt",
                "second missed",
                "third missed",
            ),
        ]
        records = h.core.list_message_records(h.project(), str(live.id))
        m_ids = [msg.id for msg, _ in records]
        assert [ext for _, ext in records] == [
            "",
            str(bot_msg_id),
            str(missed_1.id),
            str(missed_2.id),
            str(missed_3.id),
        ]
        assert [m.reply_to for m, _ in records] == ["", "", m_ids[1], m_ids[2], ""]
        prompts = [text for _, text, _ in h.runtime.calls]
        assert 1 <= len(prompts) <= 3
        combined = "\n".join(prompts)
        assert f'[{m_ids[2]} -> {m_ids[1]} "bot reply"]' in combined
        assert f"[{m_ids[3]} -> {m_ids[2]}" in combined
        assert f'[{m_ids[4]} reply alice "older context"]' in combined
        assert live.history_calls == [
            {"after": live.id, "oldest_first": True, "limit": 100}
        ]

    # A second restart uses the persisted adoption_floor and replays nothing.
    with running(tmp_path, client=FakeClient(), channel_id=channel_id) as h:
        live = h.thread("start", channel_id=thread.id)
        h.guild.active = [live]
        live.messages = [missed_1, missed_2, missed_3]
        h.fire("ready").result(timeout=5)
        assert h.runtime.calls == []
        assert live.history_calls == [
            {"after": live.id, "oldest_first": True, "limit": 100}
        ]


def test_reconnect_backfills_missed_messages_including_before_rest_bot_reply(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        live_1 = h.message("live 1", channel=thread)
        h.deliver(live_1)
        h.fire("ready").result(timeout=5)
        before_calls = len(h.runtime.calls)

        missed_before = h.message("during drop", channel=thread)
        h.core.post(h.project(), str(thread.id), "rest reply")
        bot_reply = h.message("rest reply", channel=thread, author=h.client.user)
        bot_reply.id = thread.sent[-1].id
        missed_after = h.message("after reply", channel=thread)
        thread.messages = [live_1, missed_before, bot_reply, missed_after]

        h.fire("ready").result(timeout=5)
        after_first_ready = len(h.runtime.calls)
        h.fire("ready").result(timeout=5)

        assert h.user_texts(thread) == tagged(
            h, "topic", "live 1", "during drop", "after reply"
        )
        new_prompts = [text for _, text, _ in h.runtime.calls[before_calls:]]
        assert 1 <= len(new_prompts) <= 2
        combined = "\n".join(new_prompts)
        assert "during drop" in combined and "after reply" in combined
        assert len(h.runtime.calls) == after_first_ready


def test_backfill_filters_ignored_and_deduplicates_live_redelivery(
    tmp_path: Path,
) -> None:
    bob = FakeUser("bob")
    with running(tmp_path, allowed_user_ids=[bob.id]) as h:
        h.deliver(h.message("start", mention=True, author=bob))
        (thread,) = h.client.created
        h.guild.active = [thread]
        already = h.message("already seen", channel=thread, author=bob)
        h.deliver(already)

        kept = h.message("real follow-up", channel=thread, author=bob)
        thread.messages = [
            already,
            h.message("from bot", channel=thread, author=FakeUser("helper", bot=True)),
            h.message("from alice", channel=thread),
            h.message(
                "pinned", channel=thread, author=bob, kind=discord.MessageType.pins_add
            ),
            h.message("", mention=True, channel=thread, author=bob),
            kept,
        ]
        h.fire("ready").result(timeout=5)
        h.deliver(kept)
        h.deliver(already)
        assert h.user_texts(thread) == tagged(
            h, "start", "already seen", "real follow-up", user=bob
        )


def test_open_thread_empty_and_with_opener_and_adopted_thread_watermarks(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        parent = ParentChannel(h)
        empty_s = h.core.open_thread(h.project(parent), "Empty", allow_empty=True)
        opener_s = h.router.open_thread(h.project(parent), "With Opener", "Kickoff")
        empty_t = h.client.channels[int(empty_s.key)]
        opener_t = h.client.channels[int(opener_s.key)]

        adopted = h.thread("Adopted")
        pre_adopt = h.message("before bot", channel=adopted)
        adopt_msg = h.message("please help", mention=True, channel=adopted)
        h.deliver(adopt_msg)

        empty_t.messages = [h.message("in empty", channel=empty_t)]
        opener_t.messages = [_reply(h, opener_t, "on opener", opener_t.sent[0].id)]
        adopted.messages = [
            pre_adopt,
            adopt_msg,
            h.message("after adopt", channel=adopted),
        ]
        h.guild.active = [empty_t, opener_t, adopted]

        h.fire("ready").result(timeout=5)

        assert h.user_texts(empty_t) == tagged(h, "in empty")
        assert h.user_texts(opener_t) == tagged(h, "on opener")
        recs = h.core.list_message_records(h.project(parent), str(opener_t.id))
        assert recs[1][0].reply_to == recs[0][0].id
        assert h.user_texts(adopted) == tagged(h, "please help", "after adopt")


def test_backfill_handles_reopened_done_and_skips_archived_private_and_unallowed(
    tmp_path: Path,
) -> None:
    with running(tmp_path, guild_ids=[1]) as h:
        for label in ("closed", "archived", "open"):
            h.deliver(h.message(label, mention=True))
        closed_t, archived_t, open_t = h.client.created
        h.core.on_close(h.project(), str(closed_t.id))

        private_t = h.thread("secret", kind=discord.ChannelType.private_thread)
        untracked = h.thread("untracked")
        other_guild = FakeGuild(2)
        h.client.guilds.append(other_guild)
        other_ch = FakeChannel(
            h.client, name="other", guild=other_guild, kind=discord.ChannelType.text
        )
        other_t = FakeChannel(
            h.client,
            name="foreign",
            guild=other_guild,
            kind=discord.ChannelType.public_thread,
            parent_id=other_ch.id,
        )
        other_guild.active = [other_t]

        for ch in (archived_t, private_t, untracked, other_t):
            ch.messages = [h.message("should skip", channel=ch)]
        closed_t.messages = [h.message("reopened offline", channel=closed_t)]
        open_t.messages = [h.message("should backfill", channel=open_t)]
        h.guild.active = [closed_t, open_t, private_t, untracked]

        h.fire("ready").result(timeout=5)

        assert h.user_texts(closed_t) == tagged(h, "closed", "reopened offline")
        assert h.user_texts(archived_t) == tagged(h, "archived")
        assert h.user_texts(open_t) == tagged(h, "open", "should backfill")
        status = {s.key: s.status for s in h.summaries()}
        assert status[str(closed_t.id)] == "open"
        assert status[str(archived_t.id)] == "done"
        assert len(closed_t.history_calls) == 1
        assert all(
            ch.history_calls == [] for ch in (archived_t, private_t, untracked, other_t)
        )


def test_live_messages_dedup_in_memory_without_reading_core_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        reads = 0
        real_list = h.core.list_message_records

        def counting_list(*args: Any, **kwargs: Any) -> Any:
            nonlocal reads
            reads += 1
            return real_list(*args, **kwargs)

        monkeypatch.setattr(h.core, "list_message_records", counting_list)
        msgs = [h.message(f"msg {i}", channel=thread) for i in range(5)]
        for msg in msgs:
            h.deliver(msg)
        h.deliver(msgs[-1])

        assert reads == 0
        assert h.user_texts(thread) == tagged(
            h, "start", *(f"msg {i}" for i in range(5))
        )


def test_reconcile_inactive_uses_enqueue_time_and_epoch(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("active after snap", mention=True))
        h.deliver(h.message("queued before snap", mention=True))
        t_after, t_before = h.client.created

        entered, gate = threading.Event(), asyncio.Event()

        async def slow_active() -> list[FakeChannel]:
            entered.set()
            await gate.wait()
            return []

        h.guild.active_threads = slow_active
        ready_fut = h.fire("ready")
        assert entered.wait(timeout=5)
        h.deliver(h.message("still active", channel=t_after))
        h.loop.call_soon_threadsafe(gate.set)
        ready_fut.result(timeout=5)

        status = {s.key: s.status for s in h.summaries()}
        assert status[str(t_after.id)] == "open" and status[str(t_before.id)] == "done"

        # Message enqueued before snapshot_mono does not block reconcile_inactive closure.
        h.deliver(h.message("reopen", channel=t_before))
        assert {s.key: s.status for s in h.summaries()}[str(t_before.id)] == "open"
        h.fire("connect").result(timeout=5)
        t_before.history_gate = hist_gate = asyncio.Event()
        old_msg_fut = h.fire("message", h.message("pre-snap msg", channel=t_before))
        assert t_before.history_entered.wait(timeout=5)
        time.sleep(0.01)

        async def empty_active() -> list[FakeChannel]:
            return []

        h.guild.active_threads = empty_active
        ready_fut_2 = h.fire("ready")
        h.drain()
        h.loop.call_soon_threadsafe(hist_gate.set)
        old_msg_fut.result(timeout=5)
        ready_fut_2.result(timeout=5)
        assert {s.key: s.status for s in h.summaries()}[str(t_before.id)] == "done"


def test_starter_created_across_reconnect_backfills_missed_messages(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        starter = h.message("start", mention=True)
        starter.id = sf(1_000)
        entered, gate = threading.Event(), asyncio.Event()
        thread = h.thread("start", channel_id=starter.id)

        async def slow_create(*, name: str) -> FakeChannel:
            _ = name
            entered.set()
            await gate.wait()
            return thread

        starter.create_thread = slow_create
        sent = h.fire("message", starter)
        assert entered.wait(timeout=5)
        missed = h.message("missed during outage", channel=thread)
        missed.id = sf(2_000)
        thread.messages = [missed]
        h.guild.active = [thread]
        h.fire("connect").result(timeout=5)
        h.loop.call_soon_threadsafe(gate.set)
        sent.result(timeout=5)
        h.fire("ready").result(timeout=5)
        live = h.message("after reconnect", channel=thread)
        live.id = sf(4_000)
        thread.messages.append(live)
        h.deliver(live)
        assert [t.split("] ", 1)[1] for t in h.user_texts(thread)] == [
            "start",
            "missed during outage",
            "after reconnect",
        ]


def test_stale_ready_snapshot_does_not_reopen_or_unpark_recent_archive(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.core.on_close(h.project(), str(thread.id))
        thread.messages = [h.message("before archive", channel=thread)]
        h.guild.active = [thread]
        entered, gate = threading.Event(), asyncio.Event()

        async def slow_active() -> list[FakeChannel]:
            snap = list(h.guild.active)
            entered.set()
            await gate.wait()
            return snap

        h.guild.active_threads = slow_active
        h.fire("connect").result(timeout=5)
        ready = h.fire("ready")
        assert entered.wait(timeout=5)
        h.guild.active = []
        thread.archived = True
        h.update(thread, name=thread.name, thread_metadata={"archived": True}).result(5)
        h.loop.call_soon_threadsafe(gate.set)
        ready.result(timeout=5)
        assert thread.history_calls == []
        assert h.summaries()[0].status == "done"
        entry = h.adapter.inspect_name(str(thread.id))
        assert entry is not None and entry.park == "archived"
