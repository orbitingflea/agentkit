"""Tests for Discord `respond` trigger modes (`all` vs `mention`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import discord
import pytest
from support.discord_harness import FakeUser, Harness, running, tagged

from agentkit.chat._discord_settings import check_respond_mode
from agentkit.chat._discord_wire import is_agent_ext_id, parse_inbound
from agentkit.chat._types import Message
from agentkit.chat.discord import DiscordAdapter


def _reply(
    h: Harness,
    text: str,
    *,
    channel: Any,
    ref_id: int,
    resolved: Any = None,
    author: FakeUser | None = None,
    mention: bool = False,
    attachments: tuple[str, ...] = (),
) -> Any:
    msg = h.message(
        text,
        channel=channel,
        author=author,
        mention=mention,
        attachments=attachments,
        kind=discord.MessageType.reply,
    )
    msg.reference = SimpleNamespace(message_id=ref_id, resolved=resolved)
    return msg


def _raw_msg(
    *,
    msg_id: int = 100,
    content: str = "hello",
    mentions: list[Any] | None = None,
    kind: discord.MessageType = discord.MessageType.default,
    reference: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=msg_id,
        guild=SimpleNamespace(id=1),
        author=SimpleNamespace(id=10, bot=False, display_name="alice"),
        content=content,
        mentions=mentions or [],
        attachments=[],
        type=kind,
        reference=reference,
    )


def test_respond_mode_validation() -> None:
    assert check_respond_mode("all") == "all"
    assert check_respond_mode("mention") == "mention"
    for bad in ("", "reply", "ALL", None, 1, True):
        with pytest.raises(ValueError, match="respond must be 'all' or 'mention'"):
            check_respond_mode(bad)
        with pytest.raises(ValueError, match="respond must be 'all' or 'mention'"):
            DiscordAdapter(token="t", guild_ids=[1], respond=cast(Any, bad))


def _author(user_id: int, *, bot: bool = True) -> SimpleNamespace:
    author = SimpleNamespace(id=user_id, bot=bot, display_name="x")
    return SimpleNamespace(author=author, content="hi", attachments=[])


@pytest.mark.parametrize(
    ("kind", "resolved", "to_bot", "is_unresolved"),
    [
        ("reply", _author(99), True, False),
        ("reply", _author(100), False, False),
        ("reply", _author(20, bot=False), False, False),
        ("reply", None, False, True),
        ("reply", SimpleNamespace(id=54, channel_id=1), False, True),
        ("default", _author(99), False, False),
    ],
)
def test_parse_inbound_reply_target_detection(
    kind: str, resolved: Any, to_bot: bool, is_unresolved: bool
) -> None:
    raw = _raw_msg(
        kind=discord.MessageType[kind],
        reference=SimpleNamespace(message_id=50, resolved=resolved),
    )
    for msg, expected in (
        (raw, (False, to_bot, is_unresolved)),
        (_raw_msg(), (False, False, False)),
    ):
        got = parse_inbound(msg, 99, guild_ids=frozenset({1}), allowed_user_ids=None)
        assert got is not None
        assert (got.mentioned, got.replied_to_bot, got.reply_ref_unresolved) == expected


def test_is_agent_ext_id_matches_single_and_multi_chunk() -> None:
    records = [
        (Message("m-1", "user", "hi", "2026-01-01T00:00:00Z"), "10"),
        (Message("m-2", "agent", "one", "2026-01-01T00:00:01Z"), "20"),
        (Message("m-3", "agent", "multi", "2026-01-01T00:00:02Z"), "30,31,32"),
    ]
    assert is_agent_ext_id(records, "20") is True
    assert is_agent_ext_id(records, "31") is True
    assert is_agent_ext_id(records, "10") is False
    assert is_agent_ext_id(records, "99") is False
    assert is_agent_ext_id(records, "") is False


def test_mention_mode_buffers_passive_chatter_and_wakes_on_mention(
    tmp_path: Path,
) -> None:
    bob = FakeUser("bob")
    with running(tmp_path, respond="mention") as h:
        h.deliver(h.message("kickoff", mention=True))
        (thread,) = h.client.created
        assert len(h.runtime.calls) == 1

        h.deliver(h.message("alice side note", channel=thread))
        h.deliver(h.message("bob agrees", channel=thread, author=bob))
        assert len(h.runtime.calls) == 1

        stored = h.core.list_messages(h.project(), str(thread.id))
        assert [m.addressed for m in stored] == [True, False, False]

        h.deliver(h.message("please summarize", channel=thread, mention=True))
        assert len(h.runtime.calls) == 2

        prompt = h.runtime.calls[1][1]
        assert "alice side note" in prompt
        assert "bob agrees" in prompt
        assert "please summarize" in prompt
        assert prompt.index("alice side note") < prompt.index("bob agrees")
        assert prompt.index("bob agrees") < prompt.index("please summarize")


def test_mention_mode_reply_targets_and_unresolved_fallback(tmp_path: Path) -> None:
    bob = FakeUser("bob")
    other_bot = FakeUser("other", bot=True)
    with running(tmp_path, respond="mention") as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        h.core.post(project, key, "short answer", author_id="sess-1")
        short_id = thread.sent[0].id
        lines = "".join(f"line {i}\n" for i in range(600))
        h.core.post(project, key, lines, author_id="sess-1")
        second_chunk_id = thread.sent[2].id
        assert len(h.runtime.calls) == 1

        human_msg = h.message("human note", channel=thread, author=bob)
        h.deliver(human_msg)
        h.deliver(
            _reply(
                h,
                "reply to human",
                channel=thread,
                ref_id=human_msg.id,
                resolved=SimpleNamespace(
                    author=bob, content="human note", attachments=[]
                ),
            )
        )
        h.deliver(
            _reply(
                h,
                "reply to other bot",
                channel=thread,
                ref_id=999_001,
                resolved=SimpleNamespace(
                    author=other_bot, content="other", attachments=[]
                ),
            )
        )
        h.deliver(
            _reply(
                h,
                "unresolved reply to human",
                channel=thread,
                ref_id=human_msg.id,
                resolved=None,
            )
        )
        h.deliver(
            _reply(
                h,
                "unresolved unknown",
                channel=thread,
                ref_id=999_002,
                resolved=None,
            )
        )
        assert len(h.runtime.calls) == 1

        h.deliver(
            _reply(
                h,
                "quiet reply to bot",
                channel=thread,
                ref_id=short_id,
                resolved=SimpleNamespace(
                    author=h.client.user, content="short answer", attachments=[]
                ),
            )
        )
        assert len(h.runtime.calls) == 2
        batch1 = h.runtime.calls[1][1]
        for expected in (
            "human note",
            "reply to human",
            "reply to other bot",
            "unresolved reply to human",
            "unresolved unknown",
            "quiet reply to bot",
        ):
            assert expected in batch1

        h.deliver(h.message("between turns", channel=thread))
        assert len(h.runtime.calls) == 2

        h.deliver(
            _reply(
                h,
                "unresolved reply to multi-chunk bot",
                channel=thread,
                ref_id=second_chunk_id,
                resolved=None,
            )
        )
        assert len(h.runtime.calls) == 3
        assert "between turns" in h.runtime.calls[2][1]
        assert "unresolved reply to multi-chunk bot" in h.runtime.calls[2][1]

        h.deliver(
            _reply(
                h,
                "reply to deleted-ref bot",
                channel=thread,
                ref_id=short_id,
                resolved=SimpleNamespace(id=short_id, channel_id=thread.id),
            )
        )
        assert len(h.runtime.calls) == 4
        assert "reply to deleted-ref bot" in h.runtime.calls[3][1]

        h.deliver(
            _reply(
                h,
                "reply to human with ping",
                channel=thread,
                ref_id=human_msg.id,
                resolved=SimpleNamespace(
                    author=bob, content="human note", attachments=[]
                ),
                mention=True,
            )
        )
        assert len(h.runtime.calls) == 5
        assert "reply to human with ping" in h.runtime.calls[4][1]

        h.deliver(
            _reply(
                h,
                "",
                channel=thread,
                ref_id=short_id,
                resolved=SimpleNamespace(
                    author=h.client.user, content="short answer", attachments=[]
                ),
                attachments=("https://cdn.example/shot.png",),
            )
        )
        assert len(h.runtime.calls) == 6
        assert "[attachment] https://cdn.example/shot.png" in h.runtime.calls[5][1]


def test_mention_mode_done_thread_and_adoption_and_allowlist(tmp_path: Path) -> None:
    bob = FakeUser("bob")
    mallory = FakeUser("mallory")
    with running(tmp_path, respond="mention", allowed_user_ids=[bob.id]) as h:
        h.deliver(h.message("blocked starter", author=mallory, mention=True))
        assert h.client.created == []

        h.deliver(h.message("start", author=bob, mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        h.core.post(project, key, "bot reply", author_id="sess-1")
        bot_msg_id = thread.sent[0].id
        h.core.update_thread(project, key, status="done")

        h.deliver(h.message("post-close chatter", channel=thread, author=bob))
        h.deliver(
            _reply(
                h,
                "mallory reply",
                channel=thread,
                ref_id=bot_msg_id,
                resolved=SimpleNamespace(
                    author=h.client.user, content="bot reply", attachments=[]
                ),
                author=mallory,
            )
        )
        assert len(h.runtime.calls) == 1
        found = h.core.find_thread_by_key(project, key)
        assert found is not None and found.status == "done"

        h.deliver(
            _reply(
                h,
                "reopen via reply",
                channel=thread,
                ref_id=bot_msg_id,
                resolved=SimpleNamespace(
                    author=h.client.user, content="bot reply", attachments=[]
                ),
                author=bob,
            )
        )
        assert len(h.runtime.calls) == 2
        found = h.core.find_thread_by_key(project, key)
        assert found is not None and found.status == "open"
        assert "post-close chatter" in h.runtime.calls[1][1]
        assert "reopen via reply" in h.runtime.calls[1][1]
        assert "mallory reply" not in h.runtime.calls[1][1]

        existing = h.thread("existing")
        h.deliver(h.message("pre-adopt", channel=existing, author=bob))
        assert len(h.runtime.calls) == 2
        h.deliver(h.message("adopt now", channel=existing, author=bob, mention=True))
        assert len(h.runtime.calls) == 3
        h.deliver(h.message("passive after adopt", channel=existing, author=bob))
        assert len(h.runtime.calls) == 3
        assert h.user_texts(existing) == tagged(
            h, "adopt now", "passive after adopt", user=bob
        )


def test_mention_mode_backfill_preserves_addressed_gating(tmp_path: Path) -> None:
    with running(tmp_path, respond="mention") as h:
        h.deliver(h.message("passive-only thread", mention=True))
        h.deliver(h.message("reply-trigger thread", mention=True))
        t_passive, t_reply = h.client.created
        project = h.project()
        h.core.post(project, str(t_reply.id), "bot prompt", author_id="sess-2")
        bot_ext_id = t_reply.sent[0].id
        assert len(h.runtime.calls) == 2

        h.fire("connect").result(timeout=5)
        t_passive.messages = [
            h.message("offline chat 1", channel=t_passive),
            h.message("offline chat 2", channel=t_passive),
        ]
        t_reply.messages = [
            h.message("offline context", channel=t_reply),
            _reply(
                h,
                "offline unresolved reply to bot",
                channel=t_reply,
                ref_id=bot_ext_id,
                resolved=None,
            ),
        ]
        h.guild.active = [t_passive, t_reply]
        h.fire("ready").result(timeout=5)

        assert h.user_texts(t_passive) == tagged(
            h, "passive-only thread", "offline chat 1", "offline chat 2"
        )
        assert [
            m.addressed for m in h.core.list_messages(project, str(t_passive.id))
        ] == [True, False, False]

        assert len(h.runtime.calls) == 3
        assert "offline context" in h.runtime.calls[2][1]
        assert "offline unresolved reply to bot" in h.runtime.calls[2][1]
        assert [
            m.addressed
            for m in h.core.list_messages(project, str(t_reply.id))
            if m.role == "user"
        ] == [True, False, True]
