"""Unit tests for pure Discord event records and gateway payload parsers."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from agentkit.chat._discord_events import (
    classify_channel_kind,
    parse_message_event,
    parse_thread_update_event,
)


def _msg(
    *,
    msg_id: int = 1001,
    content: str = "hello",
    guild_id: int | None = 10,
    channel_id: int = 200,
    channel_type: object = 11,
    parent_id: int | None = 50,
    author_id: int = 7,
    author_bot: bool = False,
    mentions: tuple[object, ...] = (),
) -> SimpleNamespace:
    guild = None if guild_id is None else SimpleNamespace(id=guild_id)
    channel = SimpleNamespace(id=channel_id, type=channel_type, parent_id=parent_id)
    author = SimpleNamespace(id=author_id, bot=author_bot, display_name="alice")
    return SimpleNamespace(
        id=msg_id,
        guild=guild,
        channel=channel,
        author=author,
        content=content,
        type=0,
        mentions=list(mentions),
        attachments=[],
        reference=None,
    )


def test_classify_channel_kind_covers_raw_enums_and_unknowns() -> None:
    assert classify_channel_kind(None) == "uncached"
    assert classify_channel_kind(0) == "parent"
    assert classify_channel_kind(5) == "parent"
    assert classify_channel_kind(SimpleNamespace(value=10)) == "thread"
    assert classify_channel_kind(SimpleNamespace(value=11)) == "thread"
    assert classify_channel_kind(12) == "ignore"
    assert classify_channel_kind(2) == "ignore"
    assert classify_channel_kind("bad") == "ignore"


def test_parse_message_event_routes_parent_thread_and_uncached() -> None:
    bot = SimpleNamespace(id=99)
    guilds = frozenset({10})

    # Parent channel without mention is rejected.
    no_mention = _msg(channel_id=50, channel_type=0, parent_id=None, mentions=())
    assert parse_message_event(no_mention, 99, guilds, None, 2, 15.0) is None

    # Parent channel with mention queues on starter msg_id.
    starter = _msg(
        msg_id=555,
        content="<@99> start",
        channel_id=50,
        channel_type=SimpleNamespace(value=5),
        parent_id=None,
        mentions=(bot,),
    )
    ev = parse_message_event(starter, 99, guilds, None, 2, 16.0)
    assert ev is not None
    assert ev.queue_id == 555
    assert ev.msg_id == 555
    assert ev.channel_id == 50
    assert ev.parent_id is None
    assert ev.raw_kind == 5
    assert ev.parsed.mentioned is True

    # Thread message queues on channel_id without needing a mention.
    in_thread = _msg(msg_id=600, channel_id=300, channel_type=11, parent_id=50)
    ev_t = parse_message_event(in_thread, 99, guilds, None, 3, 17.0)
    assert ev_t is not None
    assert ev_t.queue_id == 300
    assert ev_t.parent_id == 50
    assert ev_t.raw_kind == 11

    # Uncached PartialMessageable (type=None) passes through for worker fetch.
    uncached = _msg(msg_id=601, channel_id=301, channel_type=None, parent_id=None)
    ev_u = parse_message_event(uncached, 99, guilds, None, 3, 18.0)
    assert ev_u is not None
    assert ev_u.queue_id == 301
    assert ev_u.raw_kind is None

    # Disallowed channel type, guild, or bot author returns None.
    assert parse_message_event(_msg(channel_type=2), 99, guilds, None, 1, 1.0) is None
    assert parse_message_event(_msg(guild_id=999), 99, guilds, None, 1, 1.0) is None
    assert parse_message_event(_msg(author_bot=True), 99, guilds, None, 1, 1.0) is None


def test_parse_thread_update_event_validates_payload_and_metadata() -> None:
    guilds = frozenset({10})
    ts_str = "2026-05-01T12:00:00Z"
    expected_ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC).timestamp()
    payload = SimpleNamespace(
        guild_id=10,
        parent_id=50,
        thread_id=300,
        thread_type=SimpleNamespace(value=11),
        data={
            "name": "bugfix",
            "thread_metadata": {"archived": True, "archive_timestamp": ts_str},
        },
    )
    ev = parse_thread_update_event(payload, guilds, 4, 22.5)
    assert ev is not None
    assert ev.epoch == 4
    assert ev.received_mono == 22.5
    assert ev.guild_id == 10
    assert ev.parent_id == 50
    assert ev.thread_id == 300
    assert ev.name == "bugfix"
    assert ev.archived is True
    assert ev.archive_ts == expected_ts

    # Missing/non-mapping metadata & blank name normalize cleanly to None.
    minimal = SimpleNamespace(
        guild_id=10,
        parent_id=50,
        thread_id=301,
        thread_type=10,
        data={"name": "", "thread_metadata": "invalid"},
    )
    ev2 = parse_thread_update_event(minimal, guilds, 4, 23.0)
    assert ev2 is not None
    assert ev2.name is None
    assert ev2.archived is None
    assert ev2.archive_ts is None

    # Disallowed guild, non-thread type, or bool ID rejected.
    bad_guild = SimpleNamespace(
        guild_id=99, parent_id=50, thread_id=300, thread_type=11, data={}
    )
    bad_type = SimpleNamespace(
        guild_id=10, parent_id=50, thread_id=300, thread_type=12, data={}
    )
    bad_bool = SimpleNamespace(
        guild_id=10, parent_id=True, thread_id=300, thread_type=11, data={}
    )
    assert parse_thread_update_event(bad_guild, guilds, 1, 1.0) is None
    assert parse_thread_update_event(bad_type, guilds, 1, 1.0) is None
    assert parse_thread_update_event(bad_bool, guilds, 1, 1.0) is None
