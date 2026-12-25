"""Integration tests for Zulip stream policy switches, overrides, and live events."""

from __future__ import annotations

from pathlib import Path

import pytest
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat.zulip import StreamConfig, ZulipAdapter


def _assert_stream_denied(adapter: ZulipAdapter, sid: int) -> None:
    proj = f"zulip-{sid}"
    assert adapter.owns_project(proj) is False
    assert all(ch.id != proj for ch in adapter.list_channels())
    for arg in (sid, str(sid), proj):
        with pytest.raises(ValueError):
            adapter.resolve_channel_project(arg)
    with pytest.raises(ValueError), adapter.create_thread(proj, "New Topic"):
        pass
    with pytest.raises(ValueError):
        adapter.send(proj, "topic", "hello")
    with pytest.raises(ValueError):
        adapter.edit(proj, "topic", "100", "updated")
    with pytest.raises(ValueError):
        adapter.delete(proj, "topic", "100")
    with pytest.raises(ValueError):
        adapter.set_busy(proj, "topic", True)


def test_public_default_with_overrides_and_blocklist(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "pub-override", invite_only=False, subscribed=True)
        srv.add_stream(11, "pub-default", invite_only=False, subscribed=True)
        srv.add_stream(12, "pub-blocked", invite_only=False, subscribed=True)
        srv.add_stream(13, "pub-unsub", invite_only=False, subscribed=False)
        srv.add_stream(20, "priv-allow", invite_only=True, subscribed=True)
        srv.add_stream(21, "priv-default-off", invite_only=True, subscribed=True)
        srv.add_user(11, "Alice")

        with running(
            tmp_path,
            srv,
            listen_public_streams=True,
            listen_private_streams=False,
            streams=[StreamConfig(10, respond="mention", all_topics=False), 20],
            blocked_stream_ids=[12],
        ) as (core, _, adapter, rt):
            assert [(c.id, c.label) for c in adapter.list_channels()] == [
                ("zulip-10", "#pub-override"),
                ("zulip-11", "#pub-default"),
                ("zulip-20", "#priv-allow"),
            ]
            for allowed in (10, 11, 20):
                assert adapter.owns_project(f"zulip-{allowed}") is True
                assert adapter.resolve_channel_project(allowed) == f"zulip-{allowed}"
            for denied in (12, 13, 21):
                _assert_stream_denied(adapter, denied)

            # Denied streams are ignored on ingest.
            for denied_sid in (12, 13, 21):
                srv.mention(denied_sid, "t", "ping")

            # Default public stream (11) uses respond="all", all_topics=False.
            srv.add_message(11, "unmentioned", "plain chat", sender_id=11)
            srv.mention(11, "help", "hi pub")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.add_message(11, "help", "follow-up wakes", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 2)

            # Explicit override stream (10) uses respond="mention" (strict mention-only).
            srv.mention(10, "ops", "join")
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            srv.add_message(10, "ops", "passive follow-up", sender_id=11)
            assert srv.wait_for(lambda: len(core.list_messages("zulip-10", "ops")) == 2)
            assert core.list_messages("zulip-10", "ops")[-1].addressed is False
            assert len(rt.calls) == 3

            # Explicitly listed private stream (20) works for ingest and outbound ops.
            srv.mention(20, "secret", "private task")
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            ext_id = adapter.send("zulip-20", "secret", "private reply")
            assert (
                adapter.edit("zulip-20", "secret", ext_id, "private edited") == ext_id
            )
            adapter.delete("zulip-20", "secret", ext_id)
            with adapter.create_thread("zulip-20", "Private Topic") as topic:
                assert topic == "Private Topic"

            for denied_sid in (12, 13, 21):
                assert core.find_thread_by_key(f"zulip-{denied_sid}", "t") is None
            assert core.find_thread_by_key("zulip-11", "unmentioned") is None


def test_private_default_switch_and_reconnect_sync_catchup(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "pub-ignored", invite_only=False, subscribed=True)
        srv.add_stream(20, "priv-sub", invite_only=True, subscribed=True)
        srv.add_stream(21, "priv-blocked", invite_only=True, subscribed=True)
        srv.add_stream(22, "priv-unsub", invite_only=True, subscribed=False)
        srv.add_user(11, "Alice")

        with running(
            tmp_path,
            srv,
            streams=(),
            listen_public_streams=False,
            listen_private_streams=True,
            blocked_stream_ids=[21],
        ) as (core, _, adapter, rt):
            # Single allowed private stream resolves channel_id=None directly.
            assert [c.id for c in adapter.list_channels()] == ["zulip-20"]
            assert adapter.resolve_channel_project(None) == "zulip-20"
            for denied in (10, 21, 22):
                _assert_stream_denied(adapter, denied)

            m1 = srv.mention(20, "alpha", "start private")
            assert srv.wait_for(lambda: len(rt.calls) == 1)

            # Offline rename + missed mention on default-listened private stream reconcile cleanly.
            srv.expire_queues()
            srv.update_topic(
                [m1], 20, "alpha", "beta", propagate_mode="change_all", emit_event=False
            )
            srv.mention(20, "beta", "caught up", emit_event=False)
            # Blocked private stream stays ignored during catch-up.
            srv.mention(21, "blocked", "nope", emit_event=False)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert core.find_thread_by_key("zulip-20", "beta") is not None
            assert core.find_thread_by_key("zulip-20", "alpha") is None
            assert "caught up" in rt.calls[1][1]
            assert core.find_thread_by_key("zulip-21", "blocked") is None


def test_live_subscription_privacy_and_delete_events(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "alpha", invite_only=False, subscribed=False)
        srv.add_stream(20, "secret", invite_only=True, subscribed=True)
        srv.add_stream(30, "ephemeral", invite_only=False, subscribed=True)
        srv.add_user(11, "Alice")

        with running(
            tmp_path,
            srv,
            streams=(),
            listen_public_streams=True,
            listen_private_streams=False,
        ) as (core, _, adapter, rt):
            # Initially only stream 30 (subscribed public) is allowed.
            assert [c.id for c in adapter.list_channels()] == ["zulip-30"]
            _assert_stream_denied(adapter, 10)
            _assert_stream_denied(adapter, 20)

            # Seed an existing Core thread in zulip-10 before subscribing to verify live re-index.
            core.receive("zulip-10", "Existing", "[@**Alice|11**] earlier")

            # Live `subscription` add enables stream 10 across all surfaces + casefold topic match.
            srv.set_subscription(10, True)
            assert srv.wait_for(lambda: adapter.owns_project("zulip-10"))
            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-30"]
            assert adapter.resolve_channel_project(10) == "zulip-10"
            srv.mention(10, "existing", "after sub")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert len(core.list_messages("zulip-10", "Existing")) == 2
            ext_id = adapter.send("zulip-10", "Existing", "reply ok")

            # Live `subscription` remove disables stream 10 across ingest and outbound ops.
            srv.set_subscription(10, False)
            assert srv.wait_for(lambda: not adapter.owns_project("zulip-10"))
            _assert_stream_denied(adapter, 10)
            with pytest.raises(ValueError):
                adapter.edit("zulip-10", "Existing", ext_id, "blocked edit")
            srv.mention(10, "Existing", "after unsub")

            # Live `stream` update flipping stream 20 from private -> public enables it.
            srv.push_event(
                {
                    "type": "stream",
                    "op": "update",
                    "stream_id": 20,
                    "name": "secret",
                    "property": "invite_only",
                    "value": False,
                }
            )
            assert srv.wait_for(lambda: adapter.owns_project("zulip-20"))
            m20 = srv.mention(20, "opened", "now public")
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert len(core.list_messages("zulip-10", "Existing")) == 2

            # Live `stream` update flipping stream 20 back to private disables ingest & update_message.
            srv.push_event(
                {
                    "type": "stream",
                    "op": "update",
                    "stream_id": 20,
                    "name": "secret",
                    "property": "invite_only",
                    "value": True,
                }
            )
            assert srv.wait_for(lambda: not adapter.owns_project("zulip-20"))
            _assert_stream_denied(adapter, 20)
            srv.update_topic(
                [m20],
                20,
                "opened",
                "renamed-while-private",
                propagate_mode="change_all",
            )

            # Live `stream` delete removes stream 30, leaving 0 allowed streams.
            srv.push_event(
                {"type": "stream", "op": "delete", "streams": [{"stream_id": 30}]}
            )
            assert srv.wait_for(lambda: adapter.list_channels() == [])
            _assert_stream_denied(adapter, 30)
            with pytest.raises(ValueError, match="No allowed Zulip streams"):
                adapter.resolve_channel_project(None)
            # Topic rename on stream 20 while disallowed was ignored.
            assert core.find_thread_by_key("zulip-20", "opened") is not None
            assert core.find_thread_by_key("zulip-20", "renamed-while-private") is None
