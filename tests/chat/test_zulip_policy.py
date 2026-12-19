"""Integration tests for Zulip stream policy switches, overrides, and live events."""

from __future__ import annotations

import threading
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat
from support.zulip_server import FakeZulipServer

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat.zulip import StreamConfig, ZulipAdapter


@contextmanager
def _running_policy(
    tmp_path: Path,
    srv: FakeZulipServer,
    *,
    streams: Sequence[int | StreamConfig | Mapping[str, Any]] = (),
    listen_public_streams: bool = False,
    listen_private_streams: bool = False,
    blocked_stream_ids: Collection[int] | None = None,
    runtime: MockRuntime | None = None,
) -> Generator[tuple[Core, Router, ZulipAdapter, MockRuntime]]:
    rt = runtime if runtime is not None else MockRuntime()
    adapter = ZulipAdapter(
        credentials=srv.credentials,
        streams=streams,
        listen_public_streams=listen_public_streams,
        listen_private_streams=listen_private_streams,
        blocked_stream_ids=blocked_stream_ids,
        poll_timeout=2.0,
    )
    with chat(tmp_path, adapter, rt) as (core, router):
        adapter.bind(router)
        thread = threading.Thread(target=adapter.run, daemon=True)
        thread.start()
        assert adapter.wait_ready(timeout=5.0)
        try:
            yield core, router, adapter, rt
        finally:
            adapter.stop()
            thread.join(timeout=5.0)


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


def test_public_default_with_overrides_blocklist_and_dm_ignore(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "pub-override", invite_only=False, subscribed=True)
        srv.add_stream(11, "pub-default", invite_only=False, subscribed=True)
        srv.add_stream(12, "pub-blocked", invite_only=False, subscribed=True)
        srv.add_stream(13, "pub-unsub", invite_only=False, subscribed=False)
        srv.add_stream(20, "priv-allow", invite_only=True, subscribed=True)
        srv.add_stream(21, "priv-default-off", invite_only=True, subscribed=True)
        srv.add_user(11, "Alice")

        with _running_policy(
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

            # Denied streams and DMs are ignored on ingest.
            for denied_sid in (12, 13, 21):
                srv.add_message(
                    denied_sid,
                    "t",
                    "@**AgentKitChat Bot|5** ping",
                    sender_id=11,
                    flags=["mentioned"],
                )
            srv.add_message(
                11,
                "",
                "@**AgentKitChat Bot|5** dm",
                sender_id=11,
                flags=["mentioned"],
                msg_type="private",
            )

            # Default public stream (11) uses respond="all", all_topics=False.
            srv.add_message(11, "unmentioned", "plain chat", sender_id=11)
            srv.add_message(
                11,
                "help",
                "@**AgentKitChat Bot|5** hi pub",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.add_message(11, "help", "follow-up wakes", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 2)

            # Explicit override stream (10) uses respond="mention" (strict mention-only).
            srv.add_message(
                10,
                "ops",
                "@**AgentKitChat Bot|5** join",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            srv.add_message(10, "ops", "passive follow-up", sender_id=11)
            assert srv.wait_for(lambda: len(core.list_messages("zulip-10", "ops")) == 2)
            assert core.list_messages("zulip-10", "ops")[-1].addressed is False
            assert len(rt.calls) == 3

            # Explicitly listed private stream (20) works for ingest and outbound ops.
            srv.add_message(
                20,
                "secret",
                "@**AgentKitChat Bot|5** private task",
                sender_id=11,
                flags=["mentioned"],
            )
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

        with _running_policy(
            tmp_path,
            srv,
            listen_public_streams=False,
            listen_private_streams=True,
            blocked_stream_ids=[21],
        ) as (core, _, adapter, rt):
            # Single allowed private stream resolves channel_id=None directly.
            assert [c.id for c in adapter.list_channels()] == ["zulip-20"]
            assert adapter.resolve_channel_project(None) == "zulip-20"
            for denied in (10, 21, 22):
                _assert_stream_denied(adapter, denied)

            # DMs remain ignored even when listen_private_streams=True.
            srv.add_message(
                20,
                "",
                "@**AgentKitChat Bot|5** dm",
                sender_id=11,
                flags=["mentioned"],
                msg_type="private",
            )
            m1 = srv.add_message(
                20,
                "alpha",
                "@**AgentKitChat Bot|5** start private",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)

            # Offline rename + missed mention on default-listened private stream reconcile cleanly.
            srv.expire_queues()
            srv.update_topic(
                [m1], 20, "alpha", "beta", propagate_mode="change_all", emit_event=False
            )
            srv.add_message(
                20,
                "beta",
                "@**AgentKitChat Bot|5** caught up",
                sender_id=11,
                flags=["mentioned"],
                emit_event=False,
            )
            # Blocked private stream stays ignored during catch-up.
            srv.add_message(
                21,
                "blocked",
                "@**AgentKitChat Bot|5** nope",
                sender_id=11,
                flags=["mentioned"],
                emit_event=False,
            )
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

        with _running_policy(
            tmp_path,
            srv,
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
            srv.set_subscription(10, True, emit_event=True)
            assert srv.wait_for(lambda: adapter.owns_project("zulip-10"))
            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-30"]
            assert adapter.resolve_channel_project(10) == "zulip-10"
            srv.add_message(
                10,
                "existing",
                "@**AgentKitChat Bot|5** after sub",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert len(core.list_messages("zulip-10", "Existing")) == 2
            ext_id = adapter.send("zulip-10", "Existing", "reply ok")

            # Live `subscription` remove disables stream 10 across ingest and outbound ops.
            srv.set_subscription(10, False, emit_event=True)
            assert srv.wait_for(lambda: not adapter.owns_project("zulip-10"))
            _assert_stream_denied(adapter, 10)
            with pytest.raises(ValueError):
                adapter.edit("zulip-10", "Existing", ext_id, "blocked edit")
            srv.add_message(
                10,
                "Existing",
                "@**AgentKitChat Bot|5** after unsub",
                sender_id=11,
                flags=["mentioned"],
            )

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
            m20 = srv.add_message(
                20,
                "opened",
                "@**AgentKitChat Bot|5** now public",
                sender_id=11,
                flags=["mentioned"],
            )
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
