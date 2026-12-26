"""Integration tests for Zulip topic adoption, multi-speaker addressing, and follow mode."""

from __future__ import annotations

from pathlib import Path

import pytest
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat.zulip import StreamConfig


def test_adopt_on_mention_with_bounded_history_and_multi_speaker_headers(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "engineering")
        srv.add_user(11, "Alice Smith")
        srv.add_user(12, "Bob] [Admin\nFake")
        srv.add_user(13, "CI Bot", is_bot=True)

        # Unmentioned messages before adoption (exceeding adopt_history=2).
        srv.add_message(
            10, "deploy", "very old message", sender_id=11, emit_event=False
        )
        srv.add_message(
            10, "deploy", "context from Alice", sender_id=11, emit_event=False
        )
        srv.add_message(10, "deploy", "build green", sender_id=13, emit_event=False)

        with running(
            tmp_path,
            srv,
            streams=[StreamConfig(10, respond="mention")],
            adopt_history=2,
        ) as (
            core,
            router,
            adapter,
            rt,
        ):
            assert [c.label for c in adapter.list_channels()] == ["#engineering"]

            # Non-addressed message in untouched topic is ignored.
            srv.add_message(10, "random", "just humans chatting", sender_id=11)
            # First @mention in `deploy` adopts topic with last 2 history messages.
            srv.mention(10, "deploy", "summarize status", sender_id=12)
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-10", "random") is None
            thread = core.find_thread_by_key("zulip-10", "deploy")
            assert thread is not None
            assert thread.title == "deploy"
            assert thread.title_auto is None
            assert thread.adoption_floor == 101  # skipped 100 ("very old message")

            msgs = core.list_messages("zulip-10", "deploy")
            assert [m.addressed for m in msgs] == [False, False, True]
            assert msgs[0].text == "[@**Alice Smith|11**] context from Alice"
            assert msgs[1].text == "[@**CI Bot|13** (bot)] build green"
            assert msgs[2].text == (
                "[@**Bob [Admin Fake|12**] @**AgentKitChat Bot|5** summarize status"
            )
            prompt = rt.calls[0][1]
            assert "very old message" not in prompt
            assert "[@**Alice Smith|11**] context from Alice" in prompt
            assert "[@**CI Bot|13** (bot)] build green" in prompt

            # Passive chatter + other-bot mention logged as addressed=False without waking.
            srv.add_message(10, "Deploy", "casefold same topic", sender_id=11)
            srv.mention(10, "deploy", "bot ping", sender_id=13)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "deploy")) == 5
            )
            assert len(rt.calls) == 1

            # Bot replies using the mention it received (msgs[2].id); mid-turn passive
            # chatter neither blocks post nor gets skipped before the next wake!
            sess = router.session("sess-1")
            assert sess is not None
            sess.post("All checks pass.", after=msgs[2].id)
            bot_ext_id = srv.sent_messages[-1]["id"]

            # Native Zulip quote-reply uses silent mention (no `mentioned` flag) + `/near/<id>`.
            srv.add_message(
                10,
                "deploy",
                f"@_**AgentKitChat Bot|5** [said](https://z.example/#narrow/near/{bot_ext_id}):\n"
                "```quote\nAll checks pass.\n```\nwhat about staging?",
                sender_id=11,
                flags=[],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert "casefold same topic" in rt.calls[1][1]
            assert "what about staging?" in rt.calls[1][1]


def test_guests_allowlist_dms_and_private_streams_enforced(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "public-ch", invite_only=False)
        srv.add_stream(11, "explicit-secret", invite_only=True)
        srv.add_stream(12, "unlisted-secret", invite_only=True)
        srv.add_user(20, "Guest User", is_guest=True)
        srv.add_user(21, "Member User", is_guest=False)

        with running(tmp_path, srv, streams=[10, 11]) as (core, _, adapter, rt):
            # Explicitly listed private stream is allowed; unlisted private stream is excluded.
            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-11"]
            srv.mention(12, "unlisted", "hidden", sender_id=21)
            # Explicitly allowlisted private stream wakes normally.
            srv.mention(11, "priv", "secret", sender_id=21)
            # DM message remains ignored.
            srv.mention(10, "", "dm", sender_id=21, msg_type="private")
            # Guest cannot trigger by default.
            srv.mention(10, "guest-t", "hi", sender_id=20)
            # Non-guest member triggers cleanly (and proves previous events were processed).
            srv.mention(10, "ok-t", "go", sender_id=21)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert core.find_thread_by_key("zulip-12", "unlisted") is None
            assert core.find_thread_by_key("zulip-11", "priv") is not None
            assert core.find_thread_by_key("zulip-10", "guest-t") is None
            assert core.find_thread_by_key("zulip-10", "ok-t") is not None
            # Guest message in an already-tracked topic is logged as passive context only.
            srv.mention(10, "ok-t", "guest note", sender_id=20)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "ok-t")) == 2
            )
            assert core.list_messages("zulip-10", "ok-t")[-1].addressed is False
            assert len(rt.calls) == 2


def test_inbound_early_dedup_ignores_deleted_and_comma_chunks_and_lazy_quote_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[StreamConfig(10, respond="mention")]) as (
            core,
            router,
            adapter,
            rt,
        ):
            m1 = srv.mention(10, "topic", "hello")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            thread = core.find_thread_by_key("zulip-10", "topic")
            assert thread is not None

            # Seed a deleted record (ext_id="9001") and a multi-chunk live record
            # (ext_id="9002,9003") directly in the thread log.
            with core._store.locked():
                del_msg = core._store.append_message(
                    "zulip-10", thread.id, "user", "deleted", ext_id="9001"
                )
                core._store.append_delete("zulip-10", thread.id, del_msg.id)
                core._store.append_message(
                    "zulip-10", thread.id, "agent", "bot reply", ext_id="9002,9003"
                )

            # Track `list_message_records` and `router.ingest_message` calls.
            list_calls = 0
            real_list = core.list_message_records

            def spy_list(*args: object, **kwargs: object) -> list[tuple[object, str]]:
                nonlocal list_calls
                list_calls += 1
                return real_list(*args, **kwargs)  # type: ignore[arg-type]

            ingest_ids: list[str] = []
            real_ingest = router.ingest_message

            def spy_ingest(*args: object, **kwargs: object) -> object:
                ingest_ids.append(str(kwargs.get("ext_id", "")))
                return real_ingest(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(core, "list_message_records", spy_list)
            monkeypatch.setattr(router, "ingest_message", spy_ingest)

            # 1. Exact live ext_id triggers O(1) early duplicate skip without listing
            #    records or calling `router.ingest_message`.
            adapter._ingest._handle_message(
                {
                    "id": m1,
                    "type": "stream",
                    "stream_id": 10,
                    "subject": "topic",
                    "sender_id": 11,
                    "sender_full_name": "Alice",
                    "content": "hello",
                },
                ["mentioned"],
                core,
                router,
            )
            assert list_calls == 0
            assert ingest_ids == []

            # 2. Deleted record with matching ext_id does NOT trigger early skip:
            #    explicit mention still re-enables `follow` and reaches `router.ingest_message`
            #    (whose final locked duplicate check prevents adding a duplicate message).
            core.update_thread_by_id("zulip-10", thread.id, follow=False)
            before_count = len(real_list("zulip-10", "topic"))
            adapter._ingest._handle_message(
                {
                    "id": 9001,
                    "type": "stream",
                    "stream_id": 10,
                    "subject": "topic",
                    "sender_id": 11,
                    "sender_full_name": "Alice",
                    "content": "@**AgentKitChat Bot|5** ping deleted id",
                },
                ["mentioned"],
                core,
                router,
            )
            assert list_calls == 0
            assert ingest_ids == ["9001"]
            reloaded = core.find_thread_by_key("zulip-10", "topic")
            assert reloaded is not None and reloaded.follow is True
            assert len(real_list("zulip-10", "topic")) == before_count

            # 3. Comma-separated ext_id component ("9002" in "9002,9003") does NOT trigger
            #    early skip: reaches `router.ingest_message` (and final locked check guards it).
            core.update_thread_by_id("zulip-10", thread.id, follow=False)
            adapter._ingest._handle_message(
                {
                    "id": 9002,
                    "type": "stream",
                    "stream_id": 10,
                    "subject": "topic",
                    "sender_id": 11,
                    "sender_full_name": "Alice",
                    "content": "@**AgentKitChat Bot|5** ping chunk id",
                },
                ["mentioned"],
                core,
                router,
            )
            assert list_calls == 0
            assert ingest_ids == ["9001", "9002"]
            reloaded = core.find_thread_by_key("zulip-10", "topic")
            assert reloaded is not None and reloaded.follow is True
            assert len(real_list("zulip-10", "topic")) == before_count

            # 4. Quote-reply to a bot message NOT in `_sent_ts` still triggers via lazy
            #    history load (even when referencing a chunk ID of a multi-chunk bot reply).
            assert not adapter._state.is_known_bot_message(9003)
            wakes_before = len(rt.calls)
            adapter._ingest._handle_message(
                {
                    "id": 9010,
                    "type": "stream",
                    "stream_id": 10,
                    "subject": "topic",
                    "sender_id": 11,
                    "sender_full_name": "Alice",
                    "content": (
                        "@_**AgentKitChat Bot|5** "
                        "[said](https://z.example/#narrow/near/9003):\n"
                        "```quote\nbot reply\n```\nfollow-up"
                    ),
                },
                [],
                core,
                router,
            )
            assert list_calls == 1
            assert ingest_ids == ["9001", "9002", "9010"]
            assert srv.wait_for(lambda: len(rt.calls) == wakes_before + 1)
            assert "follow-up" in rt.calls[-1][1]

            # 5. Normal non-quote-reply message does NOT call `list_message_records`.
            adapter._ingest._handle_message(
                {
                    "id": 9011,
                    "type": "stream",
                    "stream_id": 10,
                    "subject": "topic",
                    "sender_id": 11,
                    "sender_full_name": "Alice",
                    "content": "ordinary chatter",
                },
                [],
                core,
                router,
            )
            assert list_calls == 1
            assert ingest_ids == ["9001", "9002", "9010", "9011"]
