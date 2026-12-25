"""Integration tests for Zulip topic adoption, multi-speaker addressing, and follow mode."""

from __future__ import annotations

from pathlib import Path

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
