"""Integration tests for Zulip topic adoption, multi-speaker addressing, and follow mode."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from support.chat import chat
from support.zulip_server import FakeZulipServer

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat.zulip import StreamConfig, ZulipAdapter


@contextmanager
def _running_zulip(
    tmp_path: Path,
    srv: FakeZulipServer,
    *,
    streams: list[int | StreamConfig],
    runtime: MockRuntime | None = None,
    allowed_user_ids: list[int] | None = None,
    allow_guests: bool = False,
    adopt_history: int = 30,
) -> Generator[tuple[Core, Router, ZulipAdapter, MockRuntime]]:
    rt = runtime if runtime is not None else MockRuntime()
    adapter = ZulipAdapter(
        credentials=srv.credentials,
        streams=streams,
        allowed_user_ids=allowed_user_ids,
        allow_guests=allow_guests,
        adopt_history=adopt_history,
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

        with _running_zulip(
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
            srv.add_message(
                10,
                "deploy",
                "@**AgentKitChat Bot|5** summarize status",
                sender_id=12,
                flags=["mentioned"],
            )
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
            srv.add_message(
                10,
                "deploy",
                "@**AgentKitChat Bot|5** bot ping",
                sender_id=13,
                flags=["mentioned"],
            )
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


def test_follow_mode_wakes_without_typing_flash_and_all_topics(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "team")
        srv.add_stream(20, "bot-inbox")
        srv.add_user(11, "Alice")

        with _running_zulip(
            tmp_path,
            srv,
            streams=[
                StreamConfig(10, respond="all", all_topics=False),
                StreamConfig(20, respond="all", all_topics=True),
            ],
        ) as (core, _, adapter, rt):
            # Unadopted topic in `all_topics=False` does not wake on plain chatter.
            srv.add_message(10, "chat", "humans only", sender_id=11)
            # Explicit mention adopts `chat`; typing is allowed on mention wakes.
            srv.add_message(
                10,
                "chat",
                "@**AgentKitChat Bot|5** join",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            adapter.set_busy("zulip-10", "chat", True)
            assert srv.wait_for(lambda: (10, "chat", "start") in srv.typing_events)
            adapter.set_busy("zulip-10", "chat", False)
            assert srv.wait_for(lambda: (10, "chat", "stop") in srv.typing_events)
            typing_before = len(srv.typing_events)

            # Follow-up non-mention in joined `respond="all"` topic wakes agent,
            # but suppresses typing indicator to prevent phantom flashes!
            srv.add_message(10, "chat", "Alice talking to Bob", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            adapter.set_busy("zulip-10", "chat", True)
            adapter.set_busy("zulip-10", "chat", False)
            assert len(srv.typing_events) == typing_before

            # Unadopted topic in `all_topics=True` adopts immediately on plain message.
            srv.add_message(20, "inbox-item", "please triage this", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            assert core.find_thread_by_key("zulip-20", "inbox-item") is not None


def test_guests_allowlist_dms_and_private_streams_enforced(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "public-ch", invite_only=False)
        srv.add_stream(11, "explicit-secret", invite_only=True)
        srv.add_stream(12, "unlisted-secret", invite_only=True)
        srv.add_user(20, "Guest User", is_guest=True)
        srv.add_user(21, "Member User", is_guest=False)

        with _running_zulip(tmp_path, srv, streams=[10, 11]) as (core, _, adapter, rt):
            # Explicitly listed private stream is allowed; unlisted private stream is excluded.
            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-11"]
            srv.add_message(
                12,
                "unlisted",
                "@**AgentKitChat Bot|5** hidden",
                sender_id=21,
                flags=["mentioned"],
            )
            # Explicitly allowlisted private stream wakes normally.
            srv.add_message(
                11,
                "priv",
                "@**AgentKitChat Bot|5** secret",
                sender_id=21,
                flags=["mentioned"],
            )
            # DM message remains ignored.
            srv.add_message(
                10,
                "",
                "@**AgentKitChat Bot|5** dm",
                sender_id=21,
                flags=["mentioned"],
                msg_type="private",
            )
            # Guest cannot trigger by default.
            srv.add_message(
                10,
                "guest-t",
                "@**AgentKitChat Bot|5** hi",
                sender_id=20,
                flags=["mentioned"],
            )
            # Non-guest member triggers cleanly (and proves previous events were processed).
            srv.add_message(
                10,
                "ok-t",
                "@**AgentKitChat Bot|5** go",
                sender_id=21,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert core.find_thread_by_key("zulip-12", "unlisted") is None
            assert core.find_thread_by_key("zulip-11", "priv") is not None
            assert core.find_thread_by_key("zulip-10", "guest-t") is None
            assert core.find_thread_by_key("zulip-10", "ok-t") is not None
            # Guest message in an already-tracked topic is logged as passive context only.
            srv.add_message(
                10,
                "ok-t",
                "@**AgentKitChat Bot|5** guest note",
                sender_id=20,
                flags=["mentioned"],
            )
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "ok-t")) == 2
            )
            assert core.list_messages("zulip-10", "ok-t")[-1].addressed is False
            assert len(rt.calls) == 2
