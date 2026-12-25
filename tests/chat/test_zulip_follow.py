"""Integration tests for Zulip per-topic follow/mute and empty-topic mention-only rules."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from support.chat import last_prompt_id
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat import Core, MockRuntime
from agentkit.chat._rpc import send_command
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat._zulip_events import RealmState
from agentkit.chat._zulip_typing import TypingManager
from agentkit.chat.zulip import StreamConfig


def test_named_topic_follow_mute_and_auto_reenable_on_mention_or_quote(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "team")
        srv.add_user(11, "Alice")
        srv.add_user(12, "Guest", is_guest=True)
        srv.add_user(13, "CI Bot", is_bot=True)

        core_ref: list[Core] = []
        observed_follow_on_turn: list[bool] = []
        turns_done = 0

        def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
            nonlocal turns_done
            t = core_ref[0].find_thread_by_key("zulip-10", "deploy")
            assert t is not None
            observed_follow_on_turn.append(t.follow)
            if "start work" in prompt:
                send_command(
                    env[ENV_SOCKET],
                    env[ENV_TOKEN],
                    "post",
                    {"text": "On it.", "after": last_prompt_id(prompt)},
                )
            elif "human chatter" in prompt:
                send_command(
                    env[ENV_SOCKET],
                    env[ENV_TOKEN],
                    "update-thread",
                    {"follow": False},
                )
            turns_done += 1

        rt = MockRuntime(on_turn=on_turn)
        with running(tmp_path, srv, streams=[10], runtime=rt) as (
            core,
            router,
            adapter,
            _,
        ):
            core_ref.append(core)
            # Bare stream ID defaults to respond="all", all_topics=False.
            srv.add_message(10, "deploy", "unadopted plain chat", sender_id=11)
            srv.mention(10, "deploy", "start work")
            assert srv.wait_for(lambda: turns_done == 1)
            bot_msg_id = srv.sent_messages[-1]["id"]
            t = core.find_thread_by_key("zulip-10", "deploy")
            assert t is not None and (t.status, t.follow) == ("open", True)

            # Follow-up non-mention wakes with typing suppressed; agent mutes via CLI IPC.
            adapter.set_busy("zulip-10", "deploy", True)
            assert srv.wait_for(lambda: (10, "deploy", "start") in srv.typing_events)
            adapter.set_busy("zulip-10", "deploy", False)
            assert srv.wait_for(lambda: (10, "deploy", "stop") in srv.typing_events)
            typing_before = len(srv.typing_events)

            srv.add_message(10, "deploy", "human chatter", sender_id=11)
            assert srv.wait_for(lambda: turns_done == 2)
            adapter.set_busy("zulip-10", "deploy", True)
            adapter.set_busy("zulip-10", "deploy", False)
            assert len(srv.typing_events) == typing_before

            # Thread stays open and subscribed, with follow=False.
            t = core.find_thread_by_key("zulip-10", "deploy")
            assert t is not None and (t.status, t.follow) == ("open", False)
            assert router.subscribers_of(t.id) != []

            # While muted, non-mentions and ineligible mentions log passively with no wake.
            srv.add_message(10, "deploy", "still muted note", sender_id=11)
            srv.mention(10, "deploy", "guest ping", sender_id=12)
            srv.mention(10, "deploy", "bot ping", sender_id=13)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "deploy")) == 7
            )
            tail = core.list_messages("zulip-10", "deploy")[-3:]
            assert [m.addressed for m in tail] == [False, False, False]
            assert len(rt.calls) == 2
            t = core.find_thread_by_key("zulip-10", "deploy")
            assert t is not None and t.follow is False

            # Eligible @mention automatically sets follow=True before ingest/wake.
            srv.mention(10, "deploy", "back to you")
            assert srv.wait_for(lambda: turns_done == 3)
            assert observed_follow_on_turn == [True, True, True]
            assert "still muted note" in rt.calls[2][1]
            assert "back to you" in rt.calls[2][1]

            # Subsequent plain message follows again!
            srv.add_message(10, "deploy", "follow again", sender_id=11)
            assert srv.wait_for(lambda: turns_done == 4)
            assert "follow again" in rt.calls[3][1]

            # Mute again and verify quote-reply to bot also re-enables follow=True.
            sess = router.session("sess-1")
            assert sess is not None
            sess.update_thread(follow=False)
            srv.add_message(10, "deploy", "quiet while muted 2", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "deploy")) == 10
            )
            assert len(rt.calls) == 4

            srv.add_message(
                10,
                "deploy",
                f"@_**AgentKitChat Bot|5** [said]({srv.url}/#narrow/near/{bot_msg_id}):\n"
                "```quote\nOn it.\n```\nquote wake",
                sender_id=11,
                flags=[],
            )
            assert srv.wait_for(lambda: turns_done == 5)
            assert observed_follow_on_turn == [True, True, True, True, True]
            assert "quiet while muted 2" in rt.calls[4][1]
            assert "quote wake" in rt.calls[4][1]
            srv.add_message(10, "deploy", "follows after quote", sender_id=11)
            assert srv.wait_for(lambda: turns_done == 6)

            # Mute once more before restart to verify follow=False persists on disk.
            sess.update_thread(follow=False)

        # Restart adapter against same data_dir: muted state survives restart.
        rt2 = MockRuntime()
        with running(tmp_path, srv, streams=[10], runtime=rt2) as (core2, _, _, _):
            t2 = core2.find_thread_by_key("zulip-10", "deploy")
            assert t2 is not None and t2.follow is False
            before_n = len(core2.list_messages("zulip-10", "deploy"))
            srv.add_message(10, "deploy", "plain after restart", sender_id=11)
            assert srv.wait_for(
                lambda: len(core2.list_messages("zulip-10", "deploy")) == before_n + 1
            )
            assert core2.list_messages("zulip-10", "deploy")[-1].addressed is False
            assert rt2.calls == []


def test_empty_topic_always_requires_mention_or_quote_even_with_all_topics(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(empty_topic_display_name="No Topic") as srv:
        srv.add_stream(10, "lobby")
        srv.add_user(11, "Alice")

        with running(
            tmp_path,
            srv,
            streams=[StreamConfig(10, respond="all", all_topics=True)],
        ) as (core, router, _, rt):
            # Plain messages in empty/default topic variants never auto-adopt even with all_topics=True.
            srv.add_message(10, "", "plain empty", sender_id=11)
            srv.add_message(10, "no topic", "plain lower", sender_id=11)
            srv.add_message(10, "NO TOPIC", "plain upper", sender_id=11)
            srv.add_message(10, "\u2714 no topic", "plain resolved", sender_id=11)

            # Named topic in the same all_topics=True stream auto-adopts immediately.
            srv.add_message(10, "named", "auto adopt named", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-10", "named") is not None
            assert core.find_thread_by_key("zulip-10", "No Topic") is None
            assert core.find_thread_by_key("zulip-10", "\u2714 no topic") is None

            # Explicit @mention adopts the empty/default topic.
            srv.mention(10, "", "hello lobby")
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            t_empty = core.find_thread_by_key("zulip-10", "No Topic")
            assert t_empty is not None and (t_empty.status, t_empty.follow) == (
                "open",
                True,
            )

            # Bot posts so we can test quote-reply waking the empty/default topic.
            sess = router.session("sess-2")
            assert sess is not None
            m_id = core.list_messages("zulip-10", "No Topic")[-1].id
            sess.post("Hi lobby.", after=m_id)
            bot_ext_id = srv.sent_messages[-1]["id"]

            # Follow-up plain messages (empty or case variant) stay passive (addressed=False, no wake).
            before_empty = len(core.list_messages("zulip-10", "No Topic"))
            srv.add_message(10, "", "just chatting", sender_id=11)
            srv.add_message(10, "no topic", "more chatting", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "No Topic"))
                == before_empty + 2
            )
            tail = core.list_messages("zulip-10", "No Topic")[-2:]
            assert [m.addressed for m in tail] == [False, False]
            assert len(rt.calls) == 2

            # Quote-reply to bot wakes the empty/default topic with passive context included.
            srv.add_message(
                10,
                "NO TOPIC",
                f"@_**AgentKitChat Bot|5** [said]({srv.url}/#narrow/near/{bot_ext_id}):\n"
                "```quote\nHi lobby.\n```\nquestion for bot",
                sender_id=11,
                flags=[],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            assert "just chatting" in rt.calls[2][1]
            assert "question for bot" in rt.calls[2][1]

            # Resolved empty topic also requires explicit mention and stays passive on plain messages.
            srv.mention(10, "\u2714 No Topic", "check resolved")
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            before_res = len(core.list_messages("zulip-10", "\u2714 No Topic"))
            srv.add_message(10, "\u2714 no topic", "resolved chatter", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "\u2714 No Topic"))
                == before_res + 1
            )
            assert (
                core.list_messages("zulip-10", "\u2714 No Topic")[-1].addressed is False
            )
            assert len(rt.calls) == 4


def test_done_and_muted_topic_reopens_and_resumes_follow_on_mention(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "team")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10]) as (core, router, _, rt):
            srv.mention(10, "task", "start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            sess = router.session("sess-1")
            assert sess is not None
            sess.update_thread(status="done", follow=False)

            # Plain message neither wakes, reopens, nor unmutes.
            srv.add_message(10, "task", "side comment", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "task")) == 2
            )
            t = core.find_thread_by_key("zulip-10", "task")
            assert t is not None and (t.status, t.follow) == ("done", False)
            assert len(rt.calls) == 1

            # Eligible @mention re-enables follow=True AND reopens status="open".
            srv.mention(10, "task", "reopen please")
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            t = core.find_thread_by_key("zulip-10", "task")
            assert t is not None and (t.status, t.follow) == ("open", True)

            # Plain follow-up now wakes again.
            srv.add_message(10, "task", "one more detail", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 3)


def test_typing_starts_mid_run_on_mention_or_quote_and_survives_follow_ups(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "team")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10]) as (core, router, adapter, rt):
            m_init = srv.mention(10, "deploy", "join")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            adapter.set_busy("zulip-10", "deploy", True)
            assert srv.wait_for(lambda: (10, "deploy", "start") in srv.typing_events)
            sess = router.session("sess-1")
            assert sess is not None
            first_msg = core.list_messages("zulip-10", "deploy")[-1].id
            sess.post("Joined.", after=first_msg)
            bot_msg_id = srv.sent_messages[-1]["id"]
            adapter.set_busy("zulip-10", "deploy", False)
            assert srv.wait_for(lambda: srv.typing_events[-1] == (10, "deploy", "stop"))

            before_mid_mention = len(srv.typing_events)
            srv.add_message(10, "deploy", "checking logs", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            adapter.set_busy("zulip-10", "deploy", True)
            assert len(srv.typing_events) == before_mid_mention

            srv.mention(10, "deploy", "are you working on it?")
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            assert srv.wait_for(
                lambda: (10, "deploy", "start")
                in srv.typing_events[before_mid_mention:]
            )
            srv.add_message(10, "deploy", "extra unmentioned context", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            adapter.set_busy("zulip-10", "deploy", False)
            assert srv.wait_for(
                lambda: (10, "deploy", "stop") in srv.typing_events[before_mid_mention:]
            )

            before_plain = len(srv.typing_events)
            srv.add_message(10, "deploy", "purely unmentioned next turn", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 5)
            adapter.set_busy("zulip-10", "deploy", True)
            adapter.set_busy("zulip-10", "deploy", False)
            assert len(srv.typing_events) == before_plain

            before_quote = len(srv.typing_events)
            srv.add_message(10, "deploy", "another plain wake", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 6)
            adapter.set_busy("zulip-10", "deploy", True)
            assert len(srv.typing_events) == before_quote
            srv.add_message(
                10,
                "deploy",
                f"@_**AgentKitChat Bot|5** [said]({srv.url}/#narrow/near/{bot_msg_id}):\n"
                "```quote\nJoined.\n```\nplease check this",
                sender_id=11,
                flags=[],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 7)
            assert srv.wait_for(
                lambda: (10, "deploy", "start") in srv.typing_events[before_quote:]
            )
            adapter.set_busy("zulip-10", "deploy", False)
            assert srv.wait_for(
                lambda: (10, "deploy", "stop") in srv.typing_events[before_quote:]
            )

            before_race = len(srv.typing_events)
            srv.mention(10, "deploy", "look at this")
            assert srv.wait_for(lambda: len(rt.calls) == 8)
            srv.add_message(10, "deploy", "pasted traceback", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 9)
            adapter.set_busy("zulip-10", "deploy", True)
            assert srv.wait_for(
                lambda: (10, "deploy", "start") in srv.typing_events[before_race:]
            )
            before_ack = len(srv.typing_events)
            adapter.send("zulip-10", "deploy", "Checking now.")
            assert srv.wait_for(
                lambda: (10, "deploy", "stop") in srv.typing_events[before_ack:]
            )
            assert srv.wait_for(
                lambda: (10, "deploy", "start") in srv.typing_events[before_ack:],
                timeout=3.0,
            )
            adapter.set_busy("zulip-10", "deploy", False)
            assert srv.wait_for(lambda: srv.typing_events[-1] == (10, "deploy", "stop"))

            before_rename = len(srv.typing_events)
            srv.add_message(10, "deploy", "plain before rename", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 10)
            adapter.set_busy("zulip-10", "deploy", True)
            assert len(srv.typing_events) == before_rename
            srv.update_topic(
                [m_init], 10, "deploy", "deploy-v2", propagate_mode="change_all"
            )
            assert srv.wait_for(
                lambda: core.find_thread_by_key("zulip-10", "deploy-v2") is not None
            )
            srv.mention(10, "deploy-v2", "ping renamed")
            assert srv.wait_for(lambda: len(rt.calls) == 11)
            assert srv.wait_for(
                lambda: (10, "deploy-v2", "start") in srv.typing_events[before_rename:]
            )
            adapter.set_busy("zulip-10", "deploy-v2", False)
            assert srv.wait_for(
                lambda: (10, "deploy-v2", "stop") in srv.typing_events[before_rename:]
            )


def test_typing_stops_after_inflight_start_and_resumes_quickly_on_30s_interval() -> (
    None
):
    events: list[tuple[int, str, str]] = []
    start_entered = threading.Event()
    release_start = threading.Event()
    stop_seen = threading.Event()
    resumed = threading.Event()
    rename_stop_entered = threading.Event()
    release_rename_stop = threading.Event()
    renamed_started = threading.Event()

    class _FakeClient:
        def set_typing(
            self, stream_id: int, topic: str, op: str, *, timeout: float = 5.0
        ) -> None:
            _ = timeout
            events.append((stream_id, topic, op))
            if op == "start" and topic == "race" and not start_entered.is_set():
                start_entered.set()
                release_start.wait(timeout=5.0)
            elif op == "stop" and topic == "race":
                stop_seen.set()
            elif (
                op == "start"
                and topic == "slow"
                and events.count((10, "slow", "start")) >= 2
            ):
                resumed.set()
            elif op == "stop" and topic == "old-name":
                rename_stop_entered.set()
                release_rename_stop.wait(timeout=5.0)
            elif op == "start" and topic == "new-name":
                renamed_started.set()

    state = RealmState()
    state.apply_register({"server_typing_started_wait_period_milliseconds": 30_000})
    client: Any = _FakeClient()
    mgr = TypingManager(client, state)
    try:
        mgr.allow(10, "race")
        mgr.set_busy(10, "race", True)
        assert start_entered.wait(timeout=5.0)
        mgr.set_busy(10, "race", False)
        release_start.set()
        assert stop_seen.wait(timeout=5.0)
        assert events == [(10, "race", "start"), (10, "race", "stop")]

        mgr.allow(10, "slow")
        mgr.set_busy(10, "slow", True)
        deadline = threading.Event()
        for _ in range(50):
            if (10, "slow", "start") in events:
                break
            deadline.wait(0.02)
        assert (10, "slow", "start") in events
        with mgr.pause_for_send(10, "slow"):
            assert (10, "slow", "stop") in events
            assert not resumed.wait(timeout=0.1)
        assert resumed.wait(timeout=5.0)
        mgr.set_busy(10, "slow", False)

        mgr.allow(10, "old-name")
        mgr.set_busy(10, "old-name", True)
        for _ in range(50):
            if (10, "old-name", "start") in events:
                break
            deadline.wait(0.02)
        assert (10, "old-name", "start") in events

        def _pause_old() -> None:
            with mgr.pause_for_send(10, "old-name"):
                pass

        stop_thread = threading.Thread(target=_pause_old)
        stop_thread.start()
        assert rename_stop_entered.wait(timeout=5.0)
        mgr.rename(10, "old-name", "new-name")
        release_rename_stop.set()
        stop_thread.join(timeout=5.0)
        assert renamed_started.wait(timeout=5.0)
        mgr.set_busy(10, "new-name", False)

        state.apply_register({"server_typing_started_wait_period_milliseconds": 1_000})
        mgr.allow(10, "inflight")
        mgr.set_busy(10, "inflight", True)
        for _ in range(50):
            if (10, "inflight", "start") in events:
                break
            deadline.wait(0.02)
        inflight = lambda: [e for e in events if e[1] == "inflight"]
        assert inflight() == [(10, "inflight", "start")]
        with mgr.pause_for_send(10, "inflight"):
            assert inflight() == [(10, "inflight", "start"), (10, "inflight", "stop")]
            deadline.wait(1.2)
            assert inflight() == [(10, "inflight", "start"), (10, "inflight", "stop")]
        mgr.set_busy(10, "inflight", False)
        deadline.wait(0.1)
        assert inflight() == [(10, "inflight", "start"), (10, "inflight", "stop")]
    finally:
        release_start.set()
        release_rename_stop.set()
        mgr.close()
