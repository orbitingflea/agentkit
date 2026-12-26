"""Tests for `Router` subscriptions, wake-ups, cursors, rebuilds, and busy state."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from support.chat import (
    RecordingAdapter,
    chat,
    cursor_of,
    is_msg_id,
    last_prompt_id,
    thread_id_for,
)
from support.cli import run_t3_cli

from agentkit.chat import MockAdapter, MockRuntime, SessionInvalidError
from agentkit.chat._rpc import send_command
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.router import DEFAULT_SYSTEM_PROMPT
from agentkit.chat.t3code import T3Bridge


def test_unsubscribed_thread_spawns_session_and_advances_after_turn(
    tmp_path: Path,
) -> None:
    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hi")
        m1_id = core.list_messages("p1", "k1")[0].id
        assert is_msg_id(m1_id, 1)
        assert [
            s.session_id for s in router.subscribers_of(thread_id_for(core, "k1"))
        ] == ["sess-1"]
        assert cursor_of(router, core, "k1", "sess-1") == m1_id
        router.on_message("p1", "k1", "again")
        m2_id = core.list_messages("p1", "k1")[1].id
        assert [call[:2] for call in runtime.calls] == [
            ("sess-1", f"[{m1_id}] hi"),
            ("sess-1", f"[{m2_id}] again"),
        ]
        assert runtime.started == [("sess-1", DEFAULT_SYSTEM_PROMPT)]


def test_many_subscribers_wake_with_cross_session_deltas(tmp_path: Path) -> None:
    def on_turn(sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if sid == "ext" and prompt.endswith("question"):
            send_command(
                env[ENV_SOCKET],
                env[ENV_TOKEN],
                "post",
                {"text": "ext says", "after": last_prompt_id(prompt)},
            )

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hi")
        m1_id = core.list_messages("p1", "k1")[0].id
        project, thread, sub = router.subscribe("ext", "k1")
        assert (project, thread.key, sub.cursor_msg_id) == ("p1", "k1", m1_id)
        assert router.subscribe("ext", thread.id)[2] == sub

        router.on_message("p1", "k1", "question")
        msgs = core.list_messages("p1", "k1")
        m2_id, m3_id = msgs[1].id, msgs[2].id
        # Both subscribers wake for `question`; `ext` posts `ext says`.
        q_calls = dict(call[:2] for call in runtime.calls[1:])
        assert q_calls["ext"] == f"[{m2_id}] question"
        assert m2_id in q_calls["sess-1"]
        # Own posts never come back; `ext` cursor advances past its own post.
        assert cursor_of(router, core, "k1", "ext") == m3_id
        router.on_message("p1", "k1", "next")
        m4_id = core.list_messages("p1", "k1")[3].id
        next_calls = dict(call[:2] for call in runtime.calls[-2:])
        assert next_calls["ext"] == f"[{m4_id}] next"
        assert m4_id in next_calls["sess-1"]
        # `sess-1` saw `ext says` either on `question` or on `next`.
        s1_prompts = "\n".join(p for sid, p, _ in runtime.calls[1:] if sid == "sess-1")
        assert f"[{m3_id}] agent: ext says" in s1_prompts
        assert cursor_of(router, core, "k1", "sess-1") == m4_id


def test_failed_turn_keeps_cursor_and_redelivers(tmp_path: Path) -> None:
    fail = {"armed": False}

    def on_turn(_sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if fail["armed"]:
            fail["armed"] = False
            raise RuntimeError("turn broke")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "one")
        m1_id = core.list_messages("p1", "k1")[0].id
        fail["armed"] = True
        with pytest.raises(RuntimeError, match="turn broke"):
            router.on_message("p1", "k1", "two")
        assert cursor_of(router, core, "k1", "sess-1") == m1_id
        router.on_message("p1", "k1", "three")
        msgs = core.list_messages("p1", "k1")
        m2_id, m3_id = msgs[1].id, msgs[2].id
        assert runtime.calls[-1][1] == f"[{m2_id}] two\n\n[{m3_id}] three"
        assert cursor_of(router, core, "k1", "sess-1") == m3_id


def test_cold_rebuild_moves_every_subscription(tmp_path: Path) -> None:
    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("expire"):
            raise SessionInvalidError("gone")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hi")
        m1_id = core.list_messages("p1", "k1")[0].id
        router.on_message("p1", "k2", "other")
        router.unsubscribe("sess-2", "k2")
        router.subscribe("sess-1", "k2")
        cursor_k2 = cursor_of(router, core, "k2", "sess-1")
        router.on_message("p1", "k1", "expire")
        m2_id = core.list_messages("p1", "k1")[1].id
        # The wake-up names its thread because sess-1 holds two subscriptions.
        assert runtime.calls[-2][:2] == (
            "sess-1",
            f"[thread {thread_id_for(core, 'k1')}] [{m2_id}] expire",
        )
        assert runtime.calls[-1][0] == "sess-3"
        assert runtime.calls[-1][1].endswith(
            f"Recent messages:\n[{m1_id}] user: hi\n\n"
            f"[thread {thread_id_for(core, 'k1')}] [{m2_id}] expire"
        )
        assert router.subscriptions_for("sess-1") == []
        assert {s.thread_id for s in router.subscriptions_for("sess-3")} == {
            thread_id_for(core, "k1"),
            thread_id_for(core, "k2"),
        }
        assert cursor_of(router, core, "k2", "sess-3") == cursor_k2
        assert cursor_of(router, core, "k1", "sess-3") == m2_id


def test_commands_need_a_thread_unless_one_subscription(tmp_path: Path) -> None:
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "a")
        router.on_message("p1", "k2", "b")
        k1_m1 = core.list_messages("p1", "k1")[0].id
        k2_m1 = core.list_messages("p1", "k2")[0].id
        run = router.dispatch_command
        with pytest.raises(ValueError, match="post needs --thread"):
            run("ext", "post", {"text": "x", "after": k1_m1})
        with pytest.raises(ValueError, match="not subscribed to thread 'k1'"):
            run("ext", "post", {"text": "x", "thread": "k1", "after": k1_m1})
        assert run("ext", "subscribe", {"thread": "k1"}) == {
            "thread_id": thread_id_for(core, "k1"),
            "key": "k1",
        }
        k1_post = run("ext", "post", {"text": "one", "after": k1_m1})
        assert is_msg_id(k1_post["msg_id"], 2)
        assert run("ext", "thread-id", {}) == {"thread_id": thread_id_for(core, "k1")}
        run("ext", "subscribe", {"thread": "k2"})
        for cmd in ("post", "edit", "update-thread", "thread-id", "unsubscribe"):
            with pytest.raises(ValueError, match="needs --thread"):
                run(
                    "ext",
                    cmd,
                    {"text": "x", "msg_id": k1_post["msg_id"], "status": "done"},
                )
        k2_post = run("ext", "post", {"text": "two", "thread": "k2", "after": k2_m1})
        k2_m2 = k2_post["msg_id"]
        assert is_msg_id(k2_m2, 2)
        run("ext", "edit", {"msg_id": k2_m2, "text": "2", "thread": "k2"})
        run("ext", "update-thread", {"status": "done", "thread": "k2"})
        assert core.read("p1", "k2") == f"[{k2_m1}] user: b\n[{k2_m2}] agent: 2"
        with pytest.raises(ValueError, match="--channel needs --thread"):
            run("ext", "unsubscribe", {"channel": "p1"})
        assert run("ext", "unsubscribe", {"thread": "k2"}) == {"unsubscribed": True}
        assert run("ext", "unsubscribe", {}) == {"unsubscribed": True}
        assert router.session("ext") is None
        assert run("ext", "unsubscribe", {"thread": "k1"}) == {"unsubscribed": False}
        with pytest.raises(ValueError, match="subscribe needs a session ID"):
            run(None, "subscribe", {"thread": "k1"})
        # Posts by `ext` while unsubscribed from k1 left sess-1's cursor alone.
        assert cursor_of(router, core, "k1", "sess-1") == k1_m1


def test_bind_thread_stays_idempotent_after_other_subscriptions(
    tmp_path: Path,
) -> None:
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router):
        router.bind_thread("p1", "k1", "s1")
        router.on_message("p1", "k2", "hi")
        router.subscribe("s1", "k2")
        assert router.bind_thread("p1", "k1", "s1").key == "k1"
        with pytest.raises(ValueError, match="session_id already bound"):
            router.bind_thread("p1", "k3", "s1")


def test_busy_shows_while_any_subscriber_works(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        router.on_message("p1", "k1", "hi")
        router.subscribe("ext", "k1")
        router.set_session_busy("sess-1", True)
        router.set_session_busy("ext", True)
        router.set_session_busy("sess-1", False)
        assert adapter.busy == [("p1", "k1", True)]
        router.set_session_busy("ext", False)
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1", False)]
        # A late `busy=False` after unsubscribing still clears the thread.
        router.set_session_busy("ext", True)
        router.unsubscribe("ext", "k1")
        assert adapter.busy[-1] == ("p1", "k1", False)
        router.set_session_busy("ext", False)
        assert len(adapter.busy) == 4


def test_t3_cli_external_session_subscribes_posts_and_unsubscribes(
    tmp_path: Path, sock: Path
) -> None:
    runtime = MockRuntime()
    cli = ["--socket", str(sock)]
    with (
        chat(tmp_path, MockAdapter(), runtime) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "yo")
        k1_m1 = core.list_messages("p1", "k1")[0].id
        k2_m1 = core.list_messages("p1", "k2")[0].id

        def run(*args: str, thread_id: str | None = "t3-ext") -> tuple[int, str, str]:
            res = run_t3_cli([*cli, *args], thread_id=thread_id)
            return res.returncode, res.stdout, res.stderr

        assert run("subscribe", "k1", thread_id=None)[0] == 2
        assert run("post", "--after", k1_m1, "x") == (
            1,
            "",
            "agentkit chat t3: unknown T3 thread: 't3-ext'\n",
        )
        assert run("subscribe", "k1") == (0, f"{thread_id_for(core, 'k1')}\n", "")
        code, out, err = run("post", "--after", k1_m1, "from ext")
        assert (code, err) == (0, "") and is_msg_id(out.strip(), 2)
        code, _, err = run("post", "--thread", "k2", "--after", k2_m1, "nope")
        assert code == 1 and "not subscribed to thread 'k2'" in err
        assert run("post", "--channel", "p1", "x")[0] == 2
        assert run("subscribe", "k2")[0] == 0
        code, out, err = run("post", "--thread", "k2", "--after", k2_m1, "hey")
        assert (code, err) == (0, "") and is_msg_id(out.strip(), 2)
        router.on_message("p1", "k1", "ping")
        ping_id = core.list_messages("p1", "k1")[-1].id
        assert ("t3-ext", f"[thread {thread_id_for(core, 'k1')}] [{ping_id}] ping") in [
            call[:2] for call in runtime.calls[-2:]
        ]
        assert run("unsubscribe", "k2") == (0, "", "")
        assert run("unsubscribe") == (0, "", "")
        assert router.session("t3-ext") is None
        code, _, err = run("open-thread", "--subscribe", "--title", "T", "x")
        assert code == 1 and "unknown T3 thread" in err


def test_router_notify_session_filters_by_thread_ids(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = core.find_thread_by_key("p1", "k1")
        assert t1 is not None
        t2, _, _, _ = core.receive("p1", "k2", "two")
        router.subscribe("sess-1", t2.id)

        router.notify_session("sess-1", "all threads")
        assert [key for _, key, _ in adapter.notices] == ["k1", "k2"]

        adapter.notices.clear()
        router.notify_session("sess-1", "only t2", thread_ids={t2.id})
        assert adapter.notices == [("p1", "k2", "only t2")]

        adapter.notices.clear()
        router.notify_session("sess-1", "none", thread_ids=())
        assert adapter.notices == []

        router.notify_session("sess-1", "unknown", thread_ids={"missing-id"})
        assert adapter.notices == []

        with pytest.raises(TypeError, match="not str"):
            router.notify_session("sess-1", "bad", thread_ids=t1.id)

    with pytest.raises(RuntimeError, match="closed"):
        router.notify_session("sess-1", "after close", thread_ids={t1.id})
