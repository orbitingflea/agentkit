"""Tests for Core queries, SessionActions, notify, persisted sessions, and set_busy."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, is_msg_id, last_prompt_id

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    Router,
    SessionActions,
    SessionInvalidError,
    Thread,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat.testing import RecordingAdapter


def test_list_messages_limit_and_validation(tmp_path: Path) -> None:
    adapter = MockAdapter()
    runtime = MockRuntime()
    with chat(tmp_path, adapter, runtime) as (core, router):
        assert core.list_messages("p1", "missing") == []
        router.on_message("p1", "k1", "first")
        router.on_message("p1", "k1", "second")
        router.on_message("p1", "k1", "third")
        assert [m.text for m in core.list_messages("p1", "k1", limit=2)] == [
            "second",
            "third",
        ]
        for bad in (0, -1, True, False):
            with pytest.raises(ValueError, match="positive integer"):
                core.list_messages("p1", "k1", limit=bad)


def test_public_agent_actions_address_threads_by_key(tmp_path: Path) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "sibling")
        k1_m1 = core.list_messages("p1", "k1")[0].id
        k2_m1 = core.list_messages("p1", "k2")[0].id

        k1_m2 = core.post("p1", "k1", "draft")
        assert is_msg_id(k1_m2, 2)
        core.edit("p1", "k1", k1_m2, "final")
        assert [(m.key, m.text) for m in adapter.messages] == [("k1", "final")]
        assert [(e.key, e.msg_id) for e in adapter.edits] == [("k1", "m-1")]
        with pytest.raises(ValueError, match="Unknown message id"):
            core.edit("p1", "k1", "m-99", "nope")
        with pytest.raises(ValueError, match="non-agent"):
            core.edit("p1", "k1", k1_m1, "tamper")

        assert core.read("p1", "k1") == f"[{k1_m1}] user: hi\n[{k1_m2}] agent: final"
        assert core.read("p1", "k1", limit=1) == f"[{k1_m2}] agent: final"
        assert core.read("p1", "k1", target_key="k2") == f"[{k2_m1}] user: sibling"
        with pytest.raises(ValueError, match="Unknown thread: 'nope'"):
            core.read("p1", "k1", target_key="nope")
        with pytest.raises(ValueError, match="positive integer"):
            core.read("p1", "k1", limit=0)
        with pytest.raises(TypeError, match="target_key must be a string"):
            core.read("p1", "k1", target_key=cast(Any, 7))

        core.update_thread("p1", "k1", status="done")
        assert {t.key: t.status for t in core.list_threads("p1")}["k1"] == "done"
        core.update_thread("p1", "k1", follow=False)
        t_k1 = core.find_thread_by_key("p1", "k1")
        assert t_k1 is not None and (t_k1.status, t_k1.follow) == ("done", False)
        core.update_thread("p1", "k1", status="open")
        t_k1 = core.find_thread_by_key("p1", "k1")
        assert t_k1 is not None and (t_k1.status, t_k1.follow) == ("open", False)
        core.update_thread("p1", "k1", status="done", follow=True)
        t_k1 = core.find_thread_by_key("p1", "k1")
        assert t_k1 is not None and (t_k1.status, t_k1.follow) == ("done", True)
        core.update_thread("p1", "k1", status="open")
        with pytest.raises(ValueError, match="status or follow"):
            core.update_thread("p1", "k1")
        with pytest.raises(ValueError, match="Invalid status"):
            core.update_thread("p1", "k1", status=cast(Any, "archived"))
        with pytest.raises(TypeError, match="follow must be a bool"):
            core.update_thread("p1", "k1", follow=cast(Any, "off"))

        with pytest.raises(TypeError, match="text must be a string"):
            core.post("p1", "k1", cast(Any, None))
        with pytest.raises(TypeError, match="msg_id must be a string"):
            core.edit("p1", "k1", cast(Any, 2), "x")

        assert core.on_rename("p1", "k1", "k1-new") is True
        assert is_msg_id(core.post("p1", "k1-new", "after rename"), 3)
        assert adapter.messages[-1].key == "k1-new"
        for call in (
            lambda: core.post("p1", "k1", "x"),
            lambda: core.edit("p1", "k1", k1_m2, "x"),
            lambda: core.read("p1", "k1"),
            lambda: core.update_thread("p1", "k1", status="done"),
        ):
            with pytest.raises(ValueError, match="Unknown thread key: 'k1'"):
                call()
        assert len(adapter.messages) == 2


def test_session_actions_stay_bound_to_thread_across_rename_and_key_reuse(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi A")
        session = router.session("sess-1")
        assert isinstance(session, SessionActions)
        assert not hasattr(session, "id")
        assert isinstance(session.thread_id, str) and session.thread_id
        with pytest.raises(AttributeError):
            cast(Any, session).thread_id = "other"
        assert not hasattr(session, "__dict__")
        assert router.session("sess-404") is None
        assert router.session("") is None
        with pytest.raises(TypeError, match="session_id must be a string"):
            router.session(cast(Any, None))

        # Thread A moves to `k1-new`; thread B takes over `k1`.
        a_m1 = core.list_messages("p1", "k1")[0].id
        assert core.on_rename("p1", "k1", "k1-new") is True
        router.on_message("p1", "k1", "hi B")
        b_m1 = core.list_messages("p1", "k1")[0].id

        a_m2 = session.post("for A", after=a_m1)
        assert is_msg_id(a_m2, 2)
        session.edit(a_m2, "for A, edited")
        assert [(m.key, m.text) for m in adapter.messages] == [
            ("k1-new", "for A, edited")
        ]
        assert [e.key for e in adapter.edits] == ["k1-new"]
        assert session.read() == f"[{a_m1}] user: hi A\n[{a_m2}] agent: for A, edited"
        assert session.read(limit=1) == f"[{a_m2}] agent: for A, edited"
        assert session.read(target_key="k1") == f"[{b_m1}] user: hi B"
        session.update_thread(follow=False)
        found_a = core.find_thread_by_key("p1", "k1-new")
        assert found_a is not None and (found_a.status, found_a.follow) == (
            "open",
            False,
        )
        assert router.subscribers_of(found_a.id) != []
        session.update_thread(status="done")
        assert {t.key: t.status for t in core.list_threads("p1")} == {
            "k1-new": "done",
            "k1": "open",
        }
        found_a = core.find_thread_by_key("p1", "k1-new")
        assert found_a is not None and found_a.follow is False
        assert core.read("p1", "k1") == f"[{b_m1}] user: hi B"

        with pytest.raises(TypeError, match="text must be a string"):
            session.post(cast(Any, None))
        with pytest.raises(TypeError, match="msg_id must be a string"):
            session.edit(cast(Any, 2), "x")
        with pytest.raises(ValueError, match="Unknown message id"):
            session.edit("m-99", "x")
        with pytest.raises(TypeError, match="target_key must be a string"):
            session.read(target_key=cast(Any, 7))
        with pytest.raises(ValueError, match="positive integer"):
            session.read(limit=0)
        with pytest.raises(ValueError, match="status or follow"):
            session.update_thread()
        with pytest.raises(ValueError, match="Invalid status"):
            session.update_thread(status=cast(Any, "archived"))
        with pytest.raises(TypeError, match="follow must be a bool"):
            session.update_thread(follow=cast(Any, "off"))
        assert len(adapter.messages) == 1


def test_notify_sends_to_current_key_without_logging(tmp_path: Path) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        session = router.session("sess-1")
        assert session is not None
        session.notify("notice A")
        assert core.on_rename("p1", "k1", "k1-new") is True
        session.notify("notice B")
        assert [(m.key, m.text) for m in adapter.messages] == [
            ("k1", "notice A"),
            ("k1-new", "notice B"),
        ]
        assert [m.text for m in core.list_messages("p1", "k1-new")] == ["hi"]
        with pytest.raises(TypeError, match="text must be a string"):
            session.notify(cast(Any, 3))
        assert len(adapter.messages) == 2


def test_session_resolves_persisted_sessions_on_fresh_core(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi p1")
        router.on_message("p2", "k2", "hi p2")
        p1_m1 = core.list_messages("p1", "k1")[0].id
        p2_m1 = core.list_messages("p2", "k2")[0].id
        assert core.on_rename("p1", "k1", "k1-new") is True

    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router2):
        s1 = router2.session("sess-1")
        assert s1 is not None
        p1_m2 = s1.post("after restart", after=p1_m1)
        assert is_msg_id(p1_m2, 2)
        assert [(m.project, m.key) for m in adapter.messages] == [("p1", "k1-new")]
        assert s1.read() == f"[{p1_m1}] user: hi p1\n[{p1_m2}] agent: after restart"

        s2 = router2.session("sess-2")
        assert s2 is not None and s2.read() == f"[{p2_m1}] user: hi p2"
        # Subscriptions, not thread files, decide which session a thread wakes.
        moved = cast(Thread, store.find_by_key("p2", "k2"))
        moved.session_id = "sess-9"
        store.save("p2", moved)
        assert router2.session("sess-2") is not None
        assert router2.session("sess-9") is None


def test_session_with_two_subscriptions_needs_thread(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    for project, thread_id in (("p1", "t1"), ("p2", "t2")):
        store.save(
            project,
            Thread(
                id=thread_id,
                key=f"k-{thread_id}",
                title="T",
                session_id="",
                status="open",
            ),
        )
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router):
        router.subscribe("dup", "t1")
        router.subscribe("dup", "t2")
        assert sorted(sub.thread_id for sub in router.subscriptions_for("dup")) == [
            "t1",
            "t2",
        ]
        session = router.session("dup")
        assert session is not None
        with pytest.raises(ValueError, match="needs --thread"):
            _ = session.thread_id
        assert session.read(target_key="t2") == ""


def test_session_sees_in_flight_rebuild_session(tmp_path: Path) -> None:
    adapter = MockAdapter()
    core_ref: list[Core] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("initial"):
            return
        if sid == "sess-1":
            raise SessionInvalidError("expired")
        core = core_ref[0]
        session = router.session(sid)
        assert session is not None
        tip = last_prompt_id(prompt)
        session.post(f"via {sid}", after=tip)
        if prompt.endswith("try-1"):
            assert core.on_rename("p1", "k1", "k1-a") is True
            session.post("after rename", after=tip)
            raise RuntimeError("rebuild turn failed")

    with chat(tmp_path, adapter, MockRuntime(on_turn=on_turn)) as (core, router):
        core_ref.append(core)
        router.on_message("p1", "k1", "initial")

        with pytest.raises(RuntimeError, match="rebuild turn failed"):
            router.on_message("p1", "k1", "try-1")
        # Spec A I-A5: one replacement commits sess-2 before its turn and drops dead sess-1.
        assert router.session("sess-2") is not None
        assert router.session("sess-1") is None

        router.on_message("p1", "k1-a", "try-2")
        assert router.session("sess-2") is not None
        assert router.session("sess-1") is None

    assert [(m.key, m.text) for m in adapter.messages] == [
        ("k1", "via sess-2"),
        ("k1-a", "after rename"),
        ("k1-a", "via sess-2"),
    ]


def test_set_busy_reaches_current_key_and_skips_without_adapter_support(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        session = router.session("sess-1")
        assert session is not None
        session.set_busy(True)
        assert core.on_rename("p1", "k1", "k1-new") is True
        session.set_busy(False)
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1-new", False)]
        with pytest.raises(TypeError, match="busy must be a bool"):
            session.set_busy(cast(Any, 1))
        assert len(adapter.busy) == 2
        assert adapter.messages == []
        assert [m.text for m in core.list_messages("p1", "k1-new")] == ["hi"]

    plain = MockAdapter()
    with chat(tmp_path / "plain", plain, MockRuntime()) as (_, router):
        router.on_message("p1", "k1", "hi")
        session = router.session("sess-1")
        assert session is not None
        session.set_busy(True)
        assert plain.messages == []


def test_set_busy_does_not_wait_for_in_flight_send(tmp_path: Path) -> None:
    in_send = threading.Event()
    release_send = threading.Event()

    def on_send(_project: str, _key: str, _text: str) -> None:
        in_send.set()
        assert release_send.wait(timeout=5.0)

    adapter = RecordingAdapter(on_send=on_send)
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        m1_id = core.list_messages("p1", "k1")[0].id
        session = router.session("sess-1")
        assert session is not None
        post_t = threading.Thread(target=lambda: session.post("slow", after=m1_id))
        post_t.start()
        assert in_send.wait(timeout=2.0)
        session.set_busy(True)
        assert adapter.busy == [("p1", "k1", True)]
        release_send.set()
        post_t.join(timeout=3.0)
        assert [m.text for m in adapter.messages] == ["slow"]


def test_public_actions_and_session_reject_after_close(tmp_path: Path) -> None:
    adapter = MockAdapter()
    core = Core(data_dir=tmp_path, adapter=adapter)
    router = Router(core, runtime=MockRuntime(), data_dir=tmp_path)
    router.on_message("p1", "k1", "hi")
    session = router.session("sess-1")
    assert session is not None
    router.close()
    core.close()
    for call in (
        lambda: core.post("p1", "k1", "x"),
        lambda: core.edit("p1", "k1", "m-1", "x"),
        lambda: core.read("p1", "k1"),
        lambda: core.update_thread("p1", "k1", status="done"),
        lambda: router.session("sess-1"),
        lambda: session.post("x"),
        lambda: session.notify("x"),
        lambda: session.edit("m-1", "x"),
        lambda: session.read(),
        lambda: session.update_thread(status="done"),
        lambda: session.set_busy(True),
    ):
        with pytest.raises(RuntimeError, match="(Core|Router) is closed"):
            call()
    assert adapter.messages == []
