"""Unit tests for Core/Router support seams, RecordingAdapter, and test harnesses."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id, last_prompt_id
from support.names_fakes import AutoTitleEnv, TitleGen
from support.t3_chat_server import FakeT3ChatServer
from support.t3_server import FakeT3, make_t3_runtime

from agentkit.chat import Channel, Core, MockRuntime
from agentkit.chat.router import RouterSnapshot
from agentkit.chat.testing import RecordingAdapter


def test_recording_adapter_records_all_optional_hooks_and_waiters(
    tmp_path: Path,
) -> None:
    created_keys: list[str] = []
    adapter = RecordingAdapter(
        channels=(Channel("p1", "Main"),),
        hidden_projects=("secret-proj",),
        on_edit=lambda _p, _k, mid, _t: f"{mid}-v2",
        on_create_thread=lambda _p, _t, key: created_keys.append(key),
    )
    assert adapter.owns_project("p1")
    assert not adapter.owns_project("secret-proj")

    with Core(data_dir=tmp_path, adapter=adapter) as core:
        assert core.list_channels() == [Channel("p1", "Main")]
        opened = core.open_thread("p1", "Launch", "hello")
        assert opened.key == "t-1"
        assert adapter.opened == [("p1", "Launch", "t-1")]
        assert adapter.create_log == ["enter Launch", "exit"]
        assert created_keys == ["t-1"]

        note = tmp_path / "note.txt"
        note.write_bytes(b"abc")
        thread, user_msg, _, _ = core.receive("p1", "k1", "hi", ext_id="u-1")
        sent_id = core.post(
            "p1",
            "k1",
            "reply body",
            reply_to=user_msg.id,
            files=[str(note)],
        )
        assert len(adapter.wait_messages(2)) == 2
        assert adapter.reply_tos[-1] == "u-1"
        assert adapter.files[-1] == (("note.txt", b"abc"),)

        core.edit("p1", "k1", sent_id, "edited body")
        assert adapter.edits[-1].text == "edited body"
        assert adapter.edits[-1].msg_id == "m-2-v2"
        core.delete("p1", "k1", sent_id)
        assert len(adapter.deletes) == 1
        assert adapter.deletes[-1].msg_id == "m-2-v2"
        assert len(adapter.wait_messages(1)) == 1

        core.notify_by_id("p1", thread.id, "heads up")
        assert adapter.wait_notices(1) == [("p1", "k1", "heads up")]

        core.set_busy_by_id("p1", thread.id, True)
        assert adapter.wait_busy(1) == [("p1", "k1", True)]

        assert core.set_display_status(thread.id, "blocked")
        assert adapter.statuses == [("p1", "k1", "blocked")]
        assert adapter.live_statuses[("p1", "k1")] == "blocked"

        core.set_title(thread.id, "New title")
        assert ("p1", "k1") in adapter.title_changes
        assert ("p1", "k1") in adapter.changes

    with pytest.raises(TimeoutError):
        adapter.wait_notices(99, timeout=0.01)


def test_recording_adapter_fail_after_and_capability_flags() -> None:
    adapter = RecordingAdapter(supports_reply=False, supports_files=False, fail_after=1)
    assert not adapter.supports_reply
    assert not adapter.supports_files
    msg_id = adapter.send("p1", "k1", "first")
    assert msg_id == "m-1"
    adapter.delete("p1", "k1", msg_id)
    with pytest.raises(RuntimeError, match="send failed"):
        adapter.send("p1", "k1", "second")


def test_router_snapshot_reflects_live_turn_busy_and_closed_state(
    tmp_path: Path,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    seen_prompt: list[str] = []

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        seen_prompt.append(prompt)
        entered.set()
        assert release.wait(timeout=5.0)

    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime(on_turn)) as (core, router):
        initial = router.snapshot()
        assert isinstance(initial, RouterSnapshot)
        assert not initial.closed
        assert initial.active_sessions == frozenset()
        assert initial.busy_sessions == frozenset()
        assert initial.emitted_busy_threads == frozenset()

        worker = threading.Thread(
            target=router.on_message, args=("p1", "k1", "first"), daemon=True
        )
        worker.start()
        assert entered.wait(timeout=5.0)

        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        mid = last_prompt_id(seen_prompt[0])
        assert is_msg_id(mid, 1)

        router.set_session_busy("sess-1", True)
        mid_snap = router.snapshot()
        assert "sess-1" in mid_snap.active_sessions
        assert "sess-1" in mid_snap.busy_sessions
        assert thread.id in mid_snap.emitted_busy_threads
        assert mid_snap.typing_uncertain_threads == frozenset()
        assert mid_snap.typing_in_flight_threads == frozenset()

        release.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()

        router.set_session_busy("sess-1", False)
        settled = router.snapshot()
        assert settled.active_sessions == frozenset()
        assert settled.busy_sessions == frozenset()
        assert settled.emitted_busy_threads == frozenset()

    closed_snap = router.snapshot()
    assert closed_snap.closed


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


def test_support_servers_and_autotitle_env_smoke(tmp_path: Path) -> None:
    fake = FakeT3()
    try:
        rt = make_t3_runtime(fake)
        sid = rt.start("sys")
        assert sid in fake.threads
    finally:
        fake.close()

    chat_srv = FakeT3ChatServer()
    try:
        chat_srv.seed_thread("t3-1", title="Smoke")
        assert "t3-1" in chat_srv.threads
    finally:
        chat_srv.close()

    env = AutoTitleEnv(tmp_path)
    try:
        env.add("a", "UA", title="Old")
        w = env.watcher(TitleGen("Fresh"))
        assert env.poll(w) == 0
        assert env.poll(w, advance=30.0) == 1
        assert env.title("a") == "Fresh"
    finally:
        env.close()
