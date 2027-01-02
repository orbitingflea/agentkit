"""Tests for explicit wakes racing with startup recovery in `DeliveryEngine`."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat, wait_until

from agentkit.chat import Core, MockRuntime, Thread
from agentkit.chat._router_store import RouterStore, Row
from agentkit.chat._store import ThreadStore


def _move_thread(
    root: Path, store: ThreadStore, src: str, dst: str, thread: Thread
) -> None:
    store.save(dst, thread)
    old_log = root / src / "threads" / f"{thread.id}.jsonl"
    (root / dst / "threads" / f"{thread.id}.jsonl").write_text(
        old_log.read_text("utf-8"), encoding="utf-8"
    )
    (root / src / "threads" / f"{thread.id}.json").unlink()
    old_log.unlink()


def test_explicit_wake_for_hidden_thread_drains_on_active_recovery_session(
    tmp_path: Path,
) -> None:
    tstore = ThreadStore(tmp_path)
    tstore.save("p1", Thread("t_ok", "k_ok", "OK"))
    tstore.append_message("p1", "t_ok", "user", "old ok")
    m_ok = tstore.append_message("p1", "t_ok", "user", "pending ok")

    tstore.save("p_hidden", Thread("t_hid", "k_hid", "Hidden"))
    tstore.append_message("p_hidden", "t_hid", "user", "old hid")

    tstore.save("p_hidden", Thread("t_hid_quiet", "k_hid_quiet", "Quiet Hidden"))
    tstore.append_message("p_hidden", "t_hid_quiet", "user", "old quiet")
    tstore.append_message("p_hidden", "t_hid_quiet", "user", "unwoken hidden")

    RouterStore(tmp_path).save(
        (
            Row("t_ok", "s1", 0, False, "s1", 1),
            Row("t_hid", "s1", 0, False, "s1", 2),
            Row("t_hid_quiet", "s1", 0, False, "s1", 3),
        ),
        4,
    )

    in_turn = threading.Event()
    release_turn = threading.Event()

    class BlockingRuntime(MockRuntime):
        def turn(
            self, session_id: str, input_text: str, env: Mapping[str, str]
        ) -> None:
            if f"[{m_ok.id}]" in input_text:
                in_turn.set()
                assert release_turn.wait(5.0)
            super().turn(session_id, input_text, env)

    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    runtime = BlockingRuntime()
    with chat(tmp_path, adapter, runtime) as (core, router):
        try:
            assert in_turn.wait(5.0)
            router.on_message("p_hidden", "k_hid", "explicit hidden message")
        finally:
            release_turn.set()
        wait_until(
            lambda: (
                len(runtime.calls) == 2
                and not (snap := router.snapshot()).active_sessions
                and not snap.spawning_threads
            ),
            timeout=5.0,
        )
        m_hid = core.list_messages("p_hidden", "k_hid")[-1]
        assert f"[{m_ok.id}] pending ok" in runtime.calls[0][1]
        assert f"[{m_hid.id}] explicit hidden message" in runtime.calls[1][1]
        assert all("unwoken hidden" not in call[1] for call in runtime.calls)


def test_explicit_wake_for_thread_hidden_before_recovery_pick_is_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    hide_t = Thread("t_hide", "k_hide", "Hide")
    tstore.save("p1", hide_t)
    tstore.append_message("p1", "t_hide", "user", "before hide")

    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    with chat(tmp_path, adapter, MockRuntime()):
        pass

    tstore.append_message("p1", "t_hide", "user", "pending before hide")

    orig_log = Core.thread_log
    moved = threading.Event()
    worker_queued = threading.Event()
    release_worker = threading.Event()

    def racing_log(self: Core, project: str, thread_id: str) -> object:
        res = orig_log(self, project, thread_id)
        if project == "p1" and thread_id == "t_hide" and not moved.is_set():
            moved.set()
            _move_thread(tmp_path, tstore, "p1", "p_hidden", hide_t)
        return res

    orig_submit = ThreadPoolExecutor.submit

    def delayed_submit(
        self: ThreadPoolExecutor,
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[Any]:
        if moved.is_set() and not worker_queued.is_set():
            worker_queued.set()

            def gated_fn(*a: Any, **kw: Any) -> Any:
                assert release_worker.wait(5.0)
                return fn(*a, **kw)

            return orig_submit(self, gated_fn, *args, **kwargs)
        return orig_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(Core, "thread_log", racing_log)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", delayed_submit)

    runtime = MockRuntime()
    with chat(tmp_path, adapter, runtime) as (_, router):
        try:
            assert worker_queued.wait(5.0)
            router.on_message("p_hidden", "k_hide", "explicit after hide")
        finally:
            release_worker.set()
        wait_until(
            lambda: (
                len(runtime.calls) >= 1
                and not (snap := router.snapshot()).active_sessions
                and not snap.spawning_threads
            ),
            timeout=5.0,
        )
    assert any("explicit after hide" in call[1] for call in runtime.calls)
