"""Behavior tests for `Router` typing reconciliation, busy state, and close barriers."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from support.chat import chat, wait_until
from support.t3_server import (
    SYNCED,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
)

from agentkit.chat import Core, MockRuntime
from agentkit.chat.t3code import T3FailureWatcher
from agentkit.chat.testing import RecordingAdapter


def _tid(core: Core, key: str, project: str = "p1") -> str:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return thread.id


def _start(fn: Callable[..., object], *args: object, **kw: object) -> threading.Thread:
    worker = threading.Thread(target=fn, args=args, kwargs=kw)
    worker.start()
    return worker


def _join(worker: threading.Thread) -> None:
    worker.join(5)
    assert not worker.is_alive()


def test_public_set_session_busy_does_not_gate_wakes(tmp_path: Path) -> None:
    adapter, runtime = RecordingAdapter(), MockRuntime()
    with chat(tmp_path, adapter, runtime) as (core, router):
        router.on_message("p1", "k1", "hi")
        session = router.session("sess-1")
        assert session is not None
        session.set_busy(True)
        router.on_message("p1", "k1", "still wakes")
        session.set_busy(False)
        msgs = core.list_messages("p1", "k1")
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1", False)]
        assert [c[:2] for c in runtime.calls] == [
            ("sess-1", f"[{msgs[0].id}] hi"),
            ("sess-1", f"[{msgs[1].id}] still wakes"),
        ]


def test_active_turn_buffering_is_decoupled_from_typing_indicator(
    tmp_path: Path,
) -> None:
    entered, release = threading.Event(), threading.Event()

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("hi"):
            entered.set()
            assert release.wait(5)

    adapter, runtime = RecordingAdapter(), MockRuntime(on_turn)
    with chat(tmp_path, adapter, runtime) as (core, router):
        worker = _start(router.on_message, "p1", "k1", "hi")
        assert entered.wait(5)
        router.on_message("p1", "k1", "buffered")
        assert adapter.busy == []
        assert len(runtime.calls) == 1
        release.set()
        _join(worker)
        msgs = core.list_messages("p1", "k1")
        assert adapter.busy == []
        assert [c[:2] for c in runtime.calls] == [
            ("sess-1", f"[{msgs[0].id}] hi"),
            ("sess-1", f"[{msgs[1].id}] buffered"),
        ]


def test_unsubscribed_running_t3_session_shows_typing_on_mid_turn_subscribe_bind_open(
    tmp_path: Path,
) -> None:
    # Issues #122 & #128: live watcher forwards unsubscribed busy state so mid-turn
    # subscribe, bind_thread, and open_thread(..., session_id=...) light up typing
    # immediately, and incoming messages steer without grace-timer delay.
    fake = FakeT3()
    try:
        adapter = RecordingAdapter()
        rt = make_t3_runtime(fake)
        fake.threads["t3-busy"] = {
            "id": "t3-busy",
            "deletedAt": None,
            "archivedAt": None,
        }
        with (
            chat(tmp_path, adapter, rt) as (core, router),
            T3FailureWatcher(router, rt, settle_delay=0.0, reconnect_delays=(0.0,)),
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            # t3-busy starts running BEFORE subscribing to any chat thread.
            fake.shell_send(shell_updated(shell_thread("t3-busy", status="running"), 2))
            wait_until(lambda: "t3-busy" in router.snapshot().busy_sessions)
            assert adapter.busy == []

            # Mid-turn bind_thread immediately emits typing True.
            router.bind_thread("p1", "k1", "t3-busy")
            assert adapter.wait_busy(1) == [("p1", "k1", True)]

            # Mid-turn subscribe to a second thread immediately emits typing True.
            core.ensure_thread("p1", "k2")
            router.subscribe("t3-busy", "k2")
            assert adapter.wait_busy(2) == [("p1", "k1", True), ("p1", "k2", True)]

            # Incoming message steers immediately (no grace timer / buffering).
            started = time.monotonic()
            router.on_message("p1", "k1", "mid-turn steer")
            assert time.monotonic() - started < 2.0
            assert len(fake.commands("message.dispatch")) == 1

            # Completing the T3 turn clears both threads.
            fake.shell_send(
                shell_updated(shell_thread("t3-busy", status="completed"), 3)
            )
            events = adapter.wait_busy(4)
            assert set(events[2:]) == {("p1", "k1", False), ("p1", "k2", False)}
    finally:
        fake.close()


def test_open_thread_with_busy_session_id_emits_typing(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        router.set_session_busy("ext-busy", True)
        assert adapter.busy == []
        router.open_thread("p1", "New", "opener", session_id="ext-busy")
        assert adapter.busy == [("p1", "t-1", True)]
        router.set_session_busy("ext-busy", False)
        assert adapter.busy == [("p1", "t-1", True), ("p1", "t-1", False)]


def test_typing_no_rollback_on_failed_true_and_serialized_convergence(
    tmp_path: Path,
) -> None:
    # Issue #127 + per-thread serialized reconciler + BaseException cleanup.
    class _AbortError(BaseException):
        pass

    in_true, release_true = threading.Event(), threading.Event()
    fail_mode = {"mode": "none"}

    def hook(_project: str, _key: str, busy: bool) -> None:
        if fail_mode["mode"] == "block-true" and busy:
            in_true.set()
            assert release_true.wait(5)
        elif fail_mode["mode"] == "fail-true" and busy:
            raise RuntimeError("adapter turned on then failed")
        elif fail_mode["mode"] == "abort-true" and busy:
            raise _AbortError("interrupted")

    adapter = RecordingAdapter(on_set_busy=hook)
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.bind_thread("p1", "k1", "s1")
        tid = _tid(core, "k1")

        # 1. Failed True marks thread uncertain (`?`), so reconcile retries while
        # still busy and a later False still clears typing.
        fail_mode["mode"] = "fail-true"
        with pytest.raises(RuntimeError, match="adapter turned on then failed"):
            router.set_session_busy("s1", True)
        snap = router.snapshot()
        assert tid not in snap.emitted_busy_threads
        assert tid in snap.typing_uncertain_threads
        adapter.busy.clear()
        fail_mode["mode"] = "none"
        router.reconcile_stale_typing()
        assert adapter.busy == [("p1", "k1", True)]
        snap = router.snapshot()
        assert tid in snap.emitted_busy_threads
        assert tid not in snap.typing_uncertain_threads

        fail_mode["mode"] = "fail-true"
        router.set_session_busy("s1", False)
        adapter.busy.clear()
        with pytest.raises(RuntimeError, match="adapter turned on then failed"):
            router.set_session_busy("s1", True)
        assert tid in router.snapshot().typing_uncertain_threads
        adapter.busy.clear()
        fail_mode["mode"] = "none"
        router.set_session_busy("s1", False)
        assert adapter.busy == [("p1", "k1", False)]
        snap = router.snapshot()
        assert tid not in snap.emitted_busy_threads
        assert tid not in snap.typing_uncertain_threads

        # 2. Concurrent busy/idle flips serialize and converge in order.
        adapter.busy.clear()
        fail_mode["mode"] = "block-true"
        t1 = _start(router.set_session_busy, "s1", True)
        assert in_true.wait(5)
        # While True is in flight, flip to False — returns at once without overlapping I/O.
        router.set_session_busy("s1", False)
        assert adapter.busy == [("p1", "k1", True)]
        release_true.set()
        _join(t1)
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1", False)]
        assert not router.snapshot().typing_in_flight_threads

        # 3. BaseException inside set_busy releases typing_in_flight_threads.
        fail_mode["mode"] = "abort-true"
        with pytest.raises(_AbortError):
            router.set_session_busy("s1", True)
        assert not router.snapshot().typing_in_flight_threads


def test_close_waits_for_open_thread_typing_and_interrupted_typing_marks_uncertain(
    tmp_path: Path,
) -> None:
    # 1. Router.close() waits for open_thread's typing reconciliation to finish.
    entered, release = threading.Event(), threading.Event()

    def pause_first(_project: str, _key: str, _busy: bool) -> None:
        entered.set()
        assert release.wait(5)

    with chat(
        tmp_path / "close_open",
        RecordingAdapter(on_set_busy=pause_first),
        MockRuntime(),
    ) as (_, router):
        router.set_session_busy("existing", True)
        opening = _start(
            router.open_thread, "p1", "Title", "Opener", session_id="existing"
        )
        assert entered.wait(5)
        closing = _start(router.close)
        closing.join(0.15)
        assert closing.is_alive()
        release.set()
        _join(opening)
        _join(closing)

    # 2. BaseException inside adapter.set_busy marks thread uncertain so False clears it.
    class _Abort(BaseException):
        pass

    def abort_on_true(_project: str, _key: str, busy: bool) -> None:
        if busy:
            raise _Abort("interrupted")

    adapter = RecordingAdapter(on_set_busy=abort_on_true)
    with chat(tmp_path / "interrupt", adapter, MockRuntime()) as (_, router):
        router.bind_thread("p1", "k1", "s1")
        with pytest.raises(_Abort):
            router.set_session_busy("s1", True)
        assert adapter.busy == [("p1", "k1", True)]
        router.set_session_busy("s1", False)
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1", False)]

    # 3. Router.close() waits for set_session_busy adapter I/O to finish.
    entered2, release2 = threading.Event(), threading.Event()

    def pause_second(_project: str, _key: str, _busy: bool) -> None:
        entered2.set()
        assert release2.wait(5)

    with chat(
        tmp_path / "close_busy",
        RecordingAdapter(on_set_busy=pause_second),
        MockRuntime(),
    ) as (_, router):
        router.bind_thread("p1", "k1", "s1")
        busy_t = _start(router.set_session_busy, "s1", True)
        assert entered2.wait(5)
        closing = _start(router.close)
        closing.join(0.15)
        assert closing.is_alive()
        release2.set()
        _join(busy_t)
        _join(closing)
