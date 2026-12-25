"""Behavior tests for `Router` delivery fan-out, lazy claims, FIFO order, and quote cache."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path

import pytest
from support.chat import chat, join_thread, start_thread, thread_id_for, wait_until

from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat._types import ThreadLog
from agentkit.chat.testing import RecordingAdapter


def test_coalesced_wakes_preserve_reply_fallback_quotes(
    tmp_path: Path,
) -> None:
    # Issue #120: coalesced buffered wakes keep earlier reply_fallback quotes.
    entered, release = threading.Event(), threading.Event()

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("first"):
            entered.set()
            assert release.wait(5)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, RecordingAdapter(), runtime) as (core, router):
        worker = start_thread(router.on_message, "p1", "k1", "first")
        assert entered.wait(5)
        router.on_message(
            "p1",
            "k1",
            "reply one",
            reply_to_ext_id="missing-1",
            reply_fallback='Alice: "older quote"',
        )
        router.on_message(
            "p1",
            "k1",
            "reply two",
            reply_to_ext_id="missing-2",
            reply_fallback='Bob: "newer quote"',
        )
        release.set()
        join_thread(worker)

        msgs = core.list_messages("p1", "k1")
        assert len(runtime.calls) == 2
        assert runtime.calls[1][1] == (
            f'[{msgs[1].id} reply Alice: "older quote"] reply one\n\n'
            f'[{msgs[2].id} reply Bob: "newer quote"] reply two'
        )


def test_lazy_per_subscriber_claim_unblocks_other_threads_and_isolates_errors(
    tmp_path: Path,
) -> None:
    s1_entered, s1_release = threading.Event(), threading.Event()
    s2_k2_done = threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "a-sess" and "shared" in prompt:
            s1_entered.set()
            assert s1_release.wait(5)
            raise RuntimeError("a-sess broke")
        if sid == "b-sess" and "urgent k2" in prompt:
            s2_k2_done.set()

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        core.ensure_thread("p1", "k1")
        core.ensure_thread("p1", "k2")
        router.subscribe("a-sess", "k1")
        router.subscribe("b-sess", "k1")
        router.subscribe("b-sess", "k2")

        errors: list[RuntimeError] = []

        def run_k1() -> None:
            try:
                router.on_message("p1", "k1", "shared")
            except RuntimeError as exc:
                errors.append(exc)

        worker = start_thread(run_k1)
        assert s1_entered.wait(5)
        # While a-sess is blocked on k1, b-sess is NOT active and wakes at once on k2.
        router.on_message("p1", "k2", "urgent k2")
        assert s2_k2_done.wait(2)
        s1_release.set()
        join_thread(worker)
        # a-sess error was recorded, b-sess STILL woke for k1, and a-sess error re-raised.
        assert len(errors) == 1 and str(errors[0]) == "a-sess broke"
        assert any(
            sid == "b-sess" and "shared" in prompt for sid, prompt, _ in runtime.calls
        )
        assert not router.snapshot().active_sessions


def test_lazy_claim_base_exception_leaves_other_subscribers_unclaimed(
    tmp_path: Path,
) -> None:
    class _AbortError(BaseException):
        pass

    armed = {"yes": True}

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "a-sess" and "boom" in prompt and armed["yes"]:
            armed["yes"] = False
            raise _AbortError("aborted")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        core.ensure_thread("p1", "k1")
        router.subscribe("a-sess", "k1")
        router.subscribe("b-sess", "k1")
        with pytest.raises(_AbortError):
            router.on_message("p1", "k1", "boom")
        assert not router.snapshot().active_sessions
        router.on_message("p1", "k1", "after")
        assert any(
            sid == "b-sess" and "after" in prompt for sid, prompt, _ in runtime.calls
        )


def test_lazy_claim_loops_to_spawn_when_all_subscribers_unsubscribe_before_claim(
    tmp_path: Path,
) -> None:
    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        core.ensure_thread("p1", "k1")
        router.subscribe("ext", "k1")
        tid = thread_id_for(core, "k1")
        router.ingest_message("p1", "k1", "hello")
        router.unsubscribe("ext", "k1")
        wait_until(lambda: any(sid == "sess-1" for sid, _, _ in runtime.calls))
        assert [s.session_id for s in router.subscribers_of(tid)] == ["sess-1"]
        assert runtime.calls[-1][0] == "sess-1"


def test_fifo_fairness_blocks_fresh_wake_from_jumping_queued_drain(
    tmp_path: Path,
) -> None:
    # Issue #124: atomic finish_and_next hands off to older buffered wake k2 before k3.
    k1_entered, k1_release = threading.Event(), threading.Event()
    k2_entered = threading.Event()
    order: list[str] = []

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if "from-k1" in prompt:
            order.append("k1")
            k1_entered.set()
            assert k1_release.wait(5)
        elif "from-k2" in prompt:
            order.append("k2")
            k2_entered.set()
        elif "from-k3" in prompt:
            order.append("k3")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        for key in ("k1", "k2", "k3"):
            core.ensure_thread("p1", key)
            router.subscribe("ext", key)
        w1 = start_thread(router.on_message, "p1", "k1", "from-k1")
        assert k1_entered.wait(5)
        router.on_message("p1", "k2", "from-k2")
        k1_release.set()
        w3 = start_thread(router.on_message, "p1", "k3", "from-k3")
        join_thread(w1)
        join_thread(w3)
        assert order == ["k1", "k2", "k3"]


def test_is_first_derived_from_message_log_survives_failed_turn(
    tmp_path: Path,
) -> None:
    # New-9: when turn 1 fails before advancing cursor, turn 2 still includes other open threads.
    fail = {"armed": True}

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "ext" and fail["armed"]:
            fail["armed"] = False
            raise RuntimeError("turn 1 failed")

    rt = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), rt) as (_, router):
        router.on_message("p1", "k-other", "seed", title="Other")
        router.bind_thread("p1", "k-new", "ext")
        with pytest.raises(RuntimeError, match="turn 1 failed"):
            router.on_message("p1", "k-new", "first")
        router.on_message("p1", "k-new", "second")
        assert "Other open threads in this project:" in rt.calls[-1][1]
        assert "first" in rt.calls[-1][1] and "second" in rt.calls[-1][1]


def test_spawn_retry_and_out_of_order_dispatch_deliver_all_queued_messages_with_quotes(
    tmp_path: Path,
) -> None:
    # 1. Failed first spawn retries all 60 queued messages as unread (with quotes), not history.
    entered, release = threading.Event(), threading.Event()
    attempts = {"n": 0}

    class _FailOnceStart(MockRuntime):
        def start(self, system_prompt: str) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                entered.set()
                assert release.wait(5)
                raise RuntimeError("transient start failure")
            return super().start(system_prompt)

    rt = _FailOnceStart()
    with chat(tmp_path / "retry", RecordingAdapter(), rt) as (_, router):
        errors: list[RuntimeError] = []

        def first() -> None:
            try:
                router.on_message("p1", "k1", "initial")
            except RuntimeError as exc:
                errors.append(exc)

        w = start_thread(first)
        assert entered.wait(5)
        router.on_message(
            "p1",
            "k1",
            "queued-00",
            reply_to_ext_id="ext",
            reply_fallback='Bob: "quoted question"',
        )
        for idx in range(1, 60):
            router.on_message("p1", "k1", f"queued-{idx:02d}")
        release.set()
        join_thread(w)
        assert len(errors) == 1
        wait_until(lambda: len(rt.calls) == 1)
        prompt = rt.calls[0][1]
        assert "Messages already in this thread:" not in prompt
        assert 'Bob: "quoted question"' in prompt
        assert sum(f"queued-{idx:02d}" in prompt for idx in range(60)) == 60

    # 2. Out-of-order dispatch_ingested delivers earlier unread messages with quotes.
    rt2 = MockRuntime()
    with chat(tmp_path / "ooo", RecordingAdapter(), rt2) as (_, router):
        ingested = [
            router.ingest_message(
                "p1",
                "k1",
                "queued-00",
                reply_to_ext_id="ext",
                reply_fallback='Alice: "quoted message"',
            )
        ] + [
            router.ingest_message("p1", "k1", f"queued-{idx:02d}")
            for idx in range(1, 60)
        ]
        router.dispatch_ingested(ingested[-1])
        for item in ingested[:-1]:
            router.dispatch_ingested(item)
        all_prompts = "\n".join(p for _, p, _ in rt2.calls)
        assert 'Alice: "quoted message"' in all_prompts
        assert sum(f"queued-{idx:02d}" in all_prompts for idx in range(60)) == 60


def test_fanout_buffers_active_later_subscriber_before_running_first_subscriber(
    tmp_path: Path,
) -> None:
    # Issue #262: an already-active later subscriber receives the fan-out wake in
    # its queue before the first idle subscriber runs, while other idle subscribers
    # stay unclaimed until their turn.
    a_in_k1, a_release_k1 = threading.Event(), threading.Event()
    b_k3_done = threading.Event()
    c_in_k2, c_release_k2 = threading.Event(), threading.Event()
    c_got_k1 = threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "a-sess" and "shared" in prompt:
            a_in_k1.set()
            assert a_release_k1.wait(5)
        elif sid == "b-sess" and "urgent k3" in prompt:
            b_k3_done.set()
        elif sid == "c-sess" and "busy k2" in prompt:
            c_in_k2.set()
            assert c_release_k2.wait(5)
        elif sid == "c-sess" and "shared" in prompt:
            c_got_k1.set()

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        for key in ("k1", "k2", "k3"):
            core.ensure_thread("p1", key)
        router.subscribe("a-sess", "k1")
        router.subscribe("b-sess", "k1")
        router.subscribe("b-sess", "k3")
        router.subscribe("c-sess", "k1")
        router.subscribe("c-sess", "k2")

        w_c = start_thread(router.on_message, "p1", "k2", "busy k2")
        assert c_in_k2.wait(5)

        w_k1 = start_thread(router.on_message, "p1", "k1", "shared")
        try:
            assert a_in_k1.wait(5)
            # Idle b-sess is still unclaimed and wakes immediately on k3.
            router.on_message("p1", "k3", "urgent k3")
            assert b_k3_done.wait(2)
            # Already-active c-sess finishes k2 and must drain k1 without waiting for a-sess.
            c_release_k2.set()
            assert c_got_k1.wait(1.0)
            join_thread(w_c)
        finally:
            c_release_k2.set()
            a_release_k1.set()
            join_thread(w_c)
            join_thread(w_k1)

        k1_wakes = [sid for sid, prompt, _ in runtime.calls if "shared" in prompt]
        assert sorted(k1_wakes) == ["a-sess", "b-sess", "c-sess"]
        assert not router.snapshot().active_sessions


def test_concurrent_wake_during_drain_log_read_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delivered: list[str] = []
    got_second = threading.Event()
    turn_done = threading.Event()

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        delivered.append(prompt)
        if "first" in prompt:
            turn_done.set()
        if "second" in prompt:
            got_second.set()

    with chat(tmp_path, MockAdapter(), MockRuntime(on_turn)) as (core, router):
        orig_log = core.thread_log
        injected = False
        second_worker: list[threading.Thread] = []

        def racing_thread_log(project: str, tid: str) -> ThreadLog:
            nonlocal injected
            snap = orig_log(project, tid)
            if turn_done.is_set() and not injected and len(snap.entries) == 1:
                injected = True
                # Pause on the stale 1-entry snapshot while a concurrent ingest + wake runs.
                w = start_thread(router.on_message, "p1", "k1", "second")
                second_worker.append(w)
                wait_until(lambda: len(orig_log(project, tid).entries) >= 2)
                w.join(2.0)
            return snap

        monkeypatch.setattr(core, "thread_log", racing_thread_log)
        router.on_message("p1", "k1", "first")
        for w in second_worker:
            join_thread(w)
        assert got_second.wait(5.0)
        assert any("second" in p for p in delivered)
