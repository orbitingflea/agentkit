"""Behavior tests for non-blocking session spawn and eager-open concurrency races."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from support.chat import chat, wait_until

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    SessionInvalidError,
)
from agentkit.chat.testing import RecordingAdapter, TurnCallback


class _PausedStart(MockRuntime):
    """Runtime whose `start()` pauses on a gate (optionally only on the first call)."""

    def __init__(
        self,
        entered: threading.Event,
        release: threading.Event,
        *,
        on_turn: TurnCallback | None = None,
        once: bool = False,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(on_turn)
        self._entered = entered
        self._release = release
        self._once = once
        self._on_release = on_release

    def start(self, system_prompt: str) -> str:
        if not self._once or not self._entered.is_set():
            self._entered.set()
            assert self._release.wait(5)
            if self._on_release is not None:
                self._on_release()
        return super().start(system_prompt)


def _tid(core: Core, key: str) -> str:
    thread = core.find_thread_by_key("p1", key)
    assert thread is not None
    return thread.id


def _cursor(router: Router, core: Core, key: str, sid: str) -> str | None:
    matches = [
        sub for sub in router.subscribers_of(_tid(core, key)) if sub.session_id == sid
    ]
    assert len(matches) == 1
    return matches[0].cursor_msg_id


def _start(fn: Callable[..., object], *args: object, **kw: object) -> threading.Thread:
    worker = threading.Thread(target=fn, args=args, kwargs=kw)
    worker.start()
    return worker


def _join(worker: threading.Thread) -> None:
    worker.join(5)
    assert not worker.is_alive()


def test_coalesced_force_wake_after_post_skips_seen_msg(tmp_path: Path) -> None:
    ext_hit, release_ext = threading.Event(), threading.Event()
    spawn_hit, release_spawn = threading.Event(), threading.Event()
    holder: list[Router] = []
    k1_m1: list[str] = []

    class _RaceRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            sid = super().start(system_prompt)
            if sid == "sess-1":
                spawn_hit.set()
                assert release_spawn.wait(5)
            return sid

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "ext" and prompt.endswith("busy on k2"):
            ext_hit.set()
            assert release_ext.wait(5)
            session = holder[0].session("ext")
            assert session is not None
            with pytest.raises(PostConflict) as exc:
                session.post("stale", after=k1_m1[0], thread="k1")
            assert [m.text for m in exc.value.unread] == ["second"]
            session.post("ack second", after=exc.value.unread[-1].id, thread="k1")

    runtime = _RaceRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        router.bind_thread("p1", "k2", "ext")
        busy_t = _start(router.on_message, "p1", "k2", "busy on k2")
        assert ext_hit.wait(5)
        spawn_t = _start(router.on_message, "p1", "k1", "first")
        assert spawn_hit.wait(5)
        k1_m1.append(core.list_messages("p1", "k1")[0].id)
        router.subscribe("ext", "k1")
        release_spawn.set()
        _join(spawn_t)
        router.on_message("p1", "k1", "second")
        release_ext.set()
        _join(busy_t)
        k1_turns = [
            p for sid, p, _ in runtime.calls if sid == "ext" and _tid(core, "k1") in p
        ]
        # `ext` already posted causally at/after `m1`, so `force_from_id` skips redelivery.
        assert k1_turns == []
        assert (
            _cursor(router, core, "k1", "ext") == core.list_messages("p1", "k1")[-1].id
        )


def test_open_thread_racing_subscribe_buffers_when_winner_is_busy(
    tmp_path: Path,
) -> None:
    # Spec A5: racing subscribe claims the thread; deliver_prompt raises RuntimeError
    # rather than handing off one-shot prompt, while human replies still drain cleanly.
    ext_hit, release_ext = threading.Event(), threading.Event()
    start_hit, release_start = threading.Event(), threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "ext" and prompt.endswith("busy"):
            ext_hit.set()
            assert release_ext.wait(5)

    runtime = _PausedStart(start_hit, release_start, on_turn=on_turn)
    errors: list[RuntimeError] = []

    def run_open() -> None:
        try:
            router.open_thread("p1", "Race", "opener", prompt="work")
        except RuntimeError as exc:
            errors.append(exc)

    with chat(tmp_path, RecordingAdapter(), runtime) as (core, router):
        router.bind_thread("p1", "k0", "ext")
        busy_t = _start(router.on_message, "p1", "k0", "busy")
        assert ext_hit.wait(5)
        open_t = _start(run_open)
        assert start_hit.wait(5)
        router.subscribe("ext", "t-1")
        release_start.set()
        _join(open_t)
        assert len(errors) == 1
        assert len(runtime.calls) == 1
        router.on_message("p1", "t-1", "extra")
        release_ext.set()
        _join(busy_t)
        assert len(runtime.calls) == 2
        prompt2 = runtime.calls[1][1]
        assert f"[thread {_tid(core, 't-1')}]" in prompt2 and "extra" in prompt2


def test_non_blocking_spawn_persists_concurrent_messages_and_retries_on_spawn_failure(
    tmp_path: Path,
) -> None:
    # Section 4.2: second message persists immediately while start() blocks,
    # coalesces into turn 1 on success, or triggers one bounded retry on spawn failure.
    start_entered, release_start = threading.Event(), threading.Event()

    # 1. Success path: M2 persists while M1 spawns and both deliver in turn 1.
    rt1 = _PausedStart(start_entered, release_start, once=True)
    with chat(tmp_path / "ok", MockAdapter(), rt1) as (core, router):
        w1 = _start(router.on_message, "p1", "k1", "M1")
        assert start_entered.wait(5)
        ingested = router.ingest_message("p1", "k1", "M2")
        router.dispatch_ingested(ingested)
        assert [m.text for m in core.list_messages("p1", "k1")] == ["M1", "M2"]
        release_start.set()
        _join(w1)
        msgs = core.list_messages("p1", "k1")
        assert len(rt1.calls) == 1
        assert rt1.calls[0][1] == f"[{msgs[0].id}] M1\n\n[{msgs[1].id}] M2"
        assert not router.snapshot().spawning_threads

    # 2. Failure path: M1's start() fails; queued M2 triggers bounded retry.
    start_entered.clear()
    release_start.clear()
    fail_first = {"fail": True}

    def maybe_fail() -> None:
        if fail_first["fail"]:
            fail_first["fail"] = False
            raise RuntimeError("transient start failure")

    rt2 = _PausedStart(start_entered, release_start, once=True, on_release=maybe_fail)
    with chat(tmp_path / "retry", MockAdapter(), rt2) as (_, router):
        errs: list[RuntimeError] = []

        def run_m1() -> None:
            try:
                router.on_message("p1", "k1", "M1")
            except RuntimeError as exc:
                errs.append(exc)

        w1 = _start(run_m1)
        assert start_entered.wait(5)
        router.on_message("p1", "k1", "M2")
        release_start.set()
        _join(w1)
        assert len(errs) == 1 and "transient start failure" in str(errs[0])
        assert len(rt2.calls) == 1
        assert "M1" in rt2.calls[0][1] and "M2" in rt2.calls[0][1]
        assert not router.snapshot().spawning_threads


def test_spawn_race_force_from_id_delivers_full_batch_without_causal_post(
    tmp_path: Path,
) -> None:
    # Section 4.2: when racing subscribe runs after [M1, M2] during spawn without a
    # causal post, force_from_id=M1.id recovers the full [M1, M2] batch.
    start_entered, release_start = threading.Event(), threading.Event()
    rt = _PausedStart(start_entered, release_start)
    with chat(tmp_path, MockAdapter(), rt) as (core, router):
        w1 = _start(router.on_message, "p1", "k1", "M1")
        assert start_entered.wait(5)
        router.on_message("p1", "k1", "M2")
        router.subscribe("ext", "k1")
        release_start.set()
        _join(w1)
        wait_until(lambda: len(rt.calls) == 1)
        msgs = core.list_messages("p1", "k1")
        assert len(rt.calls) == 1
        assert rt.calls[0] == (
            "ext",
            f"[{msgs[0].id}] M1\n\n[{msgs[1].id}] M2",
            rt.calls[0][2],
        )


def test_eager_prompt_lost_race_builds_earlier_and_supports_cold_rebuild(
    tmp_path: Path,
) -> None:
    # Spec A5: deliver_prompt raises if a racing bind_thread claims the thread, and
    # the bound session still rebuilds cleanly on its next human message.
    start_entered, release_start = threading.Event(), threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "expired-ext" and "follow up" in prompt:
            raise SessionInvalidError("expired")

    rt = _PausedStart(start_entered, release_start, on_turn=on_turn, once=True)
    errors: list[RuntimeError] = []

    def run_open() -> None:
        try:
            router.open_thread("p1", "Race", "opener", prompt="work")
        except RuntimeError as exc:
            errors.append(exc)

    with chat(tmp_path, RecordingAdapter(), rt) as (_core, router):
        w = _start(run_open)
        assert start_entered.wait(5)
        router.bind_thread("p1", "t-1", "expired-ext")
        release_start.set()
        _join(w)
        assert len(errors) == 1
        router.on_message("p1", "t-1", "follow up")
        assert rt.calls[0][0] == "expired-ext"
        assert rt.calls[1][0] != "expired-ext"
        assert "opener" in rt.calls[1][1] and "follow up" in rt.calls[1][1]
        assert router.subscriptions_for("expired-ext") == []
        assert len(router.subscriptions_for(rt.calls[1][0])) == 1


def test_spawn_retry_wakes_racing_subscriber_for_queued_message(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def fail_start() -> None:
        raise RuntimeError("start failed")

    rt = _PausedStart(entered, release, on_release=fail_start)
    with chat(tmp_path, MockAdapter(), rt) as (_, router):
        errors: list[RuntimeError] = []

        def first() -> None:
            try:
                router.on_message("p1", "k1", "initial")
            except RuntimeError as exc:
                errors.append(exc)

        w = _start(first)
        assert entered.wait(5)
        router.on_message("p1", "k1", "queued message")
        router.subscribe("winner", "k1")
        release.set()
        _join(w)
        assert len(errors) == 1
        wait_until(
            lambda: any(
                sid == "winner" and "queued message" in prompt
                for sid, prompt, _ in rt.calls
            )
        )


def test_eager_open_racing_subscribers_all_get_queued_reply_and_abort_hands_off(
    tmp_path: Path,
) -> None:
    # 1. Racing subscribers alice and bob both receive the human reply arriving after
    # subscribe, while deliver_prompt raises RuntimeError on lost spawn race.
    entered, release = threading.Event(), threading.Event()
    rt = _PausedStart(entered, release)
    open_errs: list[RuntimeError] = []

    def run_open1() -> None:
        try:
            router.open_thread("p1", "Title", "opener", prompt="Initial work")
        except RuntimeError as exc:
            open_errs.append(exc)

    with chat(tmp_path / "fanout", RecordingAdapter(), rt) as (_, router):
        w = _start(run_open1)
        assert entered.wait(5)
        router.subscribe("alice", "t-1")
        router.subscribe("bob", "t-1")
        router.on_message("p1", "t-1", "Human reply")
        release.set()
        _join(w)
        assert len(open_errs) == 1
        woken = {sid for sid, p, _ in rt.calls if "Human reply" in p}
        assert woken == {"alice", "bob"}

    # 2. BaseException during eager open start still hands off accepted human reply.
    class _Abort(BaseException):
        pass

    entered2, release2 = threading.Event(), threading.Event()

    def abort_start() -> None:
        raise _Abort("interrupted")

    rt2 = _PausedStart(entered2, release2, once=True, on_release=abort_start)
    with chat(tmp_path / "abort", RecordingAdapter(), rt2) as (_, router):
        errors: list[_Abort] = []

        def run_open() -> None:
            try:
                router.open_thread("p1", "Title", "opener", prompt="Initial work")
            except _Abort as exc:
                errors.append(exc)

        w = _start(run_open)
        assert entered2.wait(5)
        router.on_message("p1", "t-1", "Human reply")
        release2.set()
        _join(w)
        assert len(errors) == 1 and isinstance(errors[0], _Abort)
        wait_until(lambda: any("Human reply" in p for _, p, _ in rt2.calls))


def test_spawn_baseline_cursor_prevents_overtaking_late_subscribe_and_reverse_dispatch(
    tmp_path: Path,
) -> None:
    # 1. First subscriber claims due vacant row (gets promised messages); later
    # subscriber joins at current tip and wakes on fresh message.
    entered, release = threading.Event(), threading.Event()
    alice_in, alice_go = threading.Event(), threading.Event()
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "alice" and "Promised first" in prompt:
            alice_in.set()
            assert alice_go.wait(5)
        if sid == "bob" and "Fresh message" in prompt:
            receipt = next(
                line.split("]", 1)[0][1:]
                for line in prompt.splitlines()
                if "Fresh message" in line
            )
            session = holder[0].session(sid)
            assert session is not None
            session.post("Bob answer", after=receipt)

    rt = _PausedStart(entered, release, on_turn=on_turn)
    with chat(tmp_path / "second", MockAdapter(), rt) as (core, router):
        holder.append(router)
        w = _start(router.on_message, "p1", "k1", "Promised first")
        assert entered.wait(5)
        router.on_message("p1", "k1", "Promised second")
        router.subscribe("alice", "k1")
        router.subscribe("bob", "k1")
        release.set()
        assert alice_in.wait(5)
        router.on_message("p1", "k1", "Fresh message")
        alice_go.set()
        _join(w)
        wait_until(
            lambda: any(m.text == "Bob answer" for m in core.list_messages("p1", "k1"))
        )
        alice_prompts = "\n".join(p for sid, p, _ in rt.calls if sid == "alice")
        assert "Promised first" in alice_prompts and "Promised second" in alice_prompts

    # 2. First late subscriber during eager open claims due vacant row for queued reply.
    entered2, release2 = threading.Event(), threading.Event()
    rt2 = _PausedStart(entered2, release2)
    errs2: list[RuntimeError] = []

    def run_open2() -> None:
        try:
            router.open_thread("p1", "Title", "Opener", prompt="Initial work")
        except RuntimeError as exc:
            errs2.append(exc)

    with chat(tmp_path / "eager_late", RecordingAdapter(), rt2) as (_, router):
        w = _start(run_open2)
        assert entered2.wait(5)
        router.on_message("p1", "t-1", "Queued reply")
        router.subscribe("alice", "t-1")
        router.subscribe("bob", "t-1")
        release2.set()
        _join(w)
        assert len(errs2) == 1
        wait_until(
            lambda: any(
                sid == "alice" and "Queued reply" in p for sid, p, _ in rt2.calls
            )
        )

    # 3. Reverse-dispatched messages both reach a subscriber who joined during spawn.
    entered3, release3 = threading.Event(), threading.Event()
    rt3 = _PausedStart(entered3, release3)
    with chat(tmp_path / "reverse", MockAdapter(), rt3) as (_, router):
        first = router.ingest_message("p1", "k1", "First by persistence")
        second = router.ingest_message("p1", "k1", "Second by persistence")
        w = _start(router.dispatch_ingested, second)
        assert entered3.wait(5)
        router.dispatch_ingested(first)
        router.subscribe("winner", "k1")
        release3.set()
        _join(w)
        wait_until(lambda: any(sid == "winner" for sid, _, _ in rt3.calls))
        prompts = [p for sid, p, _ in rt3.calls if sid == "winner"]
        assert prompts == [
            f"[{first.message.id}] First by persistence\n\n[{second.message.id}] Second by persistence"
        ]
