"""Tests for immediate T3 steer dispatch, typing-only busy state, and causal --after receipts."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, is_msg_id
from support.cli import run_t3_cli
from support.t3_server import (
    SYNCED,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
)

from agentkit.chat import Adapter, Core, MockAdapter, Router
from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Runtime
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def sock() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="act3b-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


def _busy(adapter: RecordingAdapter, count: int) -> list[tuple[str, bool]]:
    return [(key, state) for _, key, state in adapter.wait_busy(count)]


def _seed(fake: FakeT3, thread_id: str) -> None:
    fake.threads[thread_id] = {
        "id": thread_id,
        "deletedAt": None,
        "archivedAt": None,
    }


def _selective_fail_adapter(fail_on: set[tuple[str, bool]]) -> RecordingAdapter:
    def on_set_busy(_project: str, key: str, busy: bool) -> None:
        if (key, busy) in fail_on:
            raise RuntimeError(f"typing failed for {(key, busy)}")

    return RecordingAdapter(on_set_busy=on_set_busy)


@contextmanager
def _wired(
    fake: FakeT3,
    tmp_path: Path,
    *,
    adapter: Adapter | None = None,
    runtime: T3Runtime | None = None,
) -> Generator[tuple[Core, Router, T3FailureWatcher]]:
    rt = runtime or make_t3_runtime(fake)
    with (
        chat(tmp_path, adapter or MockAdapter(), rt) as (
            core,
            router,
        ),
        T3FailureWatcher(
            router, rt, settle_delay=0.0, reconnect_delays=(0.0,)
        ) as watcher,
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(1), SYNCED)
        yield core, router, watcher


@pytest.mark.parametrize("status", ["queued", "preparing", "starting", "running"])
def test_active_turn_shows_typing_and_steers_immediately(
    fake: FakeT3, tmp_path: Path, status: str
) -> None:
    adapter = RecordingAdapter()
    _seed(fake, "t3-act")
    with _wired(fake, tmp_path, adapter=adapter) as (core, router, _):
        router.bind_thread("p1", "k1", "t3-act")
        fake.shell_send(shell_updated(shell_thread("t3-act", status=status), 2))
        assert _busy(adapter, 1) == [("k1", True)]
        assert not hasattr(router, "_busy_state")

        started = time.monotonic()
        router.on_message("p1", "k1", "steer now")
        router.on_message("p1", "k1", "steer again")
        assert time.monotonic() - started < 2.0
        msgs = core.list_messages("p1", "k1")
        assert [item["text"] for item in fake.commands("message.dispatch")] == [
            f"[{msgs[0].id}] steer now",
            f"[{msgs[1].id}] steer again",
        ]

        approval = {"requestId": "req-1"}
        fake.shell_send(
            shell_updated(
                shell_thread("t3-act", status=status, pendingRuntimeRequest=approval),
                3,
            )
        )
        assert _busy(adapter, 2) == [("k1", True), ("k1", False)]


@pytest.mark.parametrize(
    "state",
    [
        {"status": "waiting"},
        {
            "status": "completed",
            "pendingBackgroundTasks": [{"taskId": "sub-1", "kind": "subagent"}],
        },
        {
            "status": "completed",
            "pendingBackgroundTasks": [{"taskId": "bg-1", "kind": "background_task"}],
        },
        {
            "status": "completed",
            "pendingBackgroundTasks": [
                {"taskId": "cmd-1", "kind": "command", "awaited": True}
            ],
        },
    ],
    ids=["waiting", "subagent", "background_task", "awaited_command"],
)
def test_background_wait_shows_typing_and_dispatches_immediately(
    fake: FakeT3, tmp_path: Path, state: dict[str, Any]
) -> None:
    adapter = RecordingAdapter()
    _seed(fake, "t3-bg")
    with _wired(fake, tmp_path, adapter=adapter) as (core, router, _):
        router.bind_thread("p1", "k1", "t3-bg")
        fake.shell_send(shell_updated(shell_thread("t3-bg", **state), 2))
        assert _busy(adapter, 1) == [("k1", True)]
        assert not hasattr(router, "_busy_state")

        started = time.monotonic()
        router.on_message("p1", "k1", "human message")
        assert time.monotonic() - started < 2.0
        m1_id = core.list_messages("p1", "k1")[0].id
        assert [item["text"] for item in fake.commands("message.dispatch")] == [
            f"[{m1_id}] human message"
        ]

        fake.shell_send(shell_updated(shell_thread("t3-bg", status="completed"), 3))
        assert _busy(adapter, 2) == [("k1", True), ("k1", False)]

        fake.shell_send(
            shell_updated(
                shell_thread(
                    "t3-bg", pendingRuntimeRequest={"requestId": "req-1"}, **state
                ),
                4,
            )
        )
        fake.shell_send(shell_updated(shell_thread("t3-bg", **state), 5))
        assert _busy(adapter, 3) == [("k1", True), ("k1", False), ("k1", True)]
        fake.shell_send(
            shell_updated(
                shell_thread(
                    "t3-bg", pendingRuntimeRequest={"requestId": "req-2"}, **state
                ),
                6,
            )
        )
        assert _busy(adapter, 4) == [
            ("k1", True),
            ("k1", False),
            ("k1", True),
            ("k1", False),
        ]


def test_burst_dispatches_immediately_even_with_live_watcher(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _wired(fake, tmp_path) as (core, router, _):
        started = time.monotonic()
        router.on_message("p1", "k1", "first")
        router.on_message("p1", "k1", "second")
        router.on_message("p1", "k1", "third")
        assert time.monotonic() - started < 2.0
        msgs = core.list_messages("p1", "k1")
        dispatches = fake.commands("message.dispatch")
        assert len(dispatches) == 3
        assert dispatches[0]["text"].endswith(f"\n\n[{msgs[0].id}] first")
        assert [item["text"] for item in dispatches[1:]] == [
            f"[{msgs[1].id}] second",
            f"[{msgs[2].id}] third",
        ]


def test_unwatched_t3_runtime_dispatches_immediately(
    fake: FakeT3, tmp_path: Path
) -> None:
    rt = make_t3_runtime(fake)
    with chat(tmp_path, MockAdapter(), rt) as (
        core,
        router,
    ):
        started = time.monotonic()
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k1", "two")
        assert time.monotonic() - started < 2.0
        msgs = core.list_messages("p1", "k1")
        dispatches = fake.commands("message.dispatch")
        assert len(dispatches) == 2
        assert dispatches[0]["text"].endswith(f"\n\n[{msgs[0].id}] one")
        assert dispatches[1]["text"] == f"[{msgs[1].id}] two"


def test_typing_failure_does_not_block_immediate_dispatch(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def fail_busy(_project: str, _key: str, _busy: bool) -> None:
        raise RuntimeError("typing failed")

    adapter = RecordingAdapter(on_set_busy=fail_busy)
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        _wired(fake, tmp_path, adapter=adapter) as (core, router, _),
    ):
        router.on_message("p1", "k1", "first")
        sid = fake.commands("thread.create")[0]["threadId"]
        fake.shell_send(shell_updated(shell_thread(sid, status="running"), 2))
        assert _busy(adapter, 1) == [("k1", True)]
        assert f"T3 busy update for thread {sid} failed" in caplog.text

        router.on_message("p1", "k1", "while-running")
        m2_id = core.list_messages("p1", "k1")[1].id
        assert len(fake.commands("message.dispatch")) == 2
        assert (
            fake.commands("message.dispatch")[1]["text"] == f"[{m2_id}] while-running"
        )

        fake.shell_send(shell_updated(shell_thread(sid, status="completed"), 3))
        assert _busy(adapter, 2) == [("k1", True), ("k1", False)]


def test_watcher_crash_in_run_finally_clears_typing(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    before = set(threading.enumerate())
    with _wired(fake, tmp_path, adapter=adapter) as (_, router, watcher):
        watcher_threads = [
            t
            for t in threading.enumerate()
            if t not in before and t.name == "agentkit-chat-t3-failure-watcher"
        ]
        assert len(watcher_threads) == 1
        watcher_thread = watcher_threads[0]

        router.on_message("p1", "k1", "first")
        sid = fake.commands("thread.create")[0]["threadId"]
        fake.shell_send(shell_updated(shell_thread(sid, status="running"), 2))
        assert _busy(adapter, 1) == [("k1", True)]

        crashed: list[BaseException | None] = []
        monkeypatch.setattr(
            threading, "excepthook", lambda args: crashed.append(args.exc_value)
        )

        def boom() -> bool:
            raise KeyError("unexpected bug")

        monkeypatch.setattr(watcher, "_subscribe", boom)
        fake.shell_drop()
        watcher_thread.join(5)
        assert not watcher_thread.is_alive()
        assert len(crashed) == 1 and isinstance(crashed[0], KeyError)
        assert _busy(adapter, 2) == [("k1", True), ("k1", False)]


def test_watcher_works_with_minimal_router_fake(fake: FakeT3) -> None:
    class _FakeRouter:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []
            self.cond = threading.Condition()

        def subscriptions_for(self, session_id: str) -> list[Any]:
            from agentkit.chat._types import Subscription

            return [Subscription("t1", "t3-1", None, 1)] if session_id == "t3-1" else []

        def set_session_busy(self, session_id: str, busy: bool) -> None:
            with self.cond:
                self.calls.append((session_id, busy))
                self.cond.notify_all()

    fake_router = _FakeRouter()
    with T3FailureWatcher(
        cast(Any, fake_router),
        make_t3_runtime(fake),
        settle_delay=0.0,
        reconnect_delays=(0.0,),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(1), SYNCED)
        fake.shell_send(shell_updated(shell_thread("t3-1", status="running"), 2))
        fake.shell_send(shell_updated(shell_thread("t3-1", status="completed"), 3))
        with fake_router.cond:
            assert fake_router.cond.wait_for(
                lambda: len(fake_router.calls) >= 2, timeout=5.0
            )
    assert fake_router.calls == [("t3-1", True), ("t3-1", False)]


@pytest.mark.parametrize(
    "busy_state",
    [
        {"status": "running"},
        {"status": "waiting"},
        {
            "status": "completed",
            "pendingBackgroundTasks": [{"taskId": "sub-1", "kind": "subagent"}],
        },
    ],
    ids=["running", "waiting", "subagent"],
)
def test_partial_typing_failure_clears_healthy_sibling_threads_on_idle(
    fake: FakeT3,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    busy_state: dict[str, Any],
) -> None:
    fail_on = {("k2", True)}
    adapter = _selective_fail_adapter(fail_on)
    _seed(fake, "t3-part")
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        _wired(fake, tmp_path, adapter=adapter) as (core, router, _),
    ):
        router.bind_thread("p1", "k1", "t3-part")
        core.ensure_thread("p1", "k2")
        router.subscribe("t3-part", "k2")
        fake.shell_send(shell_updated(shell_thread("t3-part", **busy_state), 2))
        assert set(_busy(adapter, 2)) == {("k1", True), ("k2", True)}

        fake.shell_send(shell_updated(shell_thread("t3-part", status="completed"), 3))
        events = _busy(adapter, 4)
        assert ("k1", False) in events
        assert ("k2", False) in events
        snap = router.snapshot()
        assert snap.busy_sessions == frozenset()
        assert snap.emitted_busy_threads == frozenset()


def test_partial_typing_idle_failure_still_clears_remaining_threads(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fail_on = {("k1", False)}
    adapter = _selective_fail_adapter(fail_on)
    _seed(fake, "t3-idle")
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        _wired(fake, tmp_path, adapter=adapter) as (core, router, _),
    ):
        router.bind_thread("p1", "k1", "t3-idle")
        core.ensure_thread("p1", "k2")
        router.subscribe("t3-idle", "k2")
        fake.shell_send(shell_updated(shell_thread("t3-idle", status="running"), 2))
        assert set(_busy(adapter, 2)) == {("k1", True), ("k2", True)}

        fake.shell_send(shell_updated(shell_thread("t3-idle", status="completed"), 3))
        events = _busy(adapter, 4)
        assert ("k1", False) in events
        assert ("k2", False) in events
        snap = router.snapshot()
        assert snap.busy_sessions == frozenset()
        # Failed False for k1 stays uncertain (`?`) until self-healed on stale reconcile.
        k1_thread = core.find_thread_by_key("p1", "k1")
        assert k1_thread is not None
        assert snap.typing_uncertain_threads == frozenset({k1_thread.id})
        fail_on.clear()
        router.reconcile_stale_typing()
        settled = router.snapshot()
        assert settled.emitted_busy_threads == frozenset()
        assert settled.typing_uncertain_threads == frozenset()


def test_t3_turn_returns_none_and_exposes_no_read_check_rpc(fake: FakeT3) -> None:
    rt = make_t3_runtime(fake)
    sid = rt.start("SYS")
    assert rt.turn(sid, "hello", {}) is None
    assert rt.turn(sid, "steer", {}) is None
    assert not hasattr(rt, "check_messages_read")
    assert len(fake.commands("message.dispatch")) == 2


def test_immediate_steer_and_t3_bridge_post_conflict_end_to_end(
    fake: FakeT3, tmp_path: Path, sock: Path
) -> None:
    adapter = RecordingAdapter()
    _seed(fake, "t3-ui")
    with (
        _wired(fake, tmp_path, adapter=adapter) as (core, router, _),
        T3Bridge(router, socket_path=sock),
    ):
        router.bind_thread("p1", "k1", "t3-ui")
        fake.shell_send(shell_updated(shell_thread("t3-ui", status="running"), 2))
        assert _busy(adapter, 1) == [("k1", True)]

        # Human message steers immediately while active turn is running.
        router.on_message("p1", "k1", "stop and change plan")
        m1_id = core.list_messages("p1", "k1")[0].id
        dispatches = fake.commands("message.dispatch")
        assert len(dispatches) == 1
        assert dispatches[0]["text"] == f"[{m1_id}] stop and change plan"

        # Before reading m1_id, stale --after none (and parallel retries) all conflict.
        for attempt in ("stale 1", "stale 2"):
            rej = run_t3_cli(
                ["--socket", str(sock), "post", "--after", "none", attempt],
                thread_id="t3-ui",
            )
            assert (rej.returncode, rej.stdout) == (1, "")
            assert f"[{m1_id}] user: stop and change plan" in rej.stderr
            assert f"--after {m1_id}" in rej.stderr
        assert adapter.messages == []

        # Once model presents m1_id, post succeeds and repeat post in same turn works too.
        ok1 = run_t3_cli(
            ["--socket", str(sock), "post", "--after", m1_id, "revised reply"],
            thread_id="t3-ui",
        )
        m2_id = ok1.stdout.strip()
        assert ok1.returncode == 0 and is_msg_id(m2_id, 2)

        ok2 = run_t3_cli(
            ["--socket", str(sock), "post", "--after", m1_id, "extra detail"],
            thread_id="t3-ui",
        )
        m3_id = ok2.stdout.strip()
        assert ok2.returncode == 0 and is_msg_id(m3_id, 3)
        assert core.read("p1", "k1") == (
            f"[{m1_id}] user: stop and change plan\n"
            f"[{m2_id}] agent: revised reply\n"
            f"[{m3_id}] agent: extra detail"
        )
