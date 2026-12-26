"""Regression tests for W3-C invariants (I5, I6, I7, I9)."""

from __future__ import annotations

import array
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat, wait_until
from support.t3_server import (
    DISPATCH_TAG,
    FAILED_NOTICE,
    SHELL_BASE_PAYLOAD,
    SYNCED,
    USAGE_NOTICE,
    FakeT3,
    make_t3_runtime,
    notices_of,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

from agentkit.chat import (
    MockRuntime,
    _t3_client,
)
from agentkit.chat._attachments import open_regular_file_fd
from agentkit.chat._ipc import IPCServer
from agentkit.chat._router_engine import DeliveryEngine
from agentkit.chat.t3code import T3FailureWatcher, T3Runtime


def _is_open(path: Path) -> bool:
    fds = Path("/proc/self/fd").iterdir()
    return any(os.path.realpath(fd) == str(path.resolve()) for fd in fds)


def _send_stalled_fd(sock_path: str, sample: Path) -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    _, sent_fd = open_regular_file_fd(str(sample))
    try:
        client.connect(sock_path)
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [sent_fd]))]
        client.sendmsg([b'{"token":"x","cmd":"post"'], anc)
    finally:
        os.close(sent_fd)
    return client


def test_ipc_server_stalled_client_times_out_without_fd_leak(tmp_path: Path) -> None:
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"payload")
    srv = IPCServer(lambda _s, _c, _a: {"ok": True}, io_timeout=0.15)
    client = _send_stalled_fd(srv.socket_path, sample)
    try:
        wait_until(lambda: _is_open(sample))
        started = time.monotonic()
        srv.close()
        assert time.monotonic() - started < 1.5
    finally:
        client.close()
    assert not _is_open(sample)


def test_runtime_rejected_dispatch_does_not_suppress_reply_hint(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, system_prompt="", reply_hint="HINT")
    thread_id = runtime.start("USE --after TOKEN")
    fake.failures[DISPATCH_TAG] = [
        {"_tag": "OrchestrationV2DispatchCommandError", "message": "Provider busy"}
    ]
    with pytest.raises(RuntimeError, match="Provider busy"):
        runtime.turn(thread_id, "first", {})

    # Even if T3 history later mentions the prompt text, it was never accepted by T3
    # on a successful turn, so reply_hint must still be prepended.
    fake.messages[thread_id] = [{"id": "u-0", "text": "quoted: USE --after TOKEN"}]
    runtime.turn(thread_id, "second", {})
    assert fake.commands("message.dispatch")[-1]["text"] == "HINT\n\nsecond"


def test_runtime_bounds_pending_and_sent_prompt_caches(fake: FakeT3) -> None:
    runtime = T3Runtime(
        base_url=fake.base_url,
        project_id="proj-1",
        provider="codex",
        model="gpt-5-codex",
        token="secret",
        reply_hint="HINT",
        retry_delays=(),
        prompt_cache_cap=2,
    )
    # Pending prompts evict oldest when cap=2 is exceeded.
    t1 = runtime.start("SYS --after 1")
    t2 = runtime.start("SYS --after 2")
    t3 = runtime.start("SYS --after 3")
    runtime.turn(t1, "a", {})
    runtime.turn(t2, "b", {})
    runtime.turn(t3, "c", {})
    dispatches = fake.commands("message.dispatch")
    assert [d["text"] for d in dispatches] == [
        "a",
        "SYS --after 2\n\nb",
        "SYS --after 3\n\nc",
    ]

    # Adding a third sent prompt (t4) evicts t2 from _sent_prompts, keeping t3 and t4.
    t4 = runtime.start("SYS --after 4")
    runtime.turn(t4, "d", {})
    fake.messages[t2] = [{"id": "m-t2", "text": "SYS --after 2"}]
    fake.messages[t3] = [{"id": "m-t3", "text": "SYS --after 3"}]
    fake.messages[t4] = [{"id": "m-t4", "text": "SYS --after 4"}]
    runtime.turn(t2, "after-evict", {})
    runtime.turn(t3, "still-cached", {})
    runtime.turn(t4, "still-cached-4", {})
    assert [d["text"] for d in fake.commands("message.dispatch")[-3:]] == [
        "HINT\n\nafter-evict",
        "still-cached",
        "still-cached-4",
    ]


def test_watcher_ws_1009_clears_replay_cursor_when_idle(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_t3_client, "_OVERSIZE_RETRY_DELAY", 0.05)
    with watching(fake, tmp_path, settle_delay=0.0):
        # Establish sequence 10 with zero busy sessions.
        fake.shell_send(shell_snapshot(10), SYNCED)
        fake.shell_drop(1009, "message too big")
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert fake.shell_payloads[1] == SHELL_BASE_PAYLOAD


def test_watcher_fire_due_isolates_subscription_lookup_errors(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2"):
            router.on_message("p1", key, "hi")
        real_rows = DeliveryEngine.rows
        calls = 0

        def flaky_rows(self: DeliveryEngine, kind: str, name: str) -> Any:
            nonlocal calls
            if kind == "session" and name == "sess-1":
                calls += 1
                # First call is during _reconcile (succeeds); second is _fire_due (fails).
                if calls == 2:
                    raise ValueError("corrupt subscriptions.json")
            return real_rows(self, kind, name)

        monkeypatch.setattr(DeliveryEngine, "rows", flaky_rows)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            fake.shell_send(
                shell_updated(shell_thread("sess-1", lastError="boom-1"), 2),
                shell_updated(shell_thread("sess-2", lastError="boom-2"), 3),
            )
            # sess-2 still delivers in the same batch; sess-1 retries and succeeds
            # without killing the watcher or reconnecting the WebSocket.
            assert sorted(notices_of(adapter, 2)) == [
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
            ]
            assert len(fake.shell_payloads) == 1


def test_watcher_usage_limit_new_subscriber_does_not_double_notify_existing(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        core.ensure_thread("p1", "k2")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)

            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r1", lastErrorClass="usage_limit"), 2
                )
            )
            assert notices_of(adapter, 1) == [("k1", USAGE_NOTICE)]

            # Subscribe k2 while usage_limit is ongoing; next failure notifies only k2.
            router.subscribe("sess-1", "k2", channel="p1")
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r2", lastErrorClass="usage_limit"), 3
                )
            )
            assert notices_of(adapter, 2) == [
                ("k1", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
            ]

            # Another consecutive usage_limit notifies neither k1 nor k2; sentinel proves it.
            router.on_message("p1", "k3", "hi")
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r3", lastErrorClass="usage_limit"), 4
                ),
                shell_updated(shell_thread("sess-2", run="s1", lastError="done"), 5),
            )
            assert notices_of(adapter, 3) == [
                ("k1", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
                ("k3", FAILED_NOTICE),
            ]


def test_watcher_early_seed_failure_reseeds_without_spamming_stale_failures(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        real_rows = DeliveryEngine.rows
        fail_once = True

        def flaky_seed_rows(self: DeliveryEngine, kind: str, name: str) -> Any:
            nonlocal fail_once
            if kind == "session" and name == "sess-2" and fail_once:
                fail_once = False
                raise OSError("transient read error during seed")
            return real_rows(self, kind, name)

        monkeypatch.setattr(DeliveryEngine, "rows", flaky_seed_rows)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            stale = (
                shell_thread("sess-1", run="old-1", lastError="stale-1"),
                shell_thread(
                    "sess-2",
                    run="old-2",
                    lastError="stale-2",
                    lastErrorClass="usage_limit",
                ),
            )
            fake.shell_send(shell_snapshot(10, *stale), ack=False)
            # Failed initial seed must request a fresh cold snapshot (no afterSequence).
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert fake.shell_payloads[1] == SHELL_BASE_PAYLOAD

            fake.shell_send(shell_snapshot(10, *stale), SYNCED)
            # Fresh failure on sess-3 notifies without any stale notices for sess-1/2.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-3", run="new-3", lastError="fresh"), 11
                )
            )
            assert notices_of(adapter, 1) == [("k3", FAILED_NOTICE)]


def test_watcher_failure_burst_skips_thread_log_reads_and_preserves_sub_gen(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")

        log_reads: list[tuple[str, str]] = []
        subs_for_calls: list[str] = []
        real_thread_log = core.thread_log
        real_subs_for = router.subscriptions_for
        real_rows = DeliveryEngine.rows
        fail_burst_once = False

        def spy_thread_log(project: str, thread_id: str) -> Any:
            log_reads.append((project, thread_id))
            return real_thread_log(project, thread_id)

        def spy_subs_for(session_id: str) -> Any:
            subs_for_calls.append(session_id)
            return real_subs_for(session_id)

        def flaky_rows(self: DeliveryEngine, kind: str, name: str) -> Any:
            nonlocal fail_burst_once
            if fail_burst_once and kind == "session" and name == "sess-2":
                fail_burst_once = False
                raise OSError("transient membership read error")
            return real_rows(self, kind, name)

        monkeypatch.setattr(core, "thread_log", spy_thread_log)
        monkeypatch.setattr(router, "subscriptions_for", spy_subs_for)
        monkeypatch.setattr(DeliveryEngine, "rows", flaky_rows)

        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            # Initial seed snapshot with usage_limit on sess-1 must not read .jsonl logs.
            fake.shell_send(
                shell_snapshot(
                    10,
                    shell_thread("sess-1", run="r0", lastErrorClass="usage_limit"),
                ),
                SYNCED,
            )
            assert log_reads == []
            assert subs_for_calls == []

            # A transient membership error during a failure-burst snapshot must propagate,
            # reconnect without advancing sequence, and perform zero log reads.
            fail_burst_once = True
            burst = shell_snapshot(
                20,
                shell_thread("sess-1", run="r0", lastErrorClass="usage_limit"),
                shell_thread("sess-2", run="r2", lastError="boom-2"),
                shell_thread("sess-3", run="r3", lastError="boom-3"),
            )
            fake.shell_send(burst, ack=False)
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert fake.shell_payloads[1] == {
                **SHELL_BASE_PAYLOAD,
                "afterSequence": 10,
            }

            # Replayed failure-burst snapshot delivers sess-2/3 with zero log reads while
            # keeping sess-1's seeded usage_limit suppression armed at its initial sub_gen.
            fake.shell_send(burst, SYNCED)
            assert sorted(notices_of(adapter, 2)) == [
                ("k2", FAILED_NOTICE),
                ("k3", FAILED_NOTICE),
            ]
            assert log_reads == []
            assert subs_for_calls == []

            # Consecutive usage_limit at the same sub_gen stays suppressed; sentinel proves it.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r4", lastErrorClass="usage_limit"), 21
                ),
                shell_updated(
                    shell_thread("sess-2", run="r5", lastError="sentinel"), 22
                ),
            )
            after_sentinel = notices_of(adapter, 3)
            assert len(after_sentinel) == 3
            assert after_sentinel[-1] == ("k2", FAILED_NOTICE)
            assert log_reads == []
            assert subs_for_calls == []

            # Bump sess-1's sub_gen on k1; a live thread.updated usage_limit now notifies
            # only because _subscribed_rows returns the new sub_gen (pruning the old entry).
            assert router.unsubscribe("sess-1", "k1", channel="p1") is True
            router.subscribe("sess-1", "k1", channel="p1")
            assert router.snapshot().active_sessions == frozenset()
            log_reads.clear()
            subs_for_calls.clear()

            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r6", lastErrorClass="usage_limit"), 23
                )
            )
            after_resub = notices_of(adapter, 4)
            assert len(after_resub) == 4
            assert after_resub[-1] == ("k1", USAGE_NOTICE)
            assert log_reads == []
            assert subs_for_calls == []
