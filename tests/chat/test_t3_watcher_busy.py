"""Tests for `T3FailureWatcher` busy tracking, background tasks, and lookup filtering."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import RecordingAdapter, chat
from support.t3_server import (
    FAILED_NOTICE,
    SHELL_BASE_PAYLOAD,
    SYNCED,
    USAGE_NOTICE,
    FakeT3,
    busy_of,
    make_t3_runtime,
    notices_of,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

from agentkit.chat import MockRuntime
from agentkit.chat._router_engine import DeliveryEngine
from agentkit.chat.t3code import T3FailureWatcher


def test_watcher_signals_busy_only_on_transitions(fake: FakeT3, tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with watching(fake, tmp_path, settle_delay=0.0, adapter=adapter):
        approval = {"requestId": "req-1"}
        fake.shell_send(
            shell_snapshot(
                1,
                shell_thread("sess-1", status="running"),
                shell_thread("sess-2", status="idle"),
                shell_thread(
                    "sess-3", status="waiting", pendingRuntimeRequest=approval
                ),
            ),
            SYNCED,
        )
        # Threads already busy at startup light up right away.
        assert busy_of(adapter, 1) == [("k1", True)]
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="running"), 2),
            shell_updated(shell_thread("sess-2", status="queued"), 3),
            shell_updated(shell_thread("sess-3", status="waiting"), 4),
            shell_updated(shell_thread("sess-3", status="preparing"), 5),
            shell_updated(shell_thread("sess-1", status="idle"), 6),
            {
                **shell_updated(shell_thread("sess-2", status="running"), 7),
                "location": "x",
            },
            shell_updated(shell_thread("sess-3", status="idle", project="proj-2"), 8),
            shell_updated(shell_thread("sess-1", status="starting"), 9),
            {"kind": "thread.removed", "sequence": 10, "threadId": "sess-1"},
        )
        assert busy_of(adapter, 8) == [
            ("k1", True),
            ("k2", True),
            ("k3", True),
            ("k1", False),
            ("k2", False),
            ("k3", False),
            ("k1", True),
            ("k1", False),
        ]
        assert adapter.notices == []


def test_watcher_clears_busy_on_disconnect_and_close(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with watching(fake, tmp_path, settle_delay=0.0, adapter=adapter) as (_, _, w):
        running = [shell_thread(f"sess-{n}", status="running") for n in (1, 2)]
        fake.shell_send(shell_snapshot(10), SYNCED)
        fake.shell_drop()
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert fake.shell_payloads[1] == {**SHELL_BASE_PAYLOAD, "afterSequence": 10}
        fake.shell_send(
            shell_updated(running[0], 11), shell_updated(running[1], 12), SYNCED
        )
        assert sorted(busy_of(adapter, 2)) == [("k1", True), ("k2", True)]

        # snapshot-required on a resumed stream keeps busy until the new snapshot.
        fake.shell_send({"kind": "snapshot-required"}, ack=False)
        fake.wait_for(lambda: len(fake.shell_payloads) == 3)
        assert fake.shell_payloads[2] == SHELL_BASE_PAYLOAD
        fake.shell_send(shell_snapshot(20, running[0]), SYNCED)
        assert busy_of(adapter, 3)[2:] == [("k2", False)]

        # A disconnect clears busy, then a full snapshot lights it up again.
        fake.shell_drop()
        fake.wait_for(lambda: len(fake.shell_payloads) == 4)
        assert fake.shell_payloads[3] == SHELL_BASE_PAYLOAD
        assert busy_of(adapter, 4)[3:] == [("k1", False)]
        fake.shell_send(shell_snapshot(30, running[0]), SYNCED)
        assert busy_of(adapter, 5)[4:] == [("k1", True)]

        w.close()
        assert [(key, state) for _, key, state in adapter.busy[5:]] == [("k1", False)]


def test_watcher_busy_failures_do_not_block_failure_notices(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def fail_busy(_project: str, _key: str, _busy: bool) -> None:
        raise RuntimeError("typing failed")

    adapter = RecordingAdapter(on_set_busy=fail_busy)
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        watching(fake, tmp_path, settle_delay=0.0, adapter=adapter),
    ):
        fake.shell_send(shell_snapshot(1), SYNCED)
        fake.shell_send(shell_updated(shell_thread("sess-1", status="running"), 2))
        fake.shell_send(shell_updated(shell_thread("sess-1", lastError="boom"), 3))
        assert notices_of(adapter, 1) == [("k1", FAILED_NOTICE)]
        assert busy_of(adapter, 2) == [("k1", True), ("k1", False)]
    assert "T3 busy update for thread sess-1 failed" in caplog.text


def test_watcher_handles_background_tasks_bad_status_and_dropped_session(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            nonblocking = {"id": "req-1", "blocking": False}
            subagent = [{"taskId": "sub-1", "kind": "subagent"}]
            daemon_cmd = [
                {"taskId": "cmd-1", "kind": "command", "awaited": False},
                {"kind": {"bad": 1}},
                "not-a-dict",
            ]
            fake.shell_send(
                shell_snapshot(
                    1,
                    shell_thread(
                        "sess-1", status="completed", pendingBackgroundTasks=subagent
                    ),
                    shell_thread(
                        "sess-2", status="waiting", pendingRuntimeRequest=nonblocking
                    ),
                    shell_thread(
                        "sess-3", status="completed", pendingBackgroundTasks=daemon_cmd
                    ),
                ),
                SYNCED,
            )
            assert busy_of(adapter, 1) == [("k1", True)]
            # Unhashable status must not crash the watcher; cached session clears even
            # when the session later has no subscription (e.g. it unsubscribed).
            monkeypatch.setattr(DeliveryEngine, "rows", lambda _self, _k, _n: [])
            fake.shell_send(
                shell_updated(shell_thread("sess-2", status=cast(Any, {"bad": 1})), 2),
                shell_updated(shell_thread("sess-1", status="completed"), 3),
            )
            assert busy_of(adapter, 2) == [("k1", True), ("k1", False)]


def test_watcher_skips_subscription_lookup_on_unrelated_updates(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2"):
            router.on_message("p1", key, "hi")
        real_rows = DeliveryEngine.rows
        lookups: list[str] = []

        def tracked_rows(self: DeliveryEngine, kind: str, name: str) -> Any:
            if kind == "session":
                lookups.append(name)
                if name.startswith("foreign-unrelated"):
                    raise OSError("transient subscriptions.json read error")
            return real_rows(self, kind, name)

        monkeypatch.setattr(DeliveryEngine, "rows", tracked_rows)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(
                shell_snapshot(
                    1,
                    shell_thread("foreign-unrelated-seeded", run="r0", lastError="old"),
                ),
                SYNCED,
            )

            # Active non-failing updates across foreign and subscribed threads must not
            # query membership rows or reconnect on transient foreign read errors.
            fake.shell_send(
                shell_updated(
                    shell_thread("foreign-unrelated", status="queued", run="r1"), 2
                ),
                shell_updated(
                    shell_thread("foreign-unrelated", status="running", run="r1"), 3
                ),
                shell_updated(
                    shell_thread("foreign-unrelated", status="completed", run="r1"), 4
                ),
                shell_updated(
                    shell_thread("foreign-unrelated", status="idle", run="r1"), 5
                ),
                shell_updated(
                    shell_thread("foreign-unrelated", status="interrupted", run="r2"),
                    6,
                ),
                shell_updated(shell_thread("sess-1", status="running", run="r1"), 7),
                shell_updated(shell_thread("sess-1", status="completed", run="r1"), 8),
            )
            assert lookups == []
            assert len(fake.shell_payloads) == 1

            # Deliver one failure on sess-1 so (sess-1, k1, r2) is remembered as notified.
            fake.shell_send(
                shell_updated(shell_thread("sess-1", run="r2", lastError="boom"), 9)
            )
            assert notices_of(adapter, 1) == [("k1", FAILED_NOTICE)]
            lookups.clear()

            # Post-seed snapshot containing non-failing, stop-requested, pre-cutoff,
            # and startup-seeded threads must not query membership rows.
            old_ts = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
            fake.shell_send(
                shell_snapshot(
                    10,
                    shell_thread(
                        "foreign-unrelated-running", status="running", run="r3"
                    ),
                    shell_thread(
                        "foreign-unrelated-stopped",
                        run="r4",
                        latestRunStopRequested=True,
                    ),
                    shell_thread(
                        "foreign-unrelated-old",
                        run="r5",
                        latestRunCompletedAt=old_ts,
                    ),
                    shell_thread("foreign-unrelated-seeded", run="r0", lastError="old"),
                ),
                SYNCED,
            )
            assert lookups == []
            assert len(fake.shell_payloads) == 1

            # Arm usage_limit suppression on sess-2, then recover via completed:
            # recovery and subsequent non-failing updates must not query subscriptions.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-2", run="u1", lastErrorClass="usage_limit"), 11
                )
            )
            assert notices_of(adapter, 2) == [
                ("k1", FAILED_NOTICE),
                ("k2", USAGE_NOTICE),
            ]
            lookups.clear()

            fake.shell_send(
                shell_updated(shell_thread("sess-2", status="completed", run="u2"), 12),
                shell_updated(shell_thread("sess-2", status="running", run="u3"), 13),
            )
            assert lookups == []

            # Suppression really cleared on recovery: next usage_limit notifies again.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-2", run="u3", lastErrorClass="usage_limit"), 14
                )
            )
            assert notices_of(adapter, 3) == [
                ("k1", FAILED_NOTICE),
                ("k2", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
            ]
