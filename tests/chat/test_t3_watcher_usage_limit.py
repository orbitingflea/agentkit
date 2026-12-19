"""Tests for `T3FailureWatcher` usage-limit notice suppression and recovery."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat
from support.t3_server import (
    AUTH_NOTICE,
    FAILED_NOTICE,
    SYNCED,
    USAGE_NOTICE,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

from agentkit.chat import MockRuntime
from agentkit.chat.t3code import T3FailureWatcher
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


def _notices(adapter: RecordingAdapter, count: int) -> list[tuple[str, str]]:
    return [(key, text) for _, key, text in adapter.wait_notices(count)]


def _usage(thread_id: str, run: str, seq: int) -> dict[str, Any]:
    return shell_updated(
        shell_thread(thread_id, run=run, lastErrorClass="usage_limit"), seq
    )


def test_watcher_suppresses_repeated_usage_limit_notices_until_recovery(
    fake: FakeT3, tmp_path: Path
) -> None:
    with watching(fake, tmp_path, settle_delay=0.1) as (_, adapter, _):
        fake.shell_send(shell_snapshot(1), SYNCED)

        # First usage_limit failure notifies once.
        fake.shell_send(_usage("sess-1", "run-1", 2))
        assert _notices(adapter, 1) == [("k1", USAGE_NOTICE)]

        # Subsequent retries / scheduled runs hitting usage_limit stay quiet,
        # including runs whose error class arrives after the initial failed event.
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="queued", run="run-2"), 3),
            shell_updated(shell_thread("sess-1", status="running", run="run-2"), 4),
            _usage("sess-1", "run-2", 5),
            shell_updated(shell_thread("sess-1", status="running", run="run-3"), 6),
            _usage("sess-1", "run-3", 7),
            shell_updated(shell_thread("sess-1", run="run-4"), 8),
            _usage("sess-1", "run-4", 9),
        )

        # Suppression is per thread: sess-2 still notifies on its first limit.
        fake.shell_send(_usage("sess-2", "run-1", 10))
        assert _notices(adapter, 2) == [
            ("k1", USAGE_NOTICE),
            ("k2", USAGE_NOTICE),
        ]

        # Recovery (completed) clears suppression; a later limit notifies once again.
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="completed", run="run-5"), 11),
            _usage("sess-1", "run-6", 12),
        )
        assert _notices(adapter, 3) == [
            ("k1", USAGE_NOTICE),
            ("k2", USAGE_NOTICE),
            ("k1", USAGE_NOTICE),
        ]

        # Another consecutive limit stays quiet (sess-3 sentinel fires first),
        # then idle clears suppression so a later limit notifies once again.
        fake.shell_send(
            _usage("sess-1", "run-7", 13),
            shell_updated(
                shell_thread("sess-3", run="run-1", lastError="sentinel"), 14
            ),
        )
        assert _notices(adapter, 4) == [
            ("k1", USAGE_NOTICE),
            ("k2", USAGE_NOTICE),
            ("k1", USAGE_NOTICE),
            ("k3", FAILED_NOTICE),
        ]
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="idle", run="run-7"), 15),
            _usage("sess-1", "run-8", 16),
        )
        assert _notices(adapter, 5) == [
            ("k1", USAGE_NOTICE),
            ("k2", USAGE_NOTICE),
            ("k1", USAGE_NOTICE),
            ("k3", FAILED_NOTICE),
            ("k1", USAGE_NOTICE),
        ]


def test_watcher_usage_limit_suppression_seeding_other_errors_and_failed_delivery(
    fake: FakeT3, tmp_path: Path
) -> None:
    attempts = 0
    exhausted = threading.Event()
    lock = threading.Lock()

    def flaky_notify(_project: str, key: str, _text: str) -> None:
        nonlocal attempts
        with lock:
            if key == "k3" and attempts < 3:
                attempts += 1
                if attempts == 3:
                    exhausted.set()
                raise RuntimeError("transient delivery outage")

    adapter = RecordingAdapter(on_notify=flaky_notify)
    with watching(fake, tmp_path, settle_delay=0.05, adapter=adapter):
        # sess-1 is already usage-limited at startup; retries stay quiet until recovery.
        fake.shell_send(
            shell_snapshot(
                1,
                shell_thread("sess-1", run="seed-1", lastErrorClass="usage_limit"),
            ),
            SYNCED,
        )
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="running", run="run-2"), 2),
            _usage("sess-1", "run-2", 3),
        )

        # sess-2 hits usage_limit, then an interrupted retry stays suppressed,
        # then a different error class notifies and clears usage_limit suppression.
        fake.shell_send(_usage("sess-2", "run-1", 4))
        assert _notices(adapter, 1) == [("k2", USAGE_NOTICE)]

        fake.shell_send(
            shell_updated(shell_thread("sess-2", status="interrupted", run="run-2"), 5),
            _usage("sess-2", "run-3", 6),
            shell_updated(
                shell_thread("sess-2", run="run-4", lastErrorClass="permission_error"),
                7,
            ),
        )
        assert _notices(adapter, 2) == [
            ("k2", USAGE_NOTICE),
            ("k2", AUTH_NOTICE),
        ]

        # After permission_error notified, a later usage_limit notifies again.
        fake.shell_send(_usage("sess-2", "run-5", 8))
        assert _notices(adapter, 3) == [
            ("k2", USAGE_NOTICE),
            ("k2", AUTH_NOTICE),
            ("k2", USAGE_NOTICE),
        ]

        # If all delivery attempts fail for sess-3, suppression is NOT armed.
        fake.shell_send(_usage("sess-3", "run-1", 9))
        assert exhausted.wait(timeout=5.0)
        fake.shell_send(_usage("sess-3", "run-2", 10))
        assert _notices(adapter, 4) == [
            ("k2", USAGE_NOTICE),
            ("k2", AUTH_NOTICE),
            ("k2", USAGE_NOTICE),
            ("k3", USAGE_NOTICE),
        ]

        # Once seeded sess-1 recovers, a new usage_limit notifies once.
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="completed", run="run-3"), 11),
            _usage("sess-1", "run-4", 12),
        )
        assert _notices(adapter, 5) == [
            ("k2", USAGE_NOTICE),
            ("k2", AUTH_NOTICE),
            ("k2", USAGE_NOTICE),
            ("k3", USAGE_NOTICE),
            ("k1", USAGE_NOTICE),
        ]


def test_watcher_usage_limit_suppression_clears_on_unsubscribe_rebind_and_inactive(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)

            # 1. Unsubscribe + running update clears suppression for sess-1.
            fake.shell_send(_usage("sess-1", "run-1", 2))
            assert _notices(adapter, 1) == [("k1", USAGE_NOTICE)]
            assert router.unsubscribe("sess-1", "k1", channel="p1")
            fake.shell_send(
                shell_updated(shell_thread("sess-1", status="running", run="run-2"), 3)
            )
            router.subscribe("sess-1", "k1", channel="p1")
            fake.shell_send(_usage("sess-1", "run-2", 4))
            assert _notices(adapter, 2) == [
                ("k1", USAGE_NOTICE),
                ("k1", USAGE_NOTICE),
            ]

            # 2. Unsubscribe + resent already-notified run clears suppression.
            assert router.unsubscribe("sess-1", "k1", channel="p1")
            fake.shell_send(_usage("sess-1", "run-2", 5))
            router.subscribe("sess-1", "k1", channel="p1")
            fake.shell_send(_usage("sess-1", "run-3", 6))
            assert _notices(adapter, 3) == [
                ("k1", USAGE_NOTICE),
                ("k1", USAGE_NOTICE),
                ("k1", USAGE_NOTICE),
            ]

            # 3. Rebinding sess-1 from k1 to k2 with no intervening event notifies k2.
            assert router.unsubscribe("sess-1", "k1", channel="p1")
            router.subscribe("sess-1", "k2", channel="p1")
            fake.shell_send(_usage("sess-1", "run-4", 7))
            assert _notices(adapter, 4) == [
                ("k1", USAGE_NOTICE),
                ("k1", USAGE_NOTICE),
                ("k1", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
            ]

            # 4. Leaving active threads (archive, removed) clears suppression.
            fake.shell_send(_usage("sess-3", "run-1", 8))
            assert _notices(adapter, 5)[-1] == ("k3", USAGE_NOTICE)
            fake.shell_send(
                {
                    **shell_updated(shell_thread("sess-3", run="run-1"), 9),
                    "location": "archive",
                },
                _usage("sess-3", "run-2", 10),
            )
            assert _notices(adapter, 6)[-1] == ("k3", USAGE_NOTICE)

            fake.shell_send(
                {"kind": "thread.removed", "sequence": 11, "threadId": "sess-3"},
                _usage("sess-3", "run-3", 12),
            )
            assert _notices(adapter, 7)[-1] == ("k3", USAGE_NOTICE)

            # Project-only refresh and trimmed post-seed snapshots must not clear
            # suppression for omitted settled threads.
            refresh = {
                **shell_snapshot(99),
                "resolvedRepositoryIdentityRoots": ["/repo"],
            }
            fake.shell_send(refresh)
            fake.shell_send(
                _usage("sess-3", "run-4", 13),
                shell_updated(
                    shell_thread("sess-2", run="run-1", lastError="sentinel"), 14
                ),
            )
            assert _notices(adapter, 8)[-1] == ("k2", FAILED_NOTICE)

            # Cold reconnect while sess-3 is still failed on suppressed run-4 keeps
            # suppression (ul_suppressed advanced to run-4 on the live suppressed run).
            fake.shell_drop()
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            fake.shell_send({"kind": "snapshot-required"}, ack=False)
            fake.wait_for(lambda: len(fake.shell_payloads) == 3)
            fake.shell_send(
                shell_snapshot(
                    15,
                    shell_thread("sess-3", run="run-4", lastErrorClass="usage_limit"),
                ),
                SYNCED,
            )
            fake.shell_send(
                _usage("sess-3", "run-4", 16),
                _usage("sess-3", "run-5", 17),
                shell_updated(
                    shell_thread("sess-2", run="run-2", lastError="sentinel-2"), 18
                ),
            )
            assert _notices(adapter, 9)[-1] == ("k2", FAILED_NOTICE)

            # Cold reconnect omitting sess-3 drops ul_suppressed (accepted trade-off),
            # while already-notified run-3 stays blocked and new run-6 notifies once.
            fake.shell_send(
                shell_updated(shell_thread("sess-2", status="running", run="run-3"), 19)
            )
            fake.shell_drop()
            fake.wait_for(lambda: len(fake.shell_payloads) == 4)
            assert "afterSequence" not in fake.shell_payloads[3]
            fake.shell_send(
                shell_snapshot(
                    20, shell_thread("sess-2", status="running", run="run-3")
                ),
                SYNCED,
            )
            fake.shell_send(
                _usage("sess-3", "run-3", 21),
                _usage("sess-3", "run-6", 22),
            )
            assert _notices(adapter, 10)[-1] == ("k3", USAGE_NOTICE)

            # When a post-seed snapshot shows sess-3 recovered, suppression clears.
            fake.shell_send(
                shell_snapshot(
                    23, shell_thread("sess-3", status="completed", run="run-7")
                ),
                SYNCED,
            )
            fake.shell_send(_usage("sess-3", "run-8", 24))
            assert _notices(adapter, 11)[-1] == ("k3", USAGE_NOTICE)


def test_watcher_partial_retry_and_late_bound_seeded_failure(
    fake: FakeT3, tmp_path: Path
) -> None:
    k2_attempts = 0

    def flaky_k2(_project: str, key: str, _text: str) -> None:
        nonlocal k2_attempts
        if key == "k2":
            k2_attempts += 1
            if k2_attempts == 1:
                raise RuntimeError("transient k2 send error")

    adapter = RecordingAdapter(on_notify=flaky_k2)
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        core.ensure_thread("p1", "k2")
        router.subscribe("sess-1", "k2", channel="p1")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            # t3-late-seed is already failed at startup before any subscription exists.
            fake.shell_send(
                shell_snapshot(
                    1, shell_thread("t3-late-seed", run="seed-late", lastError="old")
                ),
                SYNCED,
            )
            router.bind_thread("p1", "k-late", "t3-late-seed")
            fake.shell_send(
                shell_updated(
                    shell_thread("t3-late-seed", run="seed-late", lastError="old"), 2
                )
            )
            # sess-1 notifies k1 and k2; k2 fails once and retries without re-notifying k1.
            fake.shell_send(_usage("sess-1", "u1", 3))
            notices = _notices(adapter, 2)
            assert sorted(notices) == [("k1", USAGE_NOTICE), ("k2", USAGE_NOTICE)]
            assert k2_attempts == 2
