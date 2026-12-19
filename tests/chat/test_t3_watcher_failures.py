"""Tests for `T3FailureWatcher` failure notices, cutoff filtering, retries, and config."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat
from support.t3_server import (
    AUTH_NOTICE,
    FAILED_NOTICE,
    SHELL_BASE_PAYLOAD,
    SYNCED,
    USAGE_NOTICE,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat.t3code import T3FailureWatcher, T3Runtime
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


def _notices(adapter: RecordingAdapter, count: int) -> list[tuple[str, str]]:
    return [(key, text) for _, key, text in adapter.wait_notices(count)]


def test_watcher_seeds_old_failures_and_notifies_new_run_once(
    fake: FakeT3, tmp_path: Path
) -> None:
    with watching(fake, tmp_path, settle_delay=0.2) as (core, adapter, _):
        assert fake.shell_payloads == [SHELL_BASE_PAYLOAD]
        old = shell_thread("sess-1", run="old", lastError="old boom")
        fake.shell_send(shell_snapshot(5, old), SYNCED, ping=True)
        assert fake.pongs == [{"_tag": "Pong"}]

        started = time.monotonic()
        failed = shell_thread("sess-2", lastError="/private/path: internal secret")
        fake.shell_send(shell_updated(failed, 6))
        assert _notices(adapter, 1) == [("k2", FAILED_NOTICE)]
        assert time.monotonic() - started >= 0.2
        assert [m.text for m in core.list_messages("p1", "k2")] == ["hi"]

        # T3 resends unchanged shells; the same run stays quiet, a new run notifies.
        fake.shell_send(shell_updated(shell_thread("sess-2", lastError="again"), 7))
        fake.shell_send(
            shell_updated(
                shell_thread("sess-2", run="run-2", lastErrorClass="permission_error"),
                8,
            )
        )
        assert _notices(adapter, 2) == [
            ("k2", FAILED_NOTICE),
            ("k2", AUTH_NOTICE),
        ]


def test_watcher_cancels_notice_when_t3_retries_before_settle(
    fake: FakeT3, tmp_path: Path
) -> None:
    with watching(fake, tmp_path, settle_delay=0.3) as (_, adapter, _):
        fake.shell_send(shell_snapshot(1), SYNCED)
        fake.shell_send(shell_updated(shell_thread("sess-1", lastError="flaky"), 2))
        fake.shell_send(shell_updated(shell_thread("sess-3", lastError="flaky"), 3))
        fake.shell_send(
            shell_updated(shell_thread("sess-1", status="running", run="run-2"), 4),
            {"kind": "thread.removed", "sequence": 5, "threadId": "sess-3"},
        )
        fake.shell_send(shell_updated(shell_thread("sess-2", lastError="last"), 6))
        # A surviving notice would fire before the later sess-2 one.
        assert _notices(adapter, 1) == [("k2", FAILED_NOTICE)]


def test_watcher_ignores_stopped_foreign_and_unknown_threads(
    fake: FakeT3, tmp_path: Path
) -> None:
    with watching(fake, tmp_path, settle_delay=0.0) as (_, adapter, _):
        fake.shell_send(shell_snapshot(1), SYNCED)
        fake.shell_send(
            shell_updated(shell_thread("sess-1", latestRunStopRequested=True), 2),
            shell_updated(shell_thread("t3-foreign", project="proj-2"), 3),
            shell_updated(shell_thread("t3-only"), 4),
            {**shell_updated(shell_thread("sess-3"), 5), "location": "archive"},
        )
        usage = shell_thread("sess-2", lastErrorClass="usage_limit", lastError="429")
        fake.shell_send(shell_updated(usage, 6))
        assert _notices(adapter, 1) == [("k2", USAGE_NOTICE)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"settle_delay": -1.0}, "settle_delay"),
        ({"settle_delay": float("inf")}, "settle_delay"),
        ({"settle_delay": True}, "settle_delay"),
        ({"reconnect_delays": ()}, "reconnect_delays"),
        ({"reconnect_delays": (1.0, float("nan"))}, "reconnect_delays"),
        ({"reconnect_delays": (False,)}, "reconnect_delays"),
    ],
)
def test_watcher_rejects_invalid_config(
    fake: FakeT3, tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    with (
        chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router),
        pytest.raises(ValueError, match=match),
    ):
        T3FailureWatcher(router, make_t3_runtime(fake), **cast(Any, kwargs))


def test_watcher_retries_failed_notify_and_follows_moved_project(
    fake: FakeT3, tmp_path: Path
) -> None:
    attempts = 0

    def flaky_notify(_project: str, key: str, _text: str) -> None:
        nonlocal attempts
        if key == "k1":
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient send error")

    adapter = RecordingAdapter(on_notify=flaky_notify)
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2"):
            router.on_message("p1", key, "hi")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.1, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            # A bound thread keeps its single notice when T3 moves it to a project.
            fake.shell_send(
                shell_updated(shell_thread("sess-2"), 2),
                shell_updated(shell_thread("sess-2", project="proj-2"), 3),
                shell_updated(shell_thread("sess-1"), 4),
            )
            assert sorted(_notices(adapter, 2)) == [
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
            ]
            assert attempts == 2


def test_attach_only_watcher_notifies_bound_threads_across_projects(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    runtime = T3Runtime(base_url=fake.base_url, token="secret")
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        router.bind_thread("p1", "k1", "t3-a")
        router.bind_thread("p2", "k2", "t3-b")
        with T3FailureWatcher(
            router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            fake.shell_send(shell_updated(shell_thread("t3-only", project="proj-3"), 2))
            fake.shell_send(shell_updated(shell_thread("t3-a", project="proj-1"), 3))
            assert _notices(adapter, 1) == [("k1", FAILED_NOTICE)]
            fake.shell_send(shell_updated(shell_thread("t3-b", project="proj-2"), 4))
            assert _notices(adapter, 2) == [
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
            ]


def test_watcher_suppresses_pre_startup_failures_and_fails_open_on_invalid_timestamps(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            # Bind a thread after watcher startup (not present in first snapshot).
            router.bind_thread("p1", "k-late", "t3-late")

            now_utc = datetime.now(UTC)
            old_utc = (now_utc - timedelta(seconds=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
            old_offset = (
                (now_utc - timedelta(seconds=120))
                .astimezone(timezone(timedelta(hours=2)))
                .isoformat()
            )
            fresh_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            fresh_offset = now_utc.isoformat()

            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="old-z", latestRunCompletedAt=old_utc),
                    2,
                ),
                shell_updated(
                    shell_thread(
                        "sess-2", run="old-off", latestRunCompletedAt=old_offset
                    ),
                    3,
                ),
                shell_updated(
                    shell_thread(
                        "t3-late", run="old-late", latestRunCompletedAt=old_utc
                    ),
                    4,
                ),
            )
            # Naive and malformed timestamps fail open; fresh timestamps notify.
            fake.shell_send(
                shell_updated(
                    shell_thread(
                        "sess-3",
                        run="naive",
                        latestRunCompletedAt="2020-01-01T00:00:00",
                    ),
                    5,
                ),
                shell_updated(
                    shell_thread(
                        "sess-1",
                        run="bad-ts",
                        latestRunCompletedAt="2020-01-01Q00:00:00Z",
                    ),
                    6,
                ),
                shell_updated(
                    shell_thread(
                        "sess-2", run="fresh-z", latestRunCompletedAt=fresh_utc
                    ),
                    7,
                ),
                shell_updated(
                    shell_thread(
                        "t3-late", run="fresh-late", latestRunCompletedAt=fresh_offset
                    ),
                    8,
                ),
            )
            assert _notices(adapter, 4) == [
                ("k3", FAILED_NOTICE),
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
                ("k-late", FAILED_NOTICE),
            ]
            # Cutoff-suppressed runs were not marked notified, so a fresh update notifies.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="old-z", latestRunCompletedAt=fresh_utc),
                    9,
                ),
                shell_updated(
                    shell_thread(
                        "sess-2", run="old-off", latestRunCompletedAt=fresh_utc
                    ),
                    10,
                ),
                shell_updated(
                    shell_thread(
                        "t3-late", run="old-late", latestRunCompletedAt=fresh_utc
                    ),
                    11,
                ),
            )
            assert _notices(adapter, 7)[4:] == [
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
                ("k-late", FAILED_NOTICE),
            ]
