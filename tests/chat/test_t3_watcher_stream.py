"""Tests for `T3FailureWatcher` shell streaming, reconnects, snapshots, close, and 1009."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat
from support.t3_server import (
    FAILED_NOTICE,
    SHELL_BASE_PAYLOAD,
    SYNCED,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

import agentkit.chat._t3_client as t3_client_mod
from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat.t3code import T3FailureWatcher
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


def _notices(adapter: RecordingAdapter, count: int) -> list[tuple[str, str]]:
    return [(key, text) for _, key, text in adapter.wait_notices(count)]


def _busy(adapter: RecordingAdapter, count: int) -> list[tuple[str, bool]]:
    return [(key, state) for _, key, state in adapter.wait_busy(count)]


def test_watcher_accepts_initial_snapshot_over_16_mib(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        watching(fake, tmp_path, settle_delay=0.0) as (_, adapter, _),
    ):
        bloated = shell_thread(
            "t3-idle-subagent",
            status="idle",
            title="x" * (16 * 1024 * 1024 + 512 * 1024),
        )
        fake.shell_send(shell_snapshot(1, bloated), SYNCED)
        assert len(fake.shell_payloads) == 1
        records = [r for r in caplog.records if r.name == "agentkit.chat.t3code"]
        assert [r.levelno for r in records] == [logging.WARNING]
        assert "large" in records[0].message.lower()
        fake.shell_send(shell_updated(shell_thread("sess-2", lastError="boom"), 2))
        assert _notices(adapter, 1) == [("k2", FAILED_NOTICE)]


@pytest.mark.parametrize("recovered", [False, True])
def test_watcher_holds_notice_across_reconnect_until_resync(
    fake: FakeT3, tmp_path: Path, recovered: bool
) -> None:
    with watching(fake, tmp_path, settle_delay=0.2) as (_, adapter, _):
        fake.shell_send(shell_snapshot(10), SYNCED)
        fake.shell_send(shell_updated(shell_thread("sess-1", lastError="boom"), 11))
        fake.shell_drop()
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert fake.shell_payloads[1] == {
            **SHELL_BASE_PAYLOAD,
            "afterSequence": 11,
        }
        time.sleep(0.3)
        # Two acked chunks prove the watcher looped past the due time unsynced.
        foreign = shell_thread("sess-9", project="proj-2")
        fake.shell_send(shell_updated(foreign, 12))
        fake.shell_send(shell_updated(foreign, 13))
        assert adapter.notices == []

        if recovered:
            idle = shell_thread("sess-1", status="idle")
            fake.shell_send(shell_updated(idle, 14), SYNCED)
            fake.shell_send(shell_updated(shell_thread("sess-2", lastError="last"), 15))
            expected = ("k2", FAILED_NOTICE)
        else:
            fake.shell_send(SYNCED)
            expected = ("k1", FAILED_NOTICE)
        assert _notices(adapter, 1) == [expected]


def test_watcher_snapshot_required_resubscribes_and_reconciles(
    fake: FakeT3, tmp_path: Path
) -> None:
    with watching(fake, tmp_path, settle_delay=0.2) as (_, adapter, _):
        idle = [shell_thread(f"sess-{n}", status="idle") for n in (1, 2, 3)]
        fake.shell_send(shell_snapshot(10, *idle), SYNCED)
        fake.shell_send(shell_updated(shell_thread("sess-3", lastError="gone"), 11))
        fake.shell_send(shell_updated(shell_thread("sess-2", lastError="kept"), 12))
        # Project-only refresh snapshots carry no threads and must not reconcile.
        refresh = {**shell_snapshot(99), "resolvedRepositoryIdentityRoots": ["/repo"]}
        fake.shell_send(refresh)
        fake.shell_drop()
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert fake.shell_payloads[1]["afterSequence"] == 12

        # The watcher drops this socket before acking and subscribes afresh.
        fake.shell_send({"kind": "snapshot-required"}, ack=False)
        fake.wait_for(lambda: len(fake.shell_payloads) == 3)
        assert fake.shell_payloads[2] == SHELL_BASE_PAYLOAD
        fake.shell_send(
            shell_snapshot(
                30,
                shell_thread("sess-1", lastError="while away"),
                shell_thread("sess-2", lastError="kept"),
                shell_thread("sess-3", status="idle"),
            ),
            SYNCED,
        )
        assert _notices(adapter, 2) == [
            ("k2", FAILED_NOTICE),
            ("k1", FAILED_NOTICE),
        ]


def test_watcher_close_is_prompt_while_streaming(fake: FakeT3, tmp_path: Path) -> None:
    before = set(threading.enumerate())
    with watching(fake, tmp_path, settle_delay=0.0) as (_, _, watcher):
        watcher_threads = [
            t
            for t in threading.enumerate()
            if t not in before and t.name == "agentkit-chat-t3-failure-watcher"
        ]
        assert len(watcher_threads) == 1
        fake.shell_send(shell_snapshot(1), SYNCED)
        started = time.monotonic()
        watcher.close()
        assert time.monotonic() - started < 1.0
        assert not watcher_threads[0].is_alive()
        watcher.close()


def test_watcher_close_is_prompt_during_backoff_and_logs_safely(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake.ws_rejects = [503, 503]
    with (
        chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router),
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
    ):
        watcher = T3FailureWatcher(
            router, make_t3_runtime(fake), reconnect_delays=(0.0, 30.0)
        )
        fake.wait_for(lambda: len(fake.http_requests) == 2)
        started = time.monotonic()
        watcher.close()
        assert time.monotonic() - started < 1.0
    assert (
        "T3 failure watcher disconnected: T3 websocket connection failed: HTTP 503"
        in caplog.text
    )
    assert "SECRET" not in caplog.text


def test_watcher_does_not_advance_sequence_when_thread_apply_raises(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        router.on_message("p1", "k1", "hi")
        real_subs = router.subscriptions_for
        fail_once = True

        def flaky_subs(session_id: str) -> Any:
            nonlocal fail_once
            if session_id == "sess-1" and fail_once:
                fail_once = False
                raise OSError("transient read error")
            return real_subs(session_id)

        monkeypatch.setattr(router, "subscriptions_for", flaky_subs)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(10), SYNCED)
            # Apply raises before _advance; watcher must reconnect at seq 10, not 11.
            fake.shell_send(
                shell_updated(shell_thread("sess-1", lastError="boom"), 11), ack=False
            )
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert fake.shell_payloads[1] == {
                **SHELL_BASE_PAYLOAD,
                "afterSequence": 10,
            }
            fake.shell_send(
                shell_updated(shell_thread("sess-1", lastError="boom"), 11), SYNCED
            )
            assert _notices(adapter, 1) == [("k1", FAILED_NOTICE)]


def test_watcher_cold_snapshot_required_clears_busy_and_applies_backoff(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = RecordingAdapter()
    with (
        chat(tmp_path, adapter, MockRuntime()) as (_, router),
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
    ):
        router.on_message("p1", "k1", "hi")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.25,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(
                shell_snapshot(10, shell_thread("sess-1", status="running")), SYNCED
            )
            assert _busy(adapter, 1) == [("k1", True)]

            sent_at = time.monotonic()
            fake.shell_send({"kind": "snapshot-required"}, ack=False)
            assert _busy(adapter, 2) == [("k1", True), ("k1", False)]
            assert time.monotonic() - sent_at < 0.15
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert time.monotonic() - sent_at >= 0.2
            assert fake.shell_payloads[1] == SHELL_BASE_PAYLOAD
    assert any(
        r.name == "agentkit.chat.t3code" and r.levelno == logging.WARNING
        for r in caplog.records
    )


def test_watcher_ws_1009_logs_error_clears_busy_before_wait_and_repeats(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(t3_client_mod, "_OVERSIZE_RETRY_DELAY", 0.25)
    monkeypatch.setattr(t3_client_mod, "_WS_MAX_BYTES", 4096)
    adapter = RecordingAdapter()
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        watching(fake, tmp_path, settle_delay=0.0, adapter=adapter),
    ):
        fake.shell_send(
            shell_snapshot(1, shell_thread("sess-1", status="running")), SYNCED
        )
        assert _busy(adapter, 1) == [("k1", True)]

        first_drop = time.monotonic()
        fake.shell_drop(1009, "REASON-SECRET")
        assert _busy(adapter, 2) == [("k1", True), ("k1", False)]
        assert time.monotonic() - first_drop < 0.15
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert time.monotonic() - first_drop >= 0.2

        # Recover cleanly, then hit a second, client-sent 1009; both must log ERROR.
        fake.shell_send(shell_snapshot(2), SYNCED)
        second_drop = time.monotonic()
        fake.shell_send(
            shell_snapshot(3, shell_thread("t3-big", status="idle", title="x" * 6000)),
            ack=False,
        )
        fake.wait_for(lambda: len(fake.shell_payloads) == 3)
        assert time.monotonic() - second_drop >= 0.2

    errors = [
        r.message
        for r in caplog.records
        if r.name == "agentkit.chat.t3code" and r.levelno == logging.ERROR
    ]
    assert len(errors) == 2
    assert "rcvd=1009" in errors[0] and "4096" in errors[0]
    assert "sent=1009" in errors[1] and "4096" in errors[1]
    assert "REASON-SECRET" not in "\n".join(errors)


def test_watcher_warns_on_large_utf8_authoritative_snapshot_only(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(t3_client_mod, "_WS_MAX_BYTES", 4096)
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        watching(fake, tmp_path, settle_delay=0.0),
    ):
        # Small authoritative snapshot (< 1024 UTF-8 bytes) stays silent.
        fake.shell_send(shell_snapshot(1), SYNCED)
        # Large project-only snapshot (> 1024 UTF-8 bytes) stays silent.
        project_only = {
            **shell_snapshot(2),
            "resolvedRepositoryIdentityRoots": ["/repo/" + "a" * 1500],
        }
        fake.shell_send(project_only)
        assert not [r for r in caplog.records if r.name == "agentkit.chat.t3code"]

        # Multi-byte UTF-8 snapshot: < 1024 Python chars, > 1024 UTF-8 bytes.
        assert fake.shell is not None
        emoji_snapshot = shell_snapshot(
            3, shell_thread("sess-1", status="idle", title="😀" * 350)
        )
        encoded_len = len(
            json.dumps(
                [
                    {
                        "_tag": "Chunk",
                        "requestId": fake.shell[1],
                        "values": [emoji_snapshot],
                    }
                ],
                ensure_ascii=False,
            ).encode("utf-8")
        )
        assert len(json.dumps(emoji_snapshot, ensure_ascii=False)) < 1024
        assert encoded_len > 1024
        fake.shell_send(emoji_snapshot)
        records = [r for r in caplog.records if r.name == "agentkit.chat.t3code"]
        assert [r.levelno for r in records] == [logging.WARNING]
        assert str(encoded_len) in records[0].message
