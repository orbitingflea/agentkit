"""Pure unit tests for `FailureTracker` and T3 shell stream helper functions."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat._t3_failures import (
    FailureTracker,
    SubRow,
    failed_run_id,
    failure_notice,
    is_busy,
    is_delay,
    is_int_seq,
    parse_iso_utc,
    parse_snapshot_threads,
    thread_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS = frozenset(
    {
        "asyncio",
        "json",
        "logging",
        "os",
        "pathlib",
        "socket",
        "subprocess",
        "threading",
        "time",
        "websockets",
    }
)


def _thread(
    tid: str,
    *,
    status: str = "failed",
    run_id: str = "run-1",
    error_class: str | None = None,
    stop_requested: bool = False,
    completed_at: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {"id": tid, "status": status, "latestRunId": run_id}
    if error_class is not None:
        data["lastErrorClass"] = error_class
    if stop_requested:
        data["latestRunStopRequested"] = True
    if completed_at is not None:
        data["latestRunCompletedAt"] = completed_at
    data.update(extra)
    return data


def test_t3_failures_module_has_no_io_or_concurrency_imports() -> None:
    source = (REPO_ROOT / "src" / "agentkit" / "chat" / "_t3_failures.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            if node.module.startswith("agentkit.chat."):
                assert node.module == "agentkit.chat._bounded"
    assert imported.isdisjoint(_FORBIDDEN_IMPORTS)


def test_failure_tracker_seeding_reconcile_cutoff_and_retries() -> None:
    cutoff = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    subs_by_sid: dict[str, frozenset[SubRow]] = {
        "s1": frozenset({("t1", 1)}),
        "s2": frozenset({("t2", 1)}),
        "s3": frozenset({("t3", 1)}),
    }
    lookups: list[str] = []

    def lookup(sid: str) -> frozenset[SubRow]:
        lookups.append(sid)
        return subs_by_sid.get(sid, frozenset())

    tracker = FailureTracker(settle_delay=10.0, history_cutoff=cutoff)
    assert not tracker.seeded
    assert tracker.poll_timeout(100.0) == 1.0

    # Initial snapshot seeds all already-failed runs (even unsubscribed ones).
    tracker.apply_snapshot(
        {
            "s1": _thread("s1", run_id="seed-1"),
            "s_late": _thread("s_late", run_id="seed-late"),
        },
        100.0,
        lookup,
    )
    assert tracker.seeded
    assert tracker.pending == {}

    # Seeded runs stay quiet (even when subscribed later); non-failing & pre-cutoff skip subs.
    subs_by_sid["s_late"] = frozenset({("t_late", 1)})
    lookups.clear()
    tracker.reconcile("s1", _thread("s1", run_id="seed-1"), 101.0, lookup)
    tracker.reconcile("s_late", _thread("s_late", run_id="seed-late"), 101.0, lookup)
    tracker.reconcile("s2", _thread("s2", status="running", run_id="r1"), 101.0, lookup)
    old_ts = (cutoff - timedelta(seconds=1)).isoformat()
    tracker.reconcile(
        "s2", _thread("s2", run_id="old", completed_at=old_ts), 101.0, lookup
    )
    assert lookups == []
    assert tracker.pending == {}

    # Naive timestamp fails open; same run_id updates error_class without moving due.
    tracker.reconcile(
        "s2",
        _thread("s2", run_id="r2", completed_at="2020-01-01T00:00:00"),
        100.0,
        lookup,
    )
    assert tracker.pending["s2"].due == 110.0
    assert tracker.pending["s2"].error_class is None
    tracker.reconcile(
        "s2",
        _thread("s2", run_id="r2", error_class="auth_error"),
        105.0,
        lookup,
    )
    assert tracker.pending["s2"].due == 110.0
    assert tracker.pending["s2"].error_class == "auth_error"

    # Poll timeout is gated on synced and clamped to [0.0, 1.0].
    assert tracker.poll_timeout(109.5) == 1.0
    tracker.synced = True
    assert tracker.poll_timeout(109.5) == pytest.approx(0.5)
    assert tracker.poll_timeout(112.0) == 0.0

    # Retries cap delay at 5.0s and give up after 3 attempts (remembered per thread).
    entry = tracker.pending.pop("s2")
    tracker.retry_or_remember("s2", entry, [("t2", 1)], 110.0)
    assert tracker.pending["s2"].due == 115.0
    assert tracker.pending["s2"].attempts == 1
    tracker.retry_or_remember("s2", tracker.pending.pop("s2"), [("t2", 1)], 115.0)
    assert tracker.pending["s2"].attempts == 2
    tracker.retry_or_remember("s2", tracker.pending.pop("s2"), [("t2", 1)], 120.0)
    assert "s2" not in tracker.pending
    tracker.reconcile("s2", _thread("s2", run_id="r2"), 121.0, lookup)
    assert "s2" not in tracker.pending


def test_failure_tracker_usage_limit_sub_gen_partial_retry_and_reconnect() -> None:
    cutoff = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    subs: dict[str, frozenset[SubRow]] = {"s1": frozenset({("t1", 1)})}

    def lookup(sid: str) -> frozenset[SubRow]:
        return subs.get(sid, frozenset())

    tracker = FailureTracker(settle_delay=0.0, history_cutoff=cutoff)
    tracker.apply_snapshot({}, 0.0, lookup)
    tracker.synced = True

    # First usage_limit notifies t1 and arms suppression keyed by (s1, t1, gen=1).
    tracker.reconcile(
        "s1", _thread("s1", run_id="u1", error_class="usage_limit"), 1.0, lookup
    )
    entry = tracker.pending.pop("s1")
    assert tracker.resolve_due("s1", entry, subs["s1"]) == (
        failure_notice("usage_limit"),
        [("t1", 1)],
    )
    tracker.mark_delivered("s1", "t1", 1, entry)

    # Repeat usage_limit stays suppressed and advances ul_run_id to u2.
    tracker.reconcile(
        "s1", _thread("s1", run_id="u2", error_class="usage_limit"), 2.0, lookup
    )
    assert "s1" not in tracker.pending
    assert tracker.ul_suppressed[("s1", "t1", 1)] == "u2"

    # Reconnect while still failed on u2 preserves suppression.
    tracker.apply_snapshot(
        {"s1": _thread("s1", run_id="u2", error_class="usage_limit")}, 2.5, lookup
    )
    assert "s1" not in tracker.pending
    assert ("s1", "t1", 1) in tracker.ul_suppressed

    # Re-subscribing with a new sub_gen=2 unsuppresses t1 immediately; t2 joins too.
    subs["s1"] = frozenset({("t1", 2), ("t2", 1)})
    tracker.reconcile(
        "s1", _thread("s1", run_id="u3", error_class="usage_limit"), 3.0, lookup
    )
    entry = tracker.pending.pop("s1")
    assert tracker.resolve_due("s1", entry, subs["s1"]) == (
        failure_notice("usage_limit"),
        [("t1", 2), ("t2", 1)],
    )
    # Partial failure: t1 succeeds, t2 fails and retries without re-notifying t1.
    tracker.mark_delivered("s1", "t1", 2, entry)
    tracker.retry_or_remember("s1", entry, [("t2", 1)], 3.5)
    retry_entry = tracker.pending.pop("s1")
    assert tracker.resolve_due("s1", retry_entry, subs["s1"]) == (
        failure_notice("usage_limit"),
        [("t2", 1)],
    )
    tracker.mark_delivered("s1", "t2", 1, retry_entry)

    # Reconnect omitting s1 drops ul_suppressed (accepted drop-on-reconnect trade-off).
    tracker.apply_snapshot({}, 4.0, lookup)
    assert not tracker.ul_suppressed


def test_failure_tracker_busy_transitions_and_pure_helpers() -> None:
    cutoff = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    tracker = FailureTracker(settle_delay=1.0, history_cutoff=cutoff)
    assert tracker.sync_busy("s1", True) is True
    assert tracker.sync_busy("s1", True) is None
    assert tracker.sync_busy("s2", False) is None
    eff = tracker.handle_item(
        {
            "kind": "snapshot",
            "snapshot": {
                "snapshotSequence": 7,
                "threads": [
                    _thread("s2", status="running"),
                    _thread("s3", status="idle"),
                ],
            },
        },
        0.0,
        lambda _sid: frozenset(),
    )
    assert eff.authoritative_snapshot is True
    assert eff.busy_updates == (("s1", False), ("s2", True))
    assert tracker.last_seq == 7
    sync_eff = tracker.handle_item(
        {"kind": "synchronized"}, 0.0, lambda _s: frozenset()
    )
    assert sync_eff.reconcile_typing is True and tracker.synced is True
    assert tracker.on_disconnect() == {"s2"}
    assert tracker.busy_sessions == set()
    assert (tracker.synced, tracker.last_seq) == (False, None)

    assert is_busy({"status": "running"}) is True
    assert is_busy({"status": "waiting", "pendingRuntimeRequest": {"id": "r"}}) is False
    assert (
        is_busy(
            {
                "status": "completed",
                "pendingBackgroundTasks": [{"kind": "subagent"}],
            }
        )
        is True
    )
    assert (
        is_busy(
            {
                "status": "completed",
                "pendingBackgroundTasks": [{"kind": "command", "awaited": False}],
            }
        )
        is False
    )
    assert is_int_seq(5) is True
    assert is_int_seq(True) is False
    assert is_delay(0) is True
    assert is_delay(-1.0) is False
    assert is_delay(float("nan")) is False
    assert is_delay(False) is False
    assert thread_id({"id": "abc"}) == "abc"
    assert thread_id({"id": 123}) == ""
    assert failed_run_id(_thread("s1", run_id="r1")) == "r1"
    assert failed_run_id(_thread("s1", status="idle", run_id="r1")) == ""
    assert parse_snapshot_threads({"threads": [{"id": "a"}, "bad", {"id": 1}]}) == {
        "a": {"id": "a"}
    }
    ts = parse_iso_utc("2026-12-08T14:00:00+02:00")
    assert ts == datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    assert parse_iso_utc("2026-12-08T14:00:00") is None
    assert parse_iso_utc("2026-12-08Q14:00:00Z") is None
    with pytest.raises(ValueError, match="settle_delay"):
        FailureTracker(-0.5, cutoff)
