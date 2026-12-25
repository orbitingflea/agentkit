from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    CallRecord,
    list_calls,
    prune_transcripts,
    read_call,
    save_call,
)
from agentkit.agent._store import _PRUNE

MakeRecord = Callable[..., CallRecord]

EXPECTED_INDEXES = {
    "agent_call_written",
    "agent_call_source_written",
    "agent_call_runner_written",
    "agent_call_payload_written",
}


def _sql(path: Path, statement: str, params: tuple[Any, ...] = ()) -> list[Any]:
    with contextlib.closing(sqlite3.connect(path)) as con, con:
        return con.execute(statement, params).fetchall()


def _index_names(path: Path) -> set[str]:
    rows = _sql(
        path,
        "SELECT name FROM sqlite_master WHERE type = 'index'"
        " AND tbl_name = 'agent_call' AND name NOT LIKE 'sqlite_%'",
    )
    return {row[0] for row in rows}


def _plan_details(path: Path, statement: str, params: tuple[Any, ...]) -> list[str]:
    return [row[3] for row in _sql(path, f"EXPLAIN QUERY PLAN {statement}", params)]


@pytest.mark.parametrize("run_analyze", [False, True])
def test_query_plans_use_composite_and_partial_indexes(
    tmp_path: Path, make_record: MakeRecord, run_analyze: bool
) -> None:
    ledger = tmp_path / "calls.sqlite"
    base = datetime(2026, 12, 1, tzinfo=UTC)
    for i in range(20):
        has_payload = i >= 15
        save_call(
            make_record(
                call_id=f"c{i}",
                source="rare" if i == 0 else "common",
                runner="gemini" if i == 0 else "claude",
                written=base + timedelta(minutes=i),
                prompt="p" if has_payload else None,
                reply="r" if has_payload else None,
                transcript=b"t" if has_payload else None,
            ),
            ledger_path=ledger,
        )
    assert _index_names(ledger) == EXPECTED_INDEXES
    assert _sql(ledger, "PRAGMA user_version") == [(2,)]
    if run_analyze:
        _sql(ledger, "ANALYZE")

    win = ("rare", "2026-12-01T00:00:00.000000Z", "2026-12-02T00:00:00.000000Z", 10)
    list_checks = (
        ("WHERE source = ?", ("rare", 10), "agent_call_source_written"),
        (
            "WHERE source = ? AND written >= ? AND written < ?",
            win,
            "agent_call_source_written",
        ),
        ("WHERE runner = ?", ("gemini", 10), "agent_call_runner_written"),
    )
    for clause, params, expected_index in list_checks:
        plan = _plan_details(
            ledger,
            f"SELECT call_id FROM agent_call {clause}"
            " ORDER BY written DESC, rowid DESC LIMIT ?",
            params,
        )
        assert any(expected_index in line for line in plan)
        assert not any("TEMP B-TREE" in line for line in plan)

    prune_plan = _plan_details(ledger, _PRUNE, ("2026-12-01T00:10:00.000000Z",))
    assert any("agent_call_payload_written" in line for line in prune_plan)


@pytest.mark.parametrize("trigger", ["save", "prune"])
def test_existing_v2_ledger_adds_missing_indexes_without_version_bump(
    tmp_path: Path, make_record: MakeRecord, trigger: str
) -> None:
    ledger = tmp_path / "existing_v2.sqlite"
    old_ts = datetime(2026, 11, 1, tzinfo=UTC)
    save_call(
        make_record(call_id="old", written=old_ts, reply=None, transcript=None),
        ledger_path=ledger,
    )
    for name in EXPECTED_INDEXES - {"agent_call_written"}:
        _sql(ledger, f"DROP INDEX {name}")
    assert _index_names(ledger) == {"agent_call_written"}
    listed = list_calls(ledger_path=ledger, source="agentkit-review")
    assert [r.call_id for r in listed] == ["old"]
    assert _index_names(ledger) == {"agent_call_written"}

    if trigger == "save":
        save_call(make_record(call_id="new"), ledger_path=ledger)
    else:
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
        assert prune_transcripts(before=cutoff, ledger_path=ledger) == 1
    assert _index_names(ledger) == EXPECTED_INDEXES
    assert _sql(ledger, "PRAGMA user_version") == [(2,)]
    assert read_call("old", ledger_path=ledger) is not None


def test_partial_index_prunes_each_payload_column_and_skips_pruned_rows(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "partial.sqlite"
    base = datetime(2026, 12, 1, tzinfo=UTC)
    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ("p-only", {"prompt": "p", "reply": None, "transcript": None}),
        ("r-only", {"prompt": None, "reply": "r", "transcript": None}),
        ("t-only", {"prompt": None, "reply": None, "transcript": b"t"}),
        ("empty", {"prompt": None, "reply": None, "transcript": None}),
    )
    for cid, payload in cases:
        save_call(make_record(call_id=cid, written=base, **payload), ledger_path=ledger)
    cutoff = base + timedelta(hours=1)
    assert prune_transcripts(before=cutoff, ledger_path=ledger) == 3
    assert prune_transcripts(before=cutoff, ledger_path=ledger) == 0
    for cid, _ in cases:
        got = read_call(cid, ledger_path=ledger)
        assert got is not None
        assert (got.prompt, got.reply, got.transcript) == (None, None, None)


def test_composite_indexes_preserve_tiebreak_order_and_missing_filters(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "order.sqlite"
    same_ts = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    for cid in ("first", "second"):
        save_call(
            make_record(call_id=cid, source="s1", runner="codex", written=same_ts),
            ledger_path=ledger,
        )
    by_source = [r.call_id for r in list_calls(ledger_path=ledger, source="s1")]
    by_runner = [r.call_id for r in list_calls(ledger_path=ledger, runner="codex")]
    assert by_source == ["second", "first"]
    assert by_runner == ["second", "first"]
    assert list_calls(ledger_path=ledger, source="absent") == ()
    assert list_calls(ledger_path=ledger, runner="absent") == ()
