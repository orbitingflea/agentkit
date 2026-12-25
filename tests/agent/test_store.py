from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import sys
import zlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import (
    CallRecord,
    ConfigError,
    LedgerError,
    SecretScrubber,
    TokenUsage,
    list_calls,
    prune_transcripts,
    read_call,
    save_call,
)

MakeRecord = Callable[..., CallRecord]
SRC = Path(__file__).resolve().parents[2] / "src"


def _sql(path: Path, statement: str, params: tuple[Any, ...] = ()) -> list[Any]:
    with contextlib.closing(sqlite3.connect(path)) as con, con:
        return con.execute(statement, params).fetchall()


def test_round_trip_scrubs_payload_and_keeps_metadata(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "state" / "calls.sqlite"
    secret = "sk-secret-value"
    record = make_record(
        status="error",
        error_kind="cli_reported_error",
        error_message=f"bad key {secret}",
        prompt=f"use {secret}",
        reply=f"got {secret}",
        transcript=f'{{"key":"{secret}"}}'.encode(),
        written=datetime(2026, 12, 1, 7, 0, tzinfo=timezone(timedelta(hours=-5))),
    )
    save_call(record, ledger_path=ledger, scrubber=SecretScrubber([secret]))
    got = read_call("call-1", ledger_path=ledger)
    assert got is not None
    stars = "*" * len(secret)
    assert got.prompt == f"use {stars}" and got.reply == f"got {stars}"
    assert got.error_message == f"bad key {stars}"
    assert got.transcript == f'{{"key":"{stars}"}}'.encode()
    assert got.written == record.written and got.written.utcoffset() == timedelta(0)
    assert (got.usage, got.tags, got.status) == (record.usage, record.tags, "error")
    assert (got.home_isolated, got.native_session_id) == (True, "sess-1")
    ((written, blob),) = _sql(ledger, "SELECT written, transcript_zlib FROM agent_call")
    assert written == "2026-12-01T12:00:00.000000Z"
    assert zlib.decompress(blob) == got.transcript
    assert _sql(ledger, "PRAGMA journal_mode") == [("wal",)]
    assert _sql(ledger, "PRAGMA user_version") == [(2,)]
    assert ledger.stat().st_mode & 0o777 == 0o600


def test_round_trip_without_payload_or_scrubber(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    record = make_record(prompt=None, reply=None, transcript=None, usage=TokenUsage())
    save_call(record, ledger_path=ledger)
    assert read_call("call-1", ledger_path=ledger) == record


def test_payload_text_keeps_nul_and_replaces_lone_surrogates(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    save_call(make_record(prompt="a\0b", reply="x\ud800y"), ledger_path=ledger)
    got = read_call("call-1", ledger_path=ledger)
    assert got is not None and got.prompt == "a\0b" and got.reply == "x?y"


def test_missing_ledger_reads_empty_without_creating(tmp_path: Path) -> None:
    ledger = tmp_path / "none" / "calls.sqlite"
    assert read_call("x", ledger_path=ledger) is None
    assert list_calls(ledger_path=ledger) == ()
    before = datetime.now(UTC)
    assert prune_transcripts(before=before, ledger_path=ledger) == 0
    assert not ledger.parent.exists()


def test_default_ledger_lives_under_agentkit_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_record: MakeRecord
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    expected = tmp_path / "home" / ".agentkit" / "state" / "calls.sqlite"
    assert agentkit.agent.default_ledger_path() == expected
    save_call(make_record())
    assert expected.is_file() and read_call("call-1") is not None


def test_list_filters_orders_and_limits(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    base = datetime(2026, 12, 1, tzinfo=UTC)
    for index, (source, runner) in enumerate(
        [
            ("agentkit-review", "claude"),
            ("agentkit-memory", "codex"),
            ("agentkit-review", "codex"),
        ]
    ):
        record = make_record(
            call_id=f"c{index}",
            source=source,
            runner=runner,
            written=base + timedelta(hours=index),
        )
        save_call(record, ledger_path=ledger)
    ids = [r.call_id for r in list_calls(ledger_path=ledger)]
    assert ids == ["c2", "c1", "c0"]
    assert [
        r.call_id for r in list_calls(ledger_path=ledger, source="agentkit-review")
    ] == [
        "c2",
        "c0",
    ]
    assert [r.call_id for r in list_calls(ledger_path=ledger, runner="codex")] == [
        "c2",
        "c1",
    ]
    window = list_calls(
        ledger_path=ledger,
        since=base + timedelta(hours=1),
        until=base + timedelta(hours=2),
    )
    assert [r.call_id for r in window] == ["c1"]
    (newest,) = list_calls(ledger_path=ledger, limit=1)
    assert (
        newest.call_id == "c2" and newest.prompt is None and newest.transcript is None
    )
    (full,) = list_calls(ledger_path=ledger, limit=1, include_payload=True)
    assert full.prompt == "hello" and full.transcript == b'{"type":"result"}\n'


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"limit": 2**63},
        {"limit": True},
        {"since": datetime(2026, 1, 1)},
        {"until": "2026-01-01"},
        {"since": datetime.min.replace(tzinfo=timezone(timedelta(hours=1)))},
        {"ledger_path": "calls.sqlite"},
    ],
)
def test_list_rejects_bad_arguments(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        args: dict[str, Any] = {"ledger_path": tmp_path / "calls.sqlite", **kwargs}
        list_calls(**args)


def test_save_rejects_non_records_and_duplicates(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    not_a_record: Any = {"call_id": "x"}
    with pytest.raises(ConfigError):
        save_call(not_a_record, ledger_path=ledger)
    save_call(make_record(), ledger_path=ledger)
    with pytest.raises(LedgerError, match="UNIQUE"):
        save_call(make_record(), ledger_path=ledger)


def test_prune_clears_payload_and_keeps_metadata(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    old = make_record(call_id="old", written=datetime(999, 6, 1, tzinfo=UTC))
    new = make_record(call_id="new", written=datetime(2026, 6, 1, tzinfo=UTC))
    for record in (old, new):
        save_call(record, ledger_path=ledger)
    cutoff = datetime(1000, 1, 1, tzinfo=UTC)
    assert prune_transcripts(before=cutoff, ledger_path=ledger, vacuum=True) == 1
    assert prune_transcripts(before=cutoff, ledger_path=ledger) == 0
    pruned = read_call("old", ledger_path=ledger)
    assert pruned is not None
    assert (pruned.prompt, pruned.reply, pruned.transcript) == (None, None, None)
    assert pruned.usage == old.usage and pruned.written == old.written
    assert read_call("new", ledger_path=ledger) == new
    assert [r.call_id for r in list_calls(ledger_path=ledger)] == ["new", "old"]
    assert _sql(ledger, "SELECT written FROM agent_call WHERE call_id = 'old'") == [
        ("0999-06-01T00:00:00.000000Z",)
    ]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("transcript_zlib", "not a blob"),
        ("transcript_zlib", 42),
        ("transcript_zlib", b"not zlib"),
        ("status", "maybe"),
        ("error_kind", "exploded"),
        ("tags_json", "{"),
        ("tags_json", "[1]"),
        ("written", "yesterday"),
        ("input_tokens", -5),
        ("peak_memory_mb", -1),
    ],
)
def test_corrupt_rows_raise_ledger_error(
    tmp_path: Path, make_record: MakeRecord, column: str, value: object
) -> None:
    ledger = tmp_path / "calls.sqlite"
    save_call(make_record(), ledger_path=ledger)
    _sql(ledger, f"UPDATE agent_call SET {column} = ?", (value,))
    with pytest.raises(LedgerError):
        read_call("call-1", ledger_path=ledger)
    with pytest.raises(LedgerError):
        list_calls(ledger_path=ledger, include_payload=True)


def test_refuses_unrelated_or_newer_databases(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    other = tmp_path / "other.sqlite"
    _sql(other, "CREATE TABLE notes (body TEXT)")
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        save_call(make_record(), ledger_path=other)
    with pytest.raises(LedgerError):
        prune_transcripts(before=datetime.now(UTC), ledger_path=other)
    assert _sql(other, "PRAGMA journal_mode") == [("delete",)]
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        read_call("call-1", ledger_path=other)
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        list_calls(ledger_path=other)
    assert _sql(other, "PRAGMA journal_mode") == [("delete",)]
    v1_other = tmp_path / "v1_other.sqlite"
    _sql(v1_other, "CREATE TABLE notes (body TEXT)")
    _sql(v1_other, "PRAGMA user_version = 1")
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        save_call(make_record(), ledger_path=v1_other)
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        read_call("call-1", ledger_path=v1_other)
    with pytest.raises(LedgerError, match="not an agentkit ledger"):
        list_calls(ledger_path=v1_other)
    assert _sql(v1_other, "PRAGMA journal_mode") == [("delete",)]
    v1_empty = tmp_path / "v1_empty.sqlite"
    _sql(v1_empty, "PRAGMA user_version = 1")
    for op in (
        lambda: save_call(make_record(), ledger_path=v1_empty),
        lambda: read_call("call-1", ledger_path=v1_empty),
        lambda: list_calls(ledger_path=v1_empty),
    ):
        with pytest.raises(LedgerError, match="not an agentkit ledger"):
            op()
    mixed = tmp_path / "mixed.sqlite"
    _sql(mixed, "CREATE TABLE agent_call (call_id TEXT PRIMARY KEY)")
    _sql(mixed, "CREATE TABLE notes (body TEXT)")
    for op in (
        lambda: save_call(make_record(), ledger_path=mixed),
        lambda: read_call("call-1", ledger_path=mixed),
        lambda: list_calls(ledger_path=mixed),
    ):
        with pytest.raises(LedgerError, match="not an agentkit ledger"):
            op()
    neg = tmp_path / "neg.sqlite"
    _sql(neg, "PRAGMA user_version = -1")
    with pytest.raises(LedgerError, match="unsupported schema"):
        save_call(make_record(), ledger_path=neg)
    assert _sql(neg, "PRAGMA journal_mode") == [("delete",)]
    newer = tmp_path / "newer.sqlite"
    _sql(newer, "PRAGMA user_version = 3")
    with pytest.raises(LedgerError, match="unsupported schema"):
        save_call(make_record(), ledger_path=newer)
    with pytest.raises(LedgerError, match="unsupported schema"):
        read_call("call-1", ledger_path=newer)
    with pytest.raises(LedgerError, match="not a regular file"):
        read_call("call-1", ledger_path=tmp_path)
    with pytest.raises(LedgerError, match="not a regular file"):
        list_calls(ledger_path=tmp_path)
    with pytest.raises(LedgerError, match="not a regular file"):
        prune_transcripts(before=datetime.now(UTC), ledger_path=tmp_path)
    with pytest.raises(LedgerError, match="not a regular file"):
        save_call(make_record(), ledger_path=tmp_path)
    garbage = tmp_path / "garbage.sqlite"
    garbage.write_bytes(b"x" * 4096)
    with pytest.raises(LedgerError):
        read_call("call-1", ledger_path=garbage)
    with pytest.raises(LedgerError):
        save_call(make_record(), ledger_path=garbage)


def test_empty_existing_file_becomes_a_ledger(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "calls.sqlite"
    ledger.touch()
    assert read_call("call-1", ledger_path=ledger) is None
    save_call(make_record(), ledger_path=ledger)
    assert read_call("call-1", ledger_path=ledger) is not None


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_unreadable_parent_raises_ledger_error(
    tmp_path: Path, make_record: MakeRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    ledger = locked / "calls.sqlite"
    save_call(make_record(), ledger_path=ledger)
    locked.chmod(0)
    try:
        for fake_py314 in (False, True):
            if fake_py314:
                monkeypatch.setattr(Path, "exists", lambda _self: False)
            with pytest.raises(LedgerError):
                read_call("call-1", ledger_path=ledger)
            with pytest.raises(LedgerError):
                list_calls(ledger_path=ledger)
            with pytest.raises(LedgerError):
                save_call(make_record(call_id="c2"), ledger_path=ledger)
            with pytest.raises(LedgerError):
                prune_transcripts(before=datetime.now(UTC), ledger_path=ledger)
    finally:
        locked.chmod(0o700)


_WRITER = """
import sys
from datetime import UTC, datetime
from pathlib import Path
from agentkit.agent import CallRecord, TokenUsage, save_call

worker = sys.argv[2]
for step in range(5):
    save_call(
        CallRecord(
            call_id=f"{worker}-{step}", written=datetime.now(UTC), duration_ms=1,
            source="test", tags={}, runner="claude", model="m", effort="high",
            workspace_kind="sandbox", tools_kind="full", status="ok",
            error_kind=None, error_message="", usage=TokenUsage(),
            home_isolated=True, native_session_id=None, prompt="p", reply="r",
            transcript=b"t",
        ),
        ledger_path=Path(sys.argv[1]),
    )
"""


def test_concurrent_processes_create_one_wal_ledger(tmp_path: Path) -> None:
    ledger = tmp_path / "shared" / "calls.sqlite"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(ledger), f"w{index}"],
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(6)
    ]
    for proc in procs:
        _, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
    assert len(list_calls(ledger_path=ledger)) == 30
    assert _sql(ledger, "PRAGMA journal_mode") == [("wal",)]


def test_round_trip_peak_memory_mb(tmp_path: Path, make_record: MakeRecord) -> None:
    ledger = tmp_path / "calls.sqlite"
    save_call(make_record(call_id="c-mem", peak_memory_mb=256), ledger_path=ledger)
    save_call(make_record(call_id="c-none", peak_memory_mb=None), ledger_path=ledger)
    got_mem = read_call("c-mem", ledger_path=ledger)
    got_none = read_call("c-none", ledger_path=ledger)
    assert got_mem is not None and got_mem.peak_memory_mb == 256
    assert got_none is not None and got_none.peak_memory_mb is None


def test_migrates_v1_ledger_to_v2_in_place(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "v1.sqlite"
    _sql(
        ledger,
        """CREATE TABLE agent_call (
            call_id TEXT PRIMARY KEY,
            written TEXT NOT NULL,
            duration_ms INTEGER NOT NULL,
            source TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            runner TEXT NOT NULL,
            model TEXT NOT NULL,
            effort TEXT NOT NULL,
            workspace_kind TEXT NOT NULL,
            tools_kind TEXT NOT NULL,
            status TEXT NOT NULL,
            error_kind TEXT,
            error_message TEXT NOT NULL,
            input_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            output_tokens INTEGER,
            context_tokens INTEGER,
            home_isolated INTEGER NOT NULL,
            native_session_id TEXT,
            prompt TEXT,
            reply TEXT,
            transcript_zlib BLOB
        )""",
    )
    _sql(
        ledger,
        "INSERT INTO agent_call VALUES"
        " (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "v1-row",
            "2026-12-01T12:00:00.000000Z",
            500,
            "agentkit-review",
            '{"k": "v"}',
            "claude",
            "opus",
            "high",
            "sandbox",
            "full",
            "ok",
            None,
            "",
            10,
            20,
            30,
            40,
            50,
            1,
            "sess-v1",
            "hello",
            "world",
            zlib.compress(b"tx"),
        ),
    )
    _sql(ledger, "PRAGMA user_version = 1")

    # Reading before migration succeeds and returns peak_memory_mb=None.
    before = read_call("v1-row", ledger_path=ledger)
    assert before is not None and before.peak_memory_mb is None
    assert before.reply == "world" and before.transcript == b"tx"
    assert [r.call_id for r in list_calls(ledger_path=ledger)] == ["v1-row"]

    # Writing migrates in-place to v2 and preserves the existing row.
    new_rec = make_record(
        call_id="v2-row",
        written=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        peak_memory_mb=384,
    )
    save_call(new_rec, ledger_path=ledger)
    assert _sql(ledger, "PRAGMA user_version") == [(2,)]
    after_old = read_call("v1-row", ledger_path=ledger)
    after_new = read_call("v2-row", ledger_path=ledger)
    assert after_old is not None and after_old.peak_memory_mb is None
    assert after_old.prompt == "hello"
    assert after_new is not None and after_new.peak_memory_mb == 384
    assert [r.peak_memory_mb for r in list_calls(ledger_path=ledger)] == [384, None]


def test_migrates_sql_dump_restored_v1_ledger_with_user_version_zero(
    tmp_path: Path, make_record: MakeRecord
) -> None:
    ledger = tmp_path / "restored.sqlite"
    _sql(
        ledger,
        """CREATE TABLE agent_call (
            call_id TEXT PRIMARY KEY,
            written TEXT NOT NULL,
            duration_ms INTEGER NOT NULL,
            source TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            runner TEXT NOT NULL,
            model TEXT NOT NULL,
            effort TEXT NOT NULL,
            workspace_kind TEXT NOT NULL,
            tools_kind TEXT NOT NULL,
            status TEXT NOT NULL,
            error_kind TEXT,
            error_message TEXT NOT NULL,
            input_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            output_tokens INTEGER,
            context_tokens INTEGER,
            home_isolated INTEGER NOT NULL,
            native_session_id TEXT,
            prompt TEXT,
            reply TEXT,
            transcript_zlib BLOB
        )""",
    )
    _sql(
        ledger,
        "INSERT INTO agent_call VALUES"
        " (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "dump-row",
            "2026-12-01T12:00:00.000000Z",
            500,
            "agentkit-review",
            '{"k": "v"}',
            "claude",
            "opus",
            "high",
            "sandbox",
            "full",
            "ok",
            None,
            "",
            10,
            20,
            30,
            40,
            50,
            1,
            "sess-dump",
            "hello",
            "world",
            zlib.compress(b"tx"),
        ),
    )
    # sqlite3 .dump omits PRAGMA user_version, leaving it at 0, and ANALYZE adds sqlite_stat1.
    _sql(ledger, "ANALYZE")
    assert _sql(ledger, "PRAGMA user_version") == [(0,)]

    before = read_call("dump-row", ledger_path=ledger)
    assert before is not None and before.peak_memory_mb is None
    assert [r.call_id for r in list_calls(ledger_path=ledger)] == ["dump-row"]

    save_call(
        make_record(
            call_id="after-dump",
            written=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
            peak_memory_mb=128,
        ),
        ledger_path=ledger,
    )
    assert _sql(ledger, "PRAGMA user_version") == [(2,)]
    assert [r.peak_memory_mb for r in list_calls(ledger_path=ledger)] == [128, None]
