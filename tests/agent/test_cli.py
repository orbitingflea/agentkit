from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentkit.agent import CallRecord, ConfigError, TokenUsage, read_call, save_call
from agentkit.agent._cli import _looks_like_path, _parser, _view, main

MakeRecord = Callable[..., CallRecord]
SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def ledger(tmp_path: Path, make_record: MakeRecord) -> Path:
    path = tmp_path / "calls.sqlite"
    now = datetime.now(UTC)
    save_call(
        make_record(call_id="old", written=now - timedelta(days=10), peak_memory_mb=96),
        ledger_path=path,
    )
    failed = make_record(
        call_id="new",
        written=now,
        runner="codex",
        status="error",
        error_kind="timed_out",
        usage=TokenUsage(output_tokens=7),
    )
    save_call(failed, ledger_path=path)
    return path


def test_calls_prints_table_and_json(
    ledger: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["calls", "--ledger", str(ledger)]) == 0
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.split("\t")[:3] == ["written", "call_id", "source"]
    assert [row.split("\t")[1] for row in rows] == ["new", "old"]
    assert rows[0].split("\t")[5:] == ["timed_out", "1500", "-", "-", "-", "7"]
    assert main(["calls", "--ledger", str(ledger), "--runner", "codex", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["call_id"] == "new" and row["usage"]["output_tokens"] == 7
    assert row["peak_memory_mb"] is None
    assert "prompt" not in row and "transcript" not in row


def test_calls_filters_by_time_and_limit(
    ledger: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    since = (datetime.now(UTC) - timedelta(days=1)).replace(tzinfo=None).isoformat()
    assert main(["calls", "--ledger", str(ledger), "--since", since, "--json"]) == 0
    assert [r["call_id"] for r in json.loads(capsys.readouterr().out)] == ["new"]
    assert main(["calls", "--ledger", str(ledger), "--until", since, "--json"]) == 0
    assert [r["call_id"] for r in json.loads(capsys.readouterr().out)] == ["old"]
    assert main(["calls", "--ledger", str(ledger), "--limit", "1", "--json"]) == 0
    assert [r["call_id"] for r in json.loads(capsys.readouterr().out)] == ["new"]


def test_show_prints_record(ledger: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["show", "old", "--ledger", str(ledger)]) == 0
    out = capsys.readouterr().out
    assert "call_id: old" in out and "\n[prompt]\nhello\n" in out
    assert '\n[transcript]\n{"type":"result"}' in out
    assert main(["show", "old", "--ledger", str(ledger), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["reply"] == "world" and data["tags"] == {"run": "r1"}
    assert data["peak_memory_mb"] == 96
    assert main(["show", "missing", "--ledger", str(ledger)]) == 1
    assert "missing" in capsys.readouterr().err


def test_prune_by_age_and_date(
    ledger: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["prune", "--older-than-days", "5", "--ledger", str(ledger)]) == 0
    assert capsys.readouterr().out.strip() == "1"
    old = read_call("old", ledger_path=ledger)
    assert old is not None and old.prompt is None
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    args = ["prune", "--before", future, "--ledger", str(ledger), "--vacuum"]
    assert main(args) == 0
    assert capsys.readouterr().out.strip() == "1"


@pytest.mark.parametrize(
    "args",
    [
        ["prune", "--older-than-days", "-1"],
        ["prune", "--older-than-days", "nan"],
        ["prune", "--older-than-days", "inf"],
        ["prune", "--older-than-days", "1e300"],
        ["prune", "--older-than-days", "1e9"],
        ["prune", "--older-than-days", "1000000"],
        ["prune", "--older-than-days", "soon"],
        ["prune", "--before", "yesterday"],
        ["prune", "--before", "2026-01-01", "--older-than-days", "1"],
        ["prune"],
        ["calls", "--limit", "0"],
        ["calls", "--limit", str(2**63)],
        ["calls", "--since", "tomorrow"],
        [],
    ],
)
def test_bad_arguments_exit_2(ledger: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([*args, "--ledger", str(ledger)] if args else args)
    assert exit_info.value.code == 2


def test_ledger_errors_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other.sqlite"
    with contextlib.closing(sqlite3.connect(other)) as con:
        con.execute("PRAGMA user_version = 9")
    assert main(["calls", "--ledger", str(other)]) == 1
    assert "unsupported schema" in capsys.readouterr().err
    assert main(["prune", "--before", "2026-01-01", "--ledger", str(other)]) == 1
    assert main(["calls", "--ledger", str(tmp_path)]) == 1
    assert "not a regular file" in capsys.readouterr().err


def test_calls_table_sanitizes_tabs_and_newlines(
    tmp_path: Path, make_record: MakeRecord, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "tab.sqlite"
    save_call(
        make_record(call_id="c-tab", source="a\tb\nc", model="m\td"),
        ledger_path=db,
    )
    assert main(["calls", "--ledger", str(db)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert len(lines[1].split("\t")) == len(lines[0].split("\t"))


def test_view_rejects_empty_target(capsys: pytest.CaptureFixture[str]) -> None:
    assert _looks_like_path("") is False
    with pytest.raises(ConfigError, match="non-empty"):
        _view(_parser().parse_args(["view", ""]))
    assert main(["view", ""]) == 1
    assert "non-empty" in capsys.readouterr().err


def test_module_entrypoint_runs(ledger: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-m", "agentkit", "show", "new", "--ledger", str(ledger)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "error_kind: timed_out" in result.stdout
