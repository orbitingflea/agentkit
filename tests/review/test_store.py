"""Behavioral tests for runs.sqlite persistence and secret scrubbing."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest
from run_reader import read_run

from agentkit.agent import SecretScrubber
from agentkit.review import ConfigFileDigest
from agentkit.review._store import (
    SCHEMA_VERSION,
    RunRecord,
    read_latest_ok_review,
    save_run,
)


def _all_db_bytes(db_path: Path) -> bytes:
    data = b""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.is_file():
            data += candidate.read_bytes()
    return data


def test_save_run_scrubs_payload_fields_and_preserves_correlation_keys(
    tmp_path: Path,
) -> None:
    secrets = {
        "command": "sec_command_0002",
        "commit": "sec_commitm_0009",
        "path": "sec_chgpath_0010",
        "diff": "sec_diffbyt_0011",
        "att_key": "sec_attkey__0012",
        "cfg_path": "sec_cfgpath_0014",
        "out_key": "sec_outkey__0017",
        "out_val": "sec_outval__0018",
    }
    id_secret = "sec_corrkey_9999"
    scrubber = SecretScrubber([*secrets.values(), id_secret])
    runs_db = tmp_path / "runs.sqlite"

    run_id = f"run-{id_secret}"
    call_ids = (f"call-{id_secret}", "call-clean")
    save_run(
        runs_db,
        RunRecord(
            run_id=run_id,
            written="2026-12-07T00:00:00Z",
            command=f"code-review/{secrets['command']}",
            workflow="find-dedupe-vote",
            loader="git",
            input_id=f"inp-{id_secret}",
            base_commit="base-sha",
            diff_base="dbase-sha",
            head_commit="head-sha",
            commits=(
                f"abc1234 leak {secrets['commit']} in subject",
                "def5678 clean commit",
            ),
            changed_paths=(
                f"dir/{secrets['path']}/file.py",
                "src/clean.py",
            ),
            diff_bytes=f"+token = {secrets['diff']}\n".encode(),
            attachments={
                f"att/{secrets['att_key']}": "sha-digest-1",
                "notes": "clean-digest",
            },
            config_files=(
                ConfigFileDigest(
                    f"cfg/{secrets['cfg_path']}/agentkit.review.toml",
                    "sha-cfg-1",
                ),
            ),
            call_ids=call_ids,
            outcome={
                f"k/{secrets['out_key']}": f"v/{secrets['out_val']}",
                "status": "ok",
            },
        ),
        scrubber,
    )

    raw_db = _all_db_bytes(runs_db)
    for label, secret in secrets.items():
        assert secret.encode("utf-8") not in raw_db, f"{label} leaked into runs.sqlite"

    got = read_run(runs_db, run_id)
    assert got is not None
    mask = "*" * 16
    assert got.run_id == run_id
    assert got.written == "2026-12-07T00:00:00Z"
    assert got.command == f"code-review/{mask}"
    assert got.workflow == "find-dedupe-vote"
    assert got.loader == "git"
    assert got.input_id == f"inp-{id_secret}"
    assert got.base_commit == "base-sha"
    assert got.diff_base == "dbase-sha"
    assert got.head_commit == "head-sha"
    assert got.commits == (
        f"abc1234 leak {mask} in subject",
        "def5678 clean commit",
    )
    assert got.changed_paths == (
        f"dir/{mask}/file.py",
        "src/clean.py",
    )
    assert got.diff_bytes == f"+token = {mask}\n".encode()
    assert got.attachments == {
        f"att/{mask}": "sha-digest-1",
        "notes": "clean-digest",
    }
    assert got.config_files == (
        ConfigFileDigest(f"cfg/{mask}/agentkit.review.toml", "sha-cfg-1"),
    )
    assert got.call_ids == call_ids
    assert got.outcome == {
        f"k/{mask}": f"v/{mask}",
        "status": "ok",
    }


def test_save_run_keeps_json_columns_valid_with_quote_and_backslash_secrets(
    tmp_path: Path,
) -> None:
    trail = "tok_secret_trail\\"
    quoted = '"quote_tok_1234'
    scrubber = SecretScrubber([trail, quoted])
    runs_db = tmp_path / "runs.sqlite"

    save_run(
        runs_db,
        RunRecord(
            run_id="r-json",
            written="2026-12-07T00:00:00Z",
            command="code-review",
            workflow="find-dedupe-vote",
            loader="git",
            input_id="inp",
            base_commit="b",
            diff_base="b",
            head_commit="h",
            commits=(
                f"abc {trail} end",
                'def tok_secret_trail"end',
                f"ghi {quoted} end",
                "jkl quote_tok_1234",
            ),
            changed_paths=(
                f"a/{trail}/b.py",
                'c/tok_secret_trail"end.py',
                f"d/{quoted}.py",
                "e/quote_tok_1234.py",
            ),
            diff_bytes=b"",
            attachments={
                f"k-{quoted}": "sha-clean",
                "quote_tok_1234": "sha-clean-2",
            },
            config_files=(
                ConfigFileDigest(f"cfg/{trail}", "sha-clean"),
                ConfigFileDigest('cfg/tok_secret_trail"end', "sha-clean"),
            ),
            call_ids=("call-1", "call-2"),
            outcome={
                "note": f"{trail} and {quoted}",
                "clean": "quote_tok_1234",
                "reason": 'tok_secret_trail"end',
                "findings": [{"problem": "quote_tok_1234"}],
            },
        ),
        scrubber,
    )

    got = read_run(runs_db, "r-json")
    assert got is not None
    t_mask = "*" * len(trail)
    q_mask = "*" * len(quoted)
    assert got.commits == (
        f"abc {t_mask} end",
        'def tok_secret_trail"end',
        f"ghi {q_mask} end",
        "jkl quote_tok_1234",
    )
    assert got.changed_paths == (
        f"a/{t_mask}/b.py",
        'c/tok_secret_trail"end.py',
        f"d/{q_mask}.py",
        "e/quote_tok_1234.py",
    )
    assert got.attachments == {
        f"k-{q_mask}": "sha-clean",
        "quote_tok_1234": "sha-clean-2",
    }
    assert got.config_files == (
        ConfigFileDigest(f"cfg/{t_mask}", "sha-clean"),
        ConfigFileDigest('cfg/tok_secret_trail"end', "sha-clean"),
    )
    assert got.call_ids == ("call-1", "call-2")
    assert got.outcome == {
        "note": f"{t_mask} and {q_mask}",
        "clean": "quote_tok_1234",
        "reason": 'tok_secret_trail"end',
        "findings": [{"problem": "quote_tok_1234"}],
    }


def test_save_run_round_trips_none_fields_and_rejects_newer_schema(
    tmp_path: Path,
) -> None:
    runs_db = tmp_path / "runs.sqlite"
    record = RunRecord(
        run_id="r-none",
        written="2026-12-07T00:00:00Z",
        command="privacy-check",
        workflow="find-dedupe-vote",
        loader="files",
        input_id="inp-1",
        base_commit=None,
        diff_base=None,
        head_commit=None,
        commits=(),
        changed_paths=("src/a.py",),
        diff_bytes=b"hello",
        attachments={"b": "2", "a": "1"},
        config_files=(ConfigFileDigest("agentkit.review.toml", "deadbeef"),),
        call_ids=("c1",),
        outcome={"status": "ok", "findings": []},
    )
    save_run(runs_db, record, SecretScrubber())

    assert read_run(runs_db, "r-none") == record

    future_db = tmp_path / "future.sqlite"
    with contextlib.closing(sqlite3.connect(str(future_db))) as con, con:
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError):
        save_run(future_db, record, SecretScrubber())


def _make_review_run(
    run_id: str,
    *,
    input_id: str = "inp-1",
    command: str = "code-review",
    diff_bytes: bytes = b"+ok\n",
    config_files: tuple[ConfigFileDigest, ...] = (
        ConfigFileDigest("agentkit.review.toml", "sha-a"),
    ),
    outcome: dict[str, object] | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        written="2026-12-25T00:00:00Z",
        command=command,
        workflow="find-dedupe-vote",
        loader="git",
        input_id=input_id,
        base_commit="base",
        diff_base="base",
        head_commit="head",
        commits=("abc1234 msg",),
        changed_paths=("src/a.py",),
        diff_bytes=diff_bytes,
        attachments={"notes": "sha-1"},
        config_files=config_files,
        call_ids=("call-1",),
        outcome={"status": "ok", "findings": []} if outcome is None else outcome,
    )


def _index_names(db_path: Path) -> set[str]:
    with contextlib.closing(sqlite3.connect(str(db_path))) as con:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'review_run'"
        ).fetchall()
    return {row[0] for row in rows}


def test_review_run_index_and_explain_query_plan(tmp_path: Path) -> None:
    runs_db = tmp_path / "runs.sqlite"
    scrubber = SecretScrubber()
    for idx in range(5):
        save_run(
            runs_db,
            _make_review_run(f"run-{idx}", input_id=f"inp-{idx}"),
            scrubber,
        )

    assert "review_run_command_input" in _index_names(runs_db)
    query = (
        "EXPLAIN QUERY PLAN "
        "SELECT rowid, config_files_json, outcome_json "
        "FROM review_run "
        "WHERE command = 'code-review' AND input_id = ? "
        "ORDER BY rowid DESC"
    )
    with contextlib.closing(sqlite3.connect(str(runs_db))) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        for analyze in (False, True):
            if analyze:
                con.execute("ANALYZE")
            plan = [row[3] for row in con.execute(query, ("inp-2",)).fetchall()]
            assert any(
                "SEARCH review_run USING INDEX review_run_command_input" in line
                for line in plan
            ), plan
            assert not any("TEMP B-TREE" in line for line in plan), plan
            assert not any("SCAN review_run" in line for line in plan), plan


def test_existing_v3_db_without_index_is_readonly_safe_and_migrates_on_write(
    tmp_path: Path,
) -> None:
    runs_db = tmp_path / "runs.sqlite"
    scrubber = SecretScrubber()
    cfg = (ConfigFileDigest("agentkit.review.toml", "sha-a"),)
    original = _make_review_run("run-1", input_id="inp-v3", config_files=cfg)
    save_run(runs_db, original, scrubber)

    with contextlib.closing(sqlite3.connect(str(runs_db))) as con:
        con.execute("DROP INDEX review_run_command_input")
        con.execute("PRAGMA journal_mode=DELETE")
        con.commit()
    assert "review_run_command_input" not in _index_names(runs_db)

    assert read_latest_ok_review(runs_db, "inp-v3", cfg) == original
    assert "review_run_command_input" not in _index_names(runs_db)

    runs_db.chmod(0o444)
    try:
        assert read_latest_ok_review(runs_db, "inp-v3", cfg) == original
        assert read_latest_ok_review(runs_db, "inp-missing", cfg) is None
    finally:
        runs_db.chmod(0o644)

    newer = _make_review_run("run-2", input_id="inp-other", config_files=cfg)
    save_run(runs_db, newer, scrubber)
    assert "review_run_command_input" in _index_names(runs_db)
    with contextlib.closing(sqlite3.connect(str(runs_db))) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert read_latest_ok_review(runs_db, "inp-v3", cfg) == original
    assert read_latest_ok_review(runs_db, "inp-other", cfg) == newer


def test_read_latest_ok_review_selects_newest_match_and_defers_decompression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zlib

    from agentkit.review import _store as review_store

    runs_db = tmp_path / "runs.sqlite"
    cfg = (ConfigFileDigest("agentkit.review.toml", "sha-a"),)
    other_cfg = (ConfigFileDigest("agentkit.review.toml", "sha-b"),)
    scrubber = SecretScrubber()

    assert read_latest_ok_review(runs_db, "inp-shared", cfg) is None

    older_ok = _make_review_run(
        "run-1-older-ok",
        input_id="inp-shared",
        diff_bytes=b"older-diff",
        config_files=cfg,
    )
    winning_ok = _make_review_run(
        "run-2-winning-ok",
        input_id="inp-shared",
        diff_bytes=b"winning-diff",
        config_files=cfg,
        outcome={"status": "ok", "findings": [{"problem": "check me"}]},
    )
    newer_other_cmd = _make_review_run(
        "run-3-privacy",
        input_id="inp-shared",
        command="privacy-check",
        diff_bytes=b"privacy-diff",
        config_files=cfg,
    )
    newer_other_cfg = _make_review_run(
        "run-4-other-cfg",
        input_id="inp-shared",
        diff_bytes=b"other-cfg-diff",
        config_files=other_cfg,
    )
    newer_failed = _make_review_run(
        "run-5-failed",
        input_id="inp-shared",
        diff_bytes=b"failed-diff",
        config_files=cfg,
        outcome={"status": "error", "error": "boom"},
    )
    for rec in (
        older_ok,
        winning_ok,
        newer_other_cmd,
        newer_other_cfg,
        newer_failed,
    ):
        save_run(runs_db, rec, scrubber)

    real_decompress = zlib.decompress
    decompress_calls = 0

    def counting_decompress(data: bytes) -> bytes:
        nonlocal decompress_calls
        decompress_calls += 1
        return real_decompress(data)

    monkeypatch.setattr(review_store.zlib, "decompress", counting_decompress)

    got = read_latest_ok_review(runs_db, "inp-shared", cfg)
    assert got == winning_ok
    assert decompress_calls == 1

    decompress_calls = 0
    assert (
        read_latest_ok_review(
            runs_db,
            "inp-shared",
            (ConfigFileDigest("agentkit.review.toml", "sha-none"),),
        )
        is None
    )
    assert read_latest_ok_review(runs_db, "inp-absent", cfg) is None
    assert decompress_calls == 0
