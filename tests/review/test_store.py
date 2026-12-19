"""Behavioral tests for runs.sqlite persistence and secret scrubbing."""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

import pytest

from agentkit.agent import SecretScrubber
from agentkit.review import ConfigFileDigest
from agentkit.review._runner import BuiltinHarnessOptions, initial_scrubber
from agentkit.review._store import SCHEMA_VERSION, RunRecord, read_run, save_run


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


def test_read_run_round_trips_none_fields_missing_rows_and_rejects_newer_schema(
    tmp_path: Path,
) -> None:
    runs_db = tmp_path / "runs.sqlite"
    assert read_run(runs_db, "missing") is None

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

    assert read_run(runs_db, "unknown") is None
    assert read_run(runs_db, "r-none") == record

    future_db = tmp_path / "future.sqlite"
    with contextlib.closing(sqlite3.connect(str(future_db))) as con, con:
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError):
        save_run(future_db, record, SecretScrubber())


def test_scrubber_preserves_short_values_and_masks_json_escaped_bytes() -> None:
    scrubber = SecretScrubber(["1", "ok", "secret_long_token_xyz", "secret_long"])
    assert scrubber.scrub_text('{"x": 1, "tok": "secret_long_token_xyz"}') == (
        '{"x": 1, "tok": "*********************"}'
    )
    escaped = SecretScrubber(['tok"secret\\9999'])
    assert b"secret" not in escaped.scrub_bytes(b'{"tok": "tok\\"secret\\\\9999"}')


def test_initial_scrubber_ignores_non_regular_auth_files_and_expanduser_errors(
    tmp_path: Path,
) -> None:
    tok = "sk-regular-auth-token-0123456789"
    good = tmp_path / "creds.json"
    good.write_text(f'{{"token": "{tok}"}}\n', encoding="utf-8")
    folder = tmp_path / "auth_dir"
    folder.mkdir()
    fifo = tmp_path / "auth.fifo"
    os.mkfifo(fifo)

    scrubber = initial_scrubber(
        {
            "claude": BuiltinHarnessOptions(
                auth_files=(
                    folder,
                    fifo,
                    Path("~nonexistent_user_for_agentkit-review/a"),
                    good,
                )
            )
        }
    )
    assert tok not in scrubber.scrub_text(f"leaked {tok}")
