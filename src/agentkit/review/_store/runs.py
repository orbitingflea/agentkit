"""Archived review run persistence in runs.sqlite."""

from __future__ import annotations

import contextlib
import json
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agentkit.agent import SecretScrubber
from agentkit.review import ConfigFileDigest
from agentkit.review._store.db import connect, query_existing

_RUN_COLS = (
    "run_id, written, command, workflow, loader, input_id, "
    "base_commit, diff_base, head_commit, commits_json, "
    "changed_paths_json, diff_zlib, attachments_json, "
    "config_files_json, call_ids_json, outcome_json"
)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One recorded review run in runs.sqlite (stores input diff & summary once)."""

    run_id: str
    written: str
    command: str
    workflow: str
    loader: str
    input_id: str
    base_commit: str | None
    diff_base: str | None
    head_commit: str | None
    commits: tuple[str, ...]
    changed_paths: tuple[str, ...]
    diff_bytes: bytes
    attachments: Mapping[str, str]
    config_files: tuple[ConfigFileDigest, ...]
    call_ids: tuple[str, ...]
    outcome: Mapping[str, object]


def _scrub_json(value: object, scrubber: SecretScrubber) -> object:
    if isinstance(value, str):
        return scrubber.scrub_text(value)
    if isinstance(value, Mapping):
        return {
            _scrub_json(k, scrubber): _scrub_json(v, scrubber) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub_json(v, scrubber) for v in value]
    return value


def save_run(db_path: Path, record: RunRecord, scrubber: SecretScrubber) -> None:
    """Append one scrubbed run summary record (holding input diff once) to runs.sqlite."""
    scrub = scrubber.scrub_text
    row = (
        record.run_id,
        record.written,
        scrub(record.command),
        record.workflow,
        record.loader,
        record.input_id,
        record.base_commit,
        record.diff_base,
        record.head_commit,
        json.dumps([scrub(c) for c in record.commits]),
        json.dumps([scrub(p) for p in record.changed_paths]),
        zlib.compress(scrubber.scrub_bytes(record.diff_bytes), level=6),
        json.dumps({scrub(k): v for k, v in sorted(record.attachments.items())}),
        json.dumps(
            [{"path": scrub(f.path), "sha256": f.sha256} for f in record.config_files]
        ),
        json.dumps(list(record.call_ids)),
        json.dumps(_scrub_json(record.outcome, scrubber), sort_keys=True),
    )
    placeholders = ", ".join("?" * len(row))
    with contextlib.closing(connect(db_path)) as con, con:
        con.execute(
            f"INSERT INTO review_run ({_RUN_COLS}) VALUES ({placeholders})", row
        )


def _row_to_run(row: tuple[object, ...]) -> RunRecord:
    cfg_raw = json.loads(str(row[13]))
    diff_raw = row[11]
    assert isinstance(diff_raw, (bytes, bytearray, memoryview))
    return RunRecord(
        run_id=str(row[0]),
        written=str(row[1]),
        command=str(row[2]),
        workflow=str(row[3]),
        loader=str(row[4]),
        input_id=str(row[5]),
        base_commit=None if row[6] is None else str(row[6]),
        diff_base=None if row[7] is None else str(row[7]),
        head_commit=None if row[8] is None else str(row[8]),
        commits=tuple(json.loads(str(row[9]))),
        changed_paths=tuple(json.loads(str(row[10]))),
        diff_bytes=zlib.decompress(bytes(diff_raw)),
        attachments=json.loads(str(row[12])),
        config_files=tuple(ConfigFileDigest(c["path"], c["sha256"]) for c in cfg_raw),
        call_ids=tuple(json.loads(str(row[14]))),
        outcome=json.loads(str(row[15])),
    )


def read_latest_ok_review(
    db_path: Path,
    input_id: str,
    config_files: tuple[ConfigFileDigest, ...],
) -> RunRecord | None:
    """Return the newest completed code-review RunRecord matching input_id and config_files."""
    rows = query_existing(
        db_path,
        "review_run",
        f"SELECT {_RUN_COLS} FROM review_run "
        "WHERE command = 'code-review' AND input_id = ? ORDER BY rowid DESC",
        (input_id,),
    )
    for row in rows:
        rec = _row_to_run(row)
        if rec.config_files == config_files and rec.outcome.get("status") == "ok":
            return rec
    return None
