"""Read archived review runs back from runs.sqlite."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from agentkit.review._store import RunRecord, _row_to_run


def read_run(db_path: Path, run_id: str) -> RunRecord | None:
    with contextlib.closing(sqlite3.connect(db_path)) as con:
        row = con.execute(
            "SELECT * FROM review_run WHERE run_id = ?", (run_id,)
        ).fetchone()
    return None if row is None else _row_to_run(row)
