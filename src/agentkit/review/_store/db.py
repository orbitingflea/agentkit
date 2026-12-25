"""SQLite connection, schema migration, and read helpers for runs.sqlite."""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 3
_BUSY_MS = 60_000

_DDL = (
    """CREATE TABLE IF NOT EXISTS review_run (
        run_id TEXT PRIMARY KEY, written TEXT NOT NULL, command TEXT NOT NULL,
        workflow TEXT NOT NULL, loader TEXT NOT NULL, input_id TEXT NOT NULL,
        base_commit TEXT, diff_base TEXT, head_commit TEXT,
        commits_json TEXT NOT NULL, changed_paths_json TEXT NOT NULL,
        diff_zlib BLOB NOT NULL, attachments_json TEXT NOT NULL,
        config_files_json TEXT NOT NULL, call_ids_json TEXT NOT NULL,
        outcome_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS privacy_verdict (
        payload_hash TEXT NOT NULL, rules_digest TEXT NOT NULL,
        repo_slug TEXT NOT NULL, verdict_id TEXT NOT NULL UNIQUE,
        stage TEXT NOT NULL, choice TEXT NOT NULL, reason TEXT NOT NULL,
        run_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        PRIMARY KEY (payload_hash, rules_digest, repo_slug)
    )""",
    """CREATE TABLE IF NOT EXISTS pr_publication (
        repo_slug TEXT NOT NULL, pr_number INTEGER NOT NULL,
        finding_key TEXT NOT NULL, status TEXT NOT NULL, kind TEXT NOT NULL,
        verdict TEXT NOT NULL, location TEXT NOT NULL, problem TEXT NOT NULL,
        published_body TEXT NOT NULL, remote_id TEXT, remote_url TEXT,
        redacted INTEGER NOT NULL, privacy_reason TEXT NOT NULL,
        error TEXT NOT NULL, run_id TEXT NOT NULL, head_sha TEXT NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        PRIMARY KEY (repo_slug, pr_number, finding_key)
    )""",
)


def now_utc_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 seconds precision."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open_checked(path: Path, *, enable_wal: bool) -> tuple[sqlite3.Connection, int]:
    con = sqlite3.connect(str(path), timeout=_BUSY_MS / 1000.0)
    try:
        if enable_wal:
            con.execute("PRAGMA journal_mode=WAL")
        con.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
        version = int(con.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"{path} has schema version {version}; newer than supported {SCHEMA_VERSION}"
            )
    except Exception:
        con.close()
        raise
    return con, version


def connect(path: Path) -> sqlite3.Connection:
    """Open runs.sqlite in WAL mode, creating or migrating tables to SCHEMA_VERSION."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con, version = _open_checked(path, enable_wal=True)
    if version < SCHEMA_VERSION:
        with con:
            for step, ddl in enumerate(_DDL):
                if version <= step:
                    con.execute(ddl)
            con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return con


def query_existing(
    path: Path, table: str, sql: str, params: tuple[object, ...]
) -> list[tuple[Any, ...]]:
    """Run a SELECT against an existing runs.sqlite table, or return [] if absent."""
    if not path.exists() and not path.is_symlink():
        return []
    if not path.is_file():
        raise OSError(f"{path} is not a regular file")
    con, _ = _open_checked(path, enable_wal=False)
    with contextlib.closing(con):
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return [] if exists is None else con.execute(sql, params).fetchall()
