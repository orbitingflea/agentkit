# Shared SQLite WAL call ledger: one agent_call row per call, payload columns nullable.

from __future__ import annotations

import contextlib
import enum
import json
import os
import sqlite3
import time
import zlib
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias

from agentkit.agent._errors import ConfigError, LedgerError
from agentkit.agent._scrub import SecretScrubber
from agentkit.agent._types import CallRecord, TokenUsage

SCHEMA_VERSION = 2
_BUSY_MS = 60_000


class _Default(enum.Enum):
    LEDGER = "default"


DEFAULT_LEDGER: Final[Literal[_Default.LEDGER]] = _Default.LEDGER
_LedgerPath: TypeAlias = "Path | Literal[_Default.LEDGER]"
LedgerShape: TypeAlias = Literal["absent", "empty", "own", "foreign"]

_META_COLUMNS_V1 = (
    "call_id, written, duration_ms, source, tags_json, runner, model, effort,"
    " workspace_kind, tools_kind, status, error_kind, error_message,"
    " input_tokens, cache_read_tokens, cache_write_tokens, output_tokens,"
    " context_tokens, home_isolated, native_session_id"
)
_META_COLUMNS = f"{_META_COLUMNS_V1}, peak_memory_mb"
_PAYLOAD_COLUMNS = "prompt, reply, transcript_zlib"
_NO_PAYLOAD = "NULL AS prompt, NULL AS reply, NULL AS transcript_zlib"
_HAS_PAYLOAD = "prompt IS NOT NULL OR reply IS NOT NULL OR transcript_zlib IS NOT NULL"
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS agent_call_written ON agent_call (written)",
    (
        "CREATE INDEX IF NOT EXISTS agent_call_source_written"
        " ON agent_call (source, written)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS agent_call_runner_written"
        " ON agent_call (runner, written)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS agent_call_payload_written"
        f" ON agent_call (written) WHERE {_HAS_PAYLOAD}"
    ),
)
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS agent_call (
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
    peak_memory_mb INTEGER,
    prompt TEXT,
    reply TEXT,
    transcript_zlib BLOB
)""",
    *_INDEXES,
)
_FOREIGN_TABLE = (
    "SELECT 1 FROM sqlite_master WHERE type = 'table'"
    " AND name != 'agent_call' AND name NOT LIKE 'sqlite_%'"
)
_OWN_TABLE = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'agent_call'"
_PRUNE = (
    "UPDATE agent_call SET prompt = NULL, reply = NULL, transcript_zlib = NULL"
    f" WHERE written < ? AND ({_HAS_PAYLOAD})"
)


def default_ledger_path() -> Path:
    """Return ``~/.agentkit/state/calls.sqlite``."""
    return Path.home() / ".agentkit" / "state" / "calls.sqlite"


def _resolve(ledger_path: object) -> Path:
    if ledger_path is DEFAULT_LEDGER:
        return default_ledger_path()
    if not isinstance(ledger_path, Path):
        raise ConfigError("ledger_path must be a Path or DEFAULT_LEDGER")
    return ledger_path


def _format_time(moment: object, label: str) -> str:
    # Fixed-width UTC text that sorts as time; isoformat pads years below 1000.
    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        raise ConfigError(f"{label} must be a timezone-aware datetime")
    try:
        utc = moment.astimezone(UTC)
    except OverflowError as exc:
        raise ConfigError(f"{label} is out of range: {moment}") from exc
    return utc.replace(tzinfo=None).isoformat(timespec="microseconds") + "Z"


def _check_version(con: sqlite3.Connection, path: Path) -> int:
    version = con.execute("PRAGMA user_version").fetchone()[0]
    if version < 0 or version > SCHEMA_VERSION:
        raise LedgerError(
            f"{path} has unsupported schema {version} (expected 0..{SCHEMA_VERSION})"
        )
    return version


def _table_columns(con: sqlite3.Connection) -> set[str]:
    return {row[1] for row in con.execute("PRAGMA table_info(agent_call)").fetchall()}


def _classify(con: sqlite3.Connection, path: Path) -> tuple[LedgerShape, int]:
    version = _check_version(con, path)
    has_own = con.execute(_OWN_TABLE).fetchone() is not None
    has_foreign = con.execute(_FOREIGN_TABLE).fetchone() is not None
    if has_foreign:
        return "foreign", version
    if has_own:
        return "own", version
    if version == 0:
        return "empty", version
    return "foreign", version


def _ensure_schema(con: sqlite3.Connection, path: Path) -> None:
    con.execute("BEGIN IMMEDIATE")
    try:
        shape, version = _classify(con, path)
        if shape == "foreign":
            raise LedgerError(f"{path} is a SQLite database but not an agentkit ledger")
        if shape == "empty":
            for statement in _SCHEMA:
                con.execute(statement)
        else:
            if "peak_memory_mb" not in _table_columns(con):
                con.execute("ALTER TABLE agent_call ADD COLUMN peak_memory_mb INTEGER")
            for statement in _INDEXES:
                con.execute(statement)
        if version < SCHEMA_VERSION:
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def _enable_wal(con: sqlite3.Connection) -> None:
    # Switching journal mode ignores busy_timeout, so concurrent creators retry.
    deadline = time.monotonic() + _BUSY_MS / 1000
    while True:
        try:
            if con.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.02)


@contextlib.contextmanager
def _open(
    path: Path, write: bool
) -> Generator[tuple[sqlite3.Connection | None, LedgerShape, int], None, None]:
    if write:
        # Autocommit connection: each statement is its own atomic transaction.
        # Avoid os.open/os.close on path because closing any FD drops process POSIX locks.
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not path.is_file():
            raise LedgerError(f"{path} is not a regular file")
        created = not path.exists()
        connection = sqlite3.connect(
            path, timeout=_BUSY_MS / 1000, isolation_level=None
        )
    else:
        if not path.exists():
            yield None, "absent", 0
            return
        if not path.is_file():
            raise LedgerError(f"{path} is not a regular file")
        created = False
        connection = sqlite3.connect(path, timeout=_BUSY_MS / 1000)
    with contextlib.closing(connection) as con:
        if created:
            with contextlib.suppress(OSError):
                os.chmod(path, 0o600)
        con.execute(f"PRAGMA busy_timeout = {_BUSY_MS}")
        shape, version = _classify(con, path)
        if shape == "foreign":
            raise LedgerError(f"{path} is a SQLite database but not an agentkit ledger")
        if write:
            _enable_wal(con)
            _ensure_schema(con, path)
            yield con, "own", SCHEMA_VERSION
        elif shape == "empty":
            yield None, shape, version
        else:
            yield con, shape, version


def save_call(
    record: CallRecord,
    *,
    ledger_path: _LedgerPath = DEFAULT_LEDGER,
    scrubber: SecretScrubber | None = None,
) -> None:
    """Scrub payload fields, compress the transcript with zlib, and insert one call row."""
    if not isinstance(record, CallRecord):
        raise ConfigError("save_call takes a CallRecord")
    path = _resolve(ledger_path)
    scrub = scrubber or SecretScrubber()

    def text(value: str | None) -> str | None:
        # Lone surrogates from CLI output cannot be stored as UTF-8 text.
        if value is None:
            return None
        return scrub.scrub_text(value).encode("utf-8", "replace").decode("utf-8")

    transcript = record.transcript
    usage = record.usage
    values = (
        record.call_id,
        _format_time(record.written, "CallRecord.written"),
        record.duration_ms,
        record.source,
        json.dumps(dict(record.tags), ensure_ascii=False, sort_keys=True),
        record.runner,
        record.model,
        record.effort,
        record.workspace_kind,
        record.tools_kind,
        record.status,
        record.error_kind,
        text(record.error_message),
        usage.input_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.output_tokens,
        usage.context_tokens,
        int(record.home_isolated),
        record.native_session_id,
        record.peak_memory_mb,
        text(record.prompt),
        text(record.reply),
        None if transcript is None else zlib.compress(scrub.scrub_bytes(transcript), 6),
    )
    marks = ", ".join("?" * len(values))
    sql = (
        f"INSERT INTO agent_call ({_META_COLUMNS}, {_PAYLOAD_COLUMNS}) VALUES ({marks})"
    )
    try:
        with _open(path, write=True) as (con, _shape, _version):
            if con is None:
                raise LedgerError(f"cannot write ledger {path}")
            con.execute(sql, values)
    except (OSError, sqlite3.Error) as exc:
        raise LedgerError(f"cannot write ledger {path}: {exc}") from exc


def _to_record(row: sqlite3.Row) -> CallRecord:
    blob = row["transcript_zlib"]
    return CallRecord(
        call_id=row["call_id"],
        written=datetime.fromisoformat(row["written"]),
        duration_ms=row["duration_ms"],
        source=row["source"],
        tags=json.loads(row["tags_json"]),
        runner=row["runner"],
        model=row["model"],
        effort=row["effort"],
        workspace_kind=row["workspace_kind"],
        tools_kind=row["tools_kind"],
        status=row["status"],
        error_kind=row["error_kind"],
        error_message=row["error_message"],
        usage=TokenUsage(
            input_tokens=row["input_tokens"],
            cache_read_tokens=row["cache_read_tokens"],
            cache_write_tokens=row["cache_write_tokens"],
            output_tokens=row["output_tokens"],
            context_tokens=row["context_tokens"],
        ),
        home_isolated=bool(row["home_isolated"]),
        native_session_id=row["native_session_id"],
        prompt=row["prompt"],
        reply=row["reply"],
        transcript=None if blob is None else zlib.decompress(blob),
        peak_memory_mb=row["peak_memory_mb"],
    )


def _select(
    ledger_path: object, where: str, params: list[Any], payload: bool
) -> list[CallRecord]:
    path = _resolve(ledger_path)
    try:
        with _open(path, write=False) as (con, _shape, version):
            if con is None:
                return []
            if version < SCHEMA_VERSION and "peak_memory_mb" not in _table_columns(con):
                meta = f"{_META_COLUMNS_V1}, NULL AS peak_memory_mb"
            else:
                meta = _META_COLUMNS
            columns = f"{meta}, {_PAYLOAD_COLUMNS if payload else _NO_PAYLOAD}"
            con.row_factory = sqlite3.Row
            rows = con.execute(f"SELECT {columns} FROM agent_call {where}", params)
            return [_to_record(row) for row in rows.fetchall()]
    except (
        OSError,
        sqlite3.Error,
        zlib.error,
        ValueError,
        TypeError,
        ConfigError,
    ) as exc:
        raise LedgerError(f"cannot read ledger {path}: {exc}") from exc


def read_call(
    call_id: str, *, ledger_path: _LedgerPath = DEFAULT_LEDGER
) -> CallRecord | None:
    """Return the call record for ``call_id`` with decompressed transcript, or None if missing."""
    found = _select(ledger_path, "WHERE call_id = ?", [call_id], True)
    return found[0] if found else None


def list_calls(
    *,
    ledger_path: _LedgerPath = DEFAULT_LEDGER,
    source: str | None = None,
    runner: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int | None = None,
    include_payload: bool = False,
) -> tuple[CallRecord, ...]:
    """List call records newest-first; ``since`` is inclusive, ``until`` is exclusive."""
    # Newest first; since is inclusive and until is exclusive.
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or not 0 < limit < 2**63
    ):
        raise ConfigError("limit must be an int in [1, 2**63) or None")
    clauses: list[str] = []
    params: list[Any] = []
    for clause, value in (("source = ?", source), ("runner = ?", runner)):
        if value is not None:
            clauses.append(clause)
            params.append(value)
    if since is not None:
        clauses.append("written >= ?")
        params.append(_format_time(since, "since"))
    if until is not None:
        clauses.append("written < ?")
        params.append(_format_time(until, "until"))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    where += " ORDER BY written DESC, rowid DESC"
    if limit is not None:
        where += " LIMIT ?"
        params.append(limit)
    return tuple(_select(ledger_path, where, params, include_payload))


def prune_transcripts(
    *, before: datetime, ledger_path: _LedgerPath = DEFAULT_LEDGER, vacuum: bool = False
) -> int:
    """Clear prompt, reply, and transcript blobs before ``before`` while keeping metadata and token counts."""
    # Clears prompt, reply, and transcript of older rows; metadata and usage stay.
    cutoff = _format_time(before, "before")
    path = _resolve(ledger_path)
    try:
        if not path.exists():
            return 0
        with _open(path, write=True) as (con, _shape, _version):
            if con is None:
                raise LedgerError(f"cannot prune ledger {path}")
            changed = con.execute(_PRUNE, (cutoff,)).rowcount
            if vacuum:
                con.execute("VACUUM")
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except (OSError, sqlite3.Error) as exc:
        raise LedgerError(f"cannot prune ledger {path}: {exc}") from exc
    return changed
