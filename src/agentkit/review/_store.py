"""Run archive database (runs.sqlite) using agentkit's SecretScrubber."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from agentkit.agent import SecretScrubber
from agentkit.review import ConfigFileDigest

SCHEMA_VERSION = 3
_BUSY_MS = 60_000

PrivacyStage = Literal["fast", "recheck"]
PublicationStatus = Literal["published", "blocked_privacy", "failed"]
PublicationKind = Literal["review_comment", "issue_comment", "issue", "none"]


@dataclass(frozen=True, slots=True)
class PrPublication:
    """One recorded PR finding publication attempt keyed by (repo_slug, pr_number, finding_key)."""

    repo_slug: str
    pr_number: int
    finding_key: str
    status: PublicationStatus
    kind: PublicationKind
    verdict: str
    location: str
    problem: str
    published_body: str
    remote_id: str | None
    remote_url: str | None
    redacted: bool
    privacy_reason: str
    error: str
    run_id: str
    head_sha: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class PrivacyVerdict:
    """One hash-bound verdict keyed by (payload_hash, rules_digest, repo_slug); also stores push-gate verdicts with rules_digest = classifier name and repo_slug = ''."""

    payload_hash: str
    rules_digest: str
    repo_slug: str
    verdict_id: str
    stage: PrivacyStage
    choice: str
    reason: str
    run_id: str
    created_at: str
    updated_at: str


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


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=_BUSY_MS / 1000.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
    version = con.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        con.close()
        raise RuntimeError(
            f"{path} has schema version {version}; newer than supported {SCHEMA_VERSION}"
        )
    if version < SCHEMA_VERSION:
        with con:
            if version == 0:
                con.execute(_RUNS_DDL)
            if version < 2:
                con.execute(_PRIVACY_VERDICT_DDL)
            if version < 3:
                con.execute(_PR_PUBLICATION_DDL)
            con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return con


_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS review_run (
    run_id TEXT PRIMARY KEY,
    written TEXT NOT NULL,
    command TEXT NOT NULL,
    workflow TEXT NOT NULL,
    loader TEXT NOT NULL,
    input_id TEXT NOT NULL,
    base_commit TEXT,
    diff_base TEXT,
    head_commit TEXT,
    commits_json TEXT NOT NULL,
    changed_paths_json TEXT NOT NULL,
    diff_zlib BLOB NOT NULL,
    attachments_json TEXT NOT NULL,
    config_files_json TEXT NOT NULL,
    call_ids_json TEXT NOT NULL,
    outcome_json TEXT NOT NULL
)
"""

_PRIVACY_VERDICT_DDL = """
CREATE TABLE IF NOT EXISTS privacy_verdict (
    payload_hash TEXT NOT NULL,
    rules_digest TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    verdict_id TEXT NOT NULL UNIQUE,
    stage TEXT NOT NULL,
    choice TEXT NOT NULL,
    reason TEXT NOT NULL,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (payload_hash, rules_digest, repo_slug)
)
"""

_PR_PUBLICATION_DDL = """
CREATE TABLE IF NOT EXISTS pr_publication (
    repo_slug TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    finding_key TEXT NOT NULL,
    status TEXT NOT NULL,
    kind TEXT NOT NULL,
    verdict TEXT NOT NULL,
    location TEXT NOT NULL,
    problem TEXT NOT NULL,
    published_body TEXT NOT NULL,
    remote_id TEXT,
    remote_url TEXT,
    redacted INTEGER NOT NULL,
    privacy_reason TEXT NOT NULL,
    error TEXT NOT NULL,
    run_id TEXT NOT NULL,
    head_sha TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (repo_slug, pr_number, finding_key)
)
"""


def now_utc_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    with contextlib.closing(_connect(db_path)) as con, con:
        con.execute(
            """
                INSERT INTO review_run (
                    run_id, written, command, workflow, loader, input_id,
                    base_commit, diff_base, head_commit, commits_json,
                    changed_paths_json, diff_zlib, attachments_json,
                    config_files_json, call_ids_json, outcome_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
            row,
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


def read_run(db_path: Path, run_id: str) -> RunRecord | None:
    """Read back a review run record by run_id, or None if missing."""
    if not db_path.is_file():
        return None
    with contextlib.closing(
        sqlite3.connect(str(db_path), timeout=_BUSY_MS / 1000.0)
    ) as con:
        row = con.execute(
            """
            SELECT run_id, written, command, workflow, loader, input_id,
                   base_commit, diff_base, head_commit, commits_json,
                   changed_paths_json, diff_zlib, attachments_json,
                   config_files_json, call_ids_json, outcome_json
            FROM review_run WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
    return None if row is None else _row_to_run(row)


def read_latest_ok_review(
    db_path: Path,
    input_id: str,
    config_files: tuple[ConfigFileDigest, ...],
) -> RunRecord | None:
    """Return the newest completed code-review RunRecord matching input_id and config_files."""
    con = _connect_existing(db_path)
    if con is None:
        return None
    with contextlib.closing(con):
        if not _has_table(con, "review_run"):
            return None
        rows = con.execute(
            """
            SELECT run_id, written, command, workflow, loader, input_id,
                   base_commit, diff_base, head_commit, commits_json,
                   changed_paths_json, diff_zlib, attachments_json,
                   config_files_json, call_ids_json, outcome_json
            FROM review_run
            WHERE command = 'code-review' AND input_id = ?
            ORDER BY rowid DESC
            """,
            (input_id,),
        ).fetchall()
    for row in rows:
        rec = _row_to_run(row)
        if rec.config_files == config_files and rec.outcome.get("status") == "ok":
            return rec
    return None


def _row_to_verdict(row: tuple[str, ...]) -> PrivacyVerdict:
    stage: PrivacyStage = "recheck" if row[4] == "recheck" else "fast"
    return PrivacyVerdict(
        payload_hash=row[0],
        rules_digest=row[1],
        repo_slug=row[2],
        verdict_id=row[3],
        stage=stage,
        choice=row[5],
        reason=row[6],
        run_id=row[7],
        created_at=row[8],
        updated_at=row[9],
    )


def _has_table(con: sqlite3.Connection, table_name: str) -> bool:
    return (
        con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def _has_verdict_table(con: sqlite3.Connection) -> bool:
    return _has_table(con, "privacy_verdict")


def _connect_existing(path: Path) -> sqlite3.Connection | None:
    if not path.exists() and not path.is_symlink():
        return None
    if not path.is_file():
        raise OSError(f"{path} is not a regular file")
    con = sqlite3.connect(str(path), timeout=_BUSY_MS / 1000.0)
    try:
        con.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"{path} has schema version {version}; newer than supported {SCHEMA_VERSION}"
            )
    except Exception:
        con.close()
        raise
    return con


def read_privacy_verdict(
    db_path: Path, payload_hash: str, rules_digest: str, repo_slug: str
) -> PrivacyVerdict | None:
    """Read a privacy verdict by (payload_hash, rules_digest, repo_slug), or None if absent."""
    con = _connect_existing(db_path)
    if con is None:
        return None
    with contextlib.closing(con):
        if not _has_verdict_table(con):
            return None
        row = con.execute(
            """
            SELECT payload_hash, rules_digest, repo_slug, verdict_id, stage,
                   choice, reason, run_id, created_at, updated_at
            FROM privacy_verdict
            WHERE payload_hash = ? AND rules_digest = ? AND repo_slug = ?
            """,
            (payload_hash, rules_digest, repo_slug),
        ).fetchone()
    return None if row is None else _row_to_verdict(row)


def read_privacy_verdict_by_id(db_path: Path, verdict_id: str) -> PrivacyVerdict | None:
    """Read a privacy verdict by its unique verdict_id, or None if absent."""
    con = _connect_existing(db_path)
    if con is None:
        return None
    with contextlib.closing(con):
        if not _has_verdict_table(con):
            return None
        row = con.execute(
            """
            SELECT payload_hash, rules_digest, repo_slug, verdict_id, stage,
                   choice, reason, run_id, created_at, updated_at
            FROM privacy_verdict
            WHERE verdict_id = ?
            """,
            (verdict_id,),
        ).fetchone()
    return None if row is None else _row_to_verdict(row)


def save_privacy_verdict(
    db_path: Path, verdict: PrivacyVerdict, scrubber: SecretScrubber
) -> PrivacyVerdict:
    """Persist a monotonic privacy verdict (fast never overwrites; recheck is final) and return the stored row."""
    reason = scrubber.scrub_text(verdict.reason)
    params = (
        verdict.payload_hash,
        verdict.rules_digest,
        verdict.repo_slug,
        verdict.verdict_id,
        verdict.stage,
        verdict.choice,
        reason,
        verdict.run_id,
        verdict.created_at,
        verdict.updated_at,
    )
    with contextlib.closing(_connect(db_path)) as con, con:
        if verdict.stage == "fast":
            con.execute(
                """
                INSERT OR IGNORE INTO privacy_verdict (
                    payload_hash, rules_digest, repo_slug, verdict_id, stage,
                    choice, reason, run_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
        else:
            con.execute(
                """
                INSERT INTO privacy_verdict (
                    payload_hash, rules_digest, repo_slug, verdict_id, stage,
                    choice, reason, run_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(payload_hash, rules_digest, repo_slug) DO UPDATE SET
                    stage = excluded.stage,
                    choice = excluded.choice,
                    reason = excluded.reason,
                    run_id = excluded.run_id,
                    updated_at = excluded.updated_at
                WHERE privacy_verdict.stage != 'recheck'
                """,
                params,
            )
        row = con.execute(
            """
            SELECT payload_hash, rules_digest, repo_slug, verdict_id, stage,
                   choice, reason, run_id, created_at, updated_at
            FROM privacy_verdict
            WHERE payload_hash = ? AND rules_digest = ? AND repo_slug = ?
            """,
            (verdict.payload_hash, verdict.rules_digest, verdict.repo_slug),
        ).fetchone()
    assert row is not None
    return _row_to_verdict(row)


def _row_to_publication(row: tuple[object, ...]) -> PrPublication:
    raw_status = str(row[3])
    status: PublicationStatus = (
        "published"
        if raw_status == "published"
        else "blocked_privacy" if raw_status == "blocked_privacy" else "failed"
    )
    raw_kind = str(row[4])
    kind: PublicationKind = (
        "review_comment"
        if raw_kind == "review_comment"
        else (
            "issue_comment"
            if raw_kind == "issue_comment"
            else "issue" if raw_kind == "issue" else "none"
        )
    )
    raw_pr_num = row[1]
    pr_number = raw_pr_num if isinstance(raw_pr_num, int) else int(str(raw_pr_num))
    return PrPublication(
        repo_slug=str(row[0]),
        pr_number=pr_number,
        finding_key=str(row[2]),
        status=status,
        kind=kind,
        verdict=str(row[5]),
        location=str(row[6]),
        problem=str(row[7]),
        published_body=str(row[8]),
        remote_id=None if row[9] is None else str(row[9]),
        remote_url=None if row[10] is None else str(row[10]),
        redacted=bool(row[11]),
        privacy_reason=str(row[12]),
        error=str(row[13]),
        run_id=str(row[14]),
        head_sha=str(row[15]),
        created_at=str(row[16]),
        updated_at=str(row[17]),
    )


_PUB_COLS = (
    "repo_slug, pr_number, finding_key, status, kind, verdict, location, "
    "problem, published_body, remote_id, remote_url, redacted, "
    "privacy_reason, error, run_id, head_sha, created_at, updated_at"
)


def read_pr_publication(
    db_path: Path, repo_slug: str, pr_number: int, finding_key: str
) -> PrPublication | None:
    """Read a recorded PR publication by (repo_slug, pr_number, finding_key), or None."""
    con = _connect_existing(db_path)
    if con is None:
        return None
    with contextlib.closing(con):
        if not _has_table(con, "pr_publication"):
            return None
        row = con.execute(
            f"SELECT {_PUB_COLS} FROM pr_publication "
            "WHERE repo_slug = ? AND pr_number = ? AND finding_key = ?",
            (repo_slug, pr_number, finding_key),
        ).fetchone()
    return None if row is None else _row_to_publication(row)


def save_pr_publication(
    db_path: Path, pub: PrPublication, scrubber: SecretScrubber
) -> PrPublication:
    """Persist a PR finding publication monotonically (published rows are never downgraded)."""
    scrub = scrubber.scrub_text
    params = (
        pub.repo_slug,
        pub.pr_number,
        pub.finding_key,
        pub.status,
        pub.kind,
        scrub(pub.verdict),
        scrub(pub.location),
        scrub(pub.problem),
        scrub(pub.published_body),
        pub.remote_id,
        None if pub.remote_url is None else scrub(pub.remote_url),
        1 if pub.redacted else 0,
        scrub(pub.privacy_reason),
        scrub(pub.error),
        pub.run_id,
        pub.head_sha,
        pub.created_at,
        pub.updated_at,
    )
    with contextlib.closing(_connect(db_path)) as con, con:
        con.execute(
            f"""
            INSERT INTO pr_publication ({_PUB_COLS})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo_slug, pr_number, finding_key) DO UPDATE SET
                status = excluded.status,
                kind = excluded.kind,
                verdict = excluded.verdict,
                location = excluded.location,
                problem = excluded.problem,
                published_body = excluded.published_body,
                remote_id = excluded.remote_id,
                remote_url = excluded.remote_url,
                redacted = excluded.redacted,
                privacy_reason = excluded.privacy_reason,
                error = excluded.error,
                run_id = excluded.run_id,
                head_sha = excluded.head_sha,
                updated_at = excluded.updated_at
            WHERE pr_publication.status != 'published'
            """,
            params,
        )
        row = con.execute(
            f"SELECT {_PUB_COLS} FROM pr_publication "
            "WHERE repo_slug = ? AND pr_number = ? AND finding_key = ?",
            (pub.repo_slug, pub.pr_number, pub.finding_key),
        ).fetchone()
    assert row is not None
    return _row_to_publication(row)
