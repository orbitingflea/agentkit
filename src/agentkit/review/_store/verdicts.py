"""Hash-bound privacy and push-gate verdict persistence in runs.sqlite."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.agent import SecretScrubber
from agentkit.review._store.db import connect, query_existing

PrivacyStage = Literal["fast", "recheck"]

_VERDICT_COLS = (
    "payload_hash, rules_digest, repo_slug, verdict_id, stage, "
    "choice, reason, run_id, created_at, updated_at"
)


@dataclass(frozen=True, slots=True)
class PrivacyVerdict:
    """One hash-bound verdict keyed by (payload_hash, rules_digest, repo_slug)."""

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


def read_privacy_verdict(
    db_path: Path, payload_hash: str, rules_digest: str, repo_slug: str
) -> PrivacyVerdict | None:
    """Read a privacy verdict by (payload_hash, rules_digest, repo_slug), or None if absent."""
    rows = query_existing(
        db_path,
        "privacy_verdict",
        f"SELECT {_VERDICT_COLS} FROM privacy_verdict "
        "WHERE payload_hash = ? AND rules_digest = ? AND repo_slug = ?",
        (payload_hash, rules_digest, repo_slug),
    )
    return _row_to_verdict(rows[0]) if rows else None


def read_privacy_verdict_by_id(db_path: Path, verdict_id: str) -> PrivacyVerdict | None:
    """Read a privacy verdict by its unique verdict_id, or None if absent."""
    rows = query_existing(
        db_path,
        "privacy_verdict",
        f"SELECT {_VERDICT_COLS} FROM privacy_verdict WHERE verdict_id = ?",
        (verdict_id,),
    )
    return _row_to_verdict(rows[0]) if rows else None


def save_privacy_verdict(
    db_path: Path, verdict: PrivacyVerdict, scrubber: SecretScrubber
) -> PrivacyVerdict:
    """Persist a monotonic privacy verdict (fast never overwrites; recheck is final) and return the stored row."""
    params = (
        verdict.payload_hash,
        verdict.rules_digest,
        verdict.repo_slug,
        verdict.verdict_id,
        verdict.stage,
        verdict.choice,
        scrubber.scrub_text(verdict.reason),
        verdict.run_id,
        verdict.created_at,
        verdict.updated_at,
    )
    sql = (
        f"INSERT OR IGNORE INTO privacy_verdict ({_VERDICT_COLS}) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        if verdict.stage == "fast"
        else f"INSERT INTO privacy_verdict ({_VERDICT_COLS}) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(payload_hash, rules_digest, repo_slug) DO UPDATE SET "
        "stage = excluded.stage, choice = excluded.choice, reason = excluded.reason, "
        "run_id = excluded.run_id, updated_at = excluded.updated_at "
        "WHERE privacy_verdict.stage != 'recheck'"
    )
    with contextlib.closing(connect(db_path)) as con, con:
        con.execute(sql, params)
        row = con.execute(
            f"SELECT {_VERDICT_COLS} FROM privacy_verdict "
            "WHERE payload_hash = ? AND rules_digest = ? AND repo_slug = ?",
            (verdict.payload_hash, verdict.rules_digest, verdict.repo_slug),
        ).fetchone()
    assert row is not None
    return _row_to_verdict(row)
