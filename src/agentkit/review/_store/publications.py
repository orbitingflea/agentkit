"""PR finding publication ledger in runs.sqlite."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.agent import SecretScrubber
from agentkit.review._store.db import connect, query_existing

PublicationStatus = Literal["published", "blocked_privacy", "failed"]
PublicationKind = Literal["review_comment", "issue_comment", "issue", "none"]

_STATUS: dict[str, PublicationStatus] = {
    "published": "published",
    "blocked_privacy": "blocked_privacy",
}
_KIND: dict[str, PublicationKind] = {
    "review_comment": "review_comment",
    "issue_comment": "issue_comment",
    "issue": "issue",
}
_PUB_UPDATE_COLS = (
    "status",
    "kind",
    "verdict",
    "location",
    "problem",
    "published_body",
    "remote_id",
    "remote_url",
    "redacted",
    "privacy_reason",
    "error",
    "run_id",
    "head_sha",
    "updated_at",
)
_PUB_COLS = (
    "repo_slug, pr_number, finding_key, status, kind, verdict, location, "
    "problem, published_body, remote_id, remote_url, redacted, "
    "privacy_reason, error, run_id, head_sha, created_at, updated_at"
)
_PUB_SET = ", ".join(f"{col} = excluded.{col}" for col in _PUB_UPDATE_COLS)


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


def _row_to_publication(row: tuple[object, ...]) -> PrPublication:
    raw_pr_num = row[1]
    pr_number = raw_pr_num if isinstance(raw_pr_num, int) else int(str(raw_pr_num))
    return PrPublication(
        repo_slug=str(row[0]),
        pr_number=pr_number,
        finding_key=str(row[2]),
        status=_STATUS.get(str(row[3]), "failed"),
        kind=_KIND.get(str(row[4]), "none"),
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


def read_pr_publication(
    db_path: Path, repo_slug: str, pr_number: int, finding_key: str
) -> PrPublication | None:
    """Read a recorded PR publication by (repo_slug, pr_number, finding_key), or None."""
    rows = query_existing(
        db_path,
        "pr_publication",
        f"SELECT {_PUB_COLS} FROM pr_publication "
        "WHERE repo_slug = ? AND pr_number = ? AND finding_key = ?",
        (repo_slug, pr_number, finding_key),
    )
    return _row_to_publication(rows[0]) if rows else None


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
    placeholders = ", ".join("?" * len(params))
    with contextlib.closing(connect(db_path)) as con, con:
        con.execute(
            f"INSERT INTO pr_publication ({_PUB_COLS}) VALUES ({placeholders}) "
            f"ON CONFLICT(repo_slug, pr_number, finding_key) DO UPDATE SET {_PUB_SET} "
            "WHERE pr_publication.status != 'published'",
            params,
        )
        row = con.execute(
            f"SELECT {_PUB_COLS} FROM pr_publication "
            "WHERE repo_slug = ? AND pr_number = ? AND finding_key = ?",
            (pub.repo_slug, pub.pr_number, pub.finding_key),
        ).fetchone()
    assert row is not None
    return _row_to_publication(row)
