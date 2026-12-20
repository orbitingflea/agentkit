"""SQLite-backed principal token issuance, authentication, and revocation."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager

from agentkit.store._errors import StoreAuthError, StoreConflictError
from agentkit.store._models import (
    TokenRecord,
    TokenRole,
    hash_token,
    mint_raw_token,
    utc_now_iso,
    validate_principal,
    validate_role,
)

ConnectFn = Callable[[], AbstractContextManager[sqlite3.Connection]]


def _row_to_token(row: sqlite3.Row) -> TokenRecord:
    return TokenRecord(
        token_hash=row["token_hash"],
        principal=row["principal"],
        role=row["role"],
        created_at=row["created_at"],
        last_used_at=row["last_used_at"],
        revoked_at=row["revoked_at"],
    )


class TokenStore:
    """Manages hashed principal bearer tokens inside the store SQLite catalog."""

    def __init__(self, connect: ConnectFn) -> None:
        self._connect = connect

    def mint_token(
        self,
        principal: str,
        role: str,
        *,
        replace: bool = False,
    ) -> tuple[str, TokenRecord]:
        name = validate_principal(principal)
        trole: TokenRole = validate_role(role)
        raw = mint_raw_token()
        digest = hash_token(raw)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                active = conn.execute(
                    "SELECT token_hash FROM tokens "
                    "WHERE principal = ? AND revoked_at IS NULL",
                    (name,),
                ).fetchone()
                if active is not None:
                    if not replace:
                        raise StoreConflictError(
                            f"active token already exists for principal {name!r}"
                        )
                    conn.execute(
                        "UPDATE tokens SET revoked_at = ? "
                        "WHERE principal = ? AND revoked_at IS NULL",
                        (now, name),
                    )
                row = conn.execute(
                    "INSERT INTO tokens (token_hash, principal, role, created_at, "
                    "last_used_at, revoked_at) VALUES (?, ?, ?, ?, NULL, NULL) "
                    "RETURNING *",
                    (digest, name, trole, now),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        assert row is not None
        return raw, _row_to_token(row)

    def revoke_token(self, principal: str) -> int:
        name = validate_principal(principal)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE tokens SET revoked_at = ? "
                    "WHERE principal = ? AND revoked_at IS NULL",
                    (now, name),
                )
                conn.execute("COMMIT")
                return cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def authenticate(self, raw_token: str) -> TokenRecord:
        if not raw_token or len(raw_token) < 16:
            raise StoreAuthError("invalid bearer token")
        digest = hash_token(raw_token)
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE tokens SET last_used_at = ? "
                "WHERE token_hash = ? AND revoked_at IS NULL "
                "RETURNING *",
                (now, digest),
            ).fetchone()
            if row is None:
                raise StoreAuthError("invalid or revoked bearer token")
            return _row_to_token(row)

    def list_tokens(self, *, include_revoked: bool = False) -> tuple[TokenRecord, ...]:
        sql = "SELECT * FROM tokens"
        if not include_revoked:
            sql += " WHERE revoked_at IS NULL"
        sql += " ORDER BY principal ASC, created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            return tuple(_row_to_token(r) for r in rows)
