"""Overflow batch storage/formatting and receipt-reconciled delivery state mutations."""

from __future__ import annotations

import contextlib
import datetime
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.agent import SessionTarget
from agentkit.memory import ValidationError
from agentkit.memory._locks import (
    atomic_write_json,
    ensure_safe_dir,
    nonneg_int,
    read_regular_bytes,
)
from agentkit.memory._session_state import (
    _locked_session,
    _validate_session_id,
    format_read_cmd,
)

_OVERFLOW_DIRNAME = "overflow"
_OVERFLOW_TOKEN_RE = re.compile(r"^[0-9a-f]{8}\Z")
_MAX_OVERFLOW_FILES = 256
_MAX_PENDING_DELIVERIES = 32


@dataclass(frozen=True, slots=True)
class OverflowBatch:
    """Persisted overflow conflict groups and items addressable by `<8hex>` token."""

    token: str
    session: str
    created_at: str
    conflict_groups: tuple[dict[str, Any], ...]
    items: tuple[dict[str, Any], ...]


def validate_overflow_token(token: str) -> str:
    """Validate an `<8hex>` overflow batch token."""
    clean = token.strip().lower()
    if not _OVERFLOW_TOKEN_RE.match(clean):
        raise ValidationError(
            f"invalid overflow batch token {token!r}; expected 8 lowercase hex chars"
        )
    return clean


def save_overflow_batch(
    state_dir: Path,
    token: str,
    *,
    session: str,
    conflict_groups: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
) -> Path:
    """Atomically persist an overflow batch under `<state_dir>/overflow/<token>.json`."""
    clean = validate_overflow_token(token)
    ovf_dir = state_dir / _OVERFLOW_DIRNAME
    ensure_safe_dir(state_dir)
    ensure_safe_dir(ovf_dir)
    path = ovf_dir / f"{clean}.json"
    payload = {
        "token": clean,
        "session": session,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "conflict_groups": [dict(g) for g in conflict_groups],
        "items": [dict(i) for i in items],
    }
    atomic_write_json(path, payload)
    with contextlib.suppress(OSError):
        files = sorted(
            (p for p in ovf_dir.iterdir() if p.suffix == ".json" and p.is_file()),
            key=lambda p: p.stat().st_mtime_ns,
        )
        for stale in files[: max(0, len(files) - _MAX_OVERFLOW_FILES)]:
            with contextlib.suppress(OSError):
                stale.unlink()
    return path


def load_overflow_batch(state_dir: Path, token: str) -> OverflowBatch:
    """Load one persisted overflow batch by its `<8hex>` token."""
    clean = validate_overflow_token(token)
    path = state_dir / _OVERFLOW_DIRNAME / f"{clean}.json"
    try:
        raw = read_regular_bytes(path)
    except OSError as exc:
        raise ValidationError(f"overflow batch not found: {clean}") from exc
    if raw is None:
        raise ValidationError(f"overflow batch not found: {clean}")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"corrupted overflow batch {clean}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"corrupted overflow batch {clean}: expected object")
    cgs = data.get("conflict_groups", [])
    its = data.get("items", [])
    return OverflowBatch(
        token=clean,
        session=str(data.get("session", "")),
        created_at=str(data.get("created_at", "")),
        conflict_groups=tuple(g for g in cgs if isinstance(g, dict)),
        items=tuple(i for i in its if isinstance(i, dict)),
    )


def format_overflow_batch(
    batch: OverflowBatch, *, host_config: Path | None = None
) -> str:
    """Format an `OverflowBatch` for `agentkit memory overflow <token>` stdout."""
    read_cmd = (
        format_read_cmd(batch.session, host_config=host_config)
        if batch.session
        else "agentkit memory read <id>"
    )
    lines = [
        render(
            "memory/catalog#overflow",
            token=batch.token,
            session=batch.session,
            command=read_cmd,
        )
    ]
    for entry in (*batch.conflict_groups, *batch.items):
        rendered = entry.get("rendered")
        if isinstance(rendered, str) and rendered:
            lines.append(rendered)
    return "\n".join(lines)


def reconcile_delivered_receipts(
    state_dir: Path,
    session: str,
    delivered_receipts: Sequence[str],
) -> tuple[str, ...]:
    """Reconcile any `pending_deliveries` matching `delivered_receipts` into session state."""
    _validate_session_id(session)
    receipt_set = {r for r in delivered_receipts if isinstance(r, str) and r}
    if not receipt_set:
        return ()
    reconciled: list[str] = []
    with _locked_session(state_dir, session) as state:
        matched = sorted(
            (tok for tok in state.pending_deliveries if tok in receipt_set),
            key=lambda tok: (
                nonneg_int(state.pending_deliveries[tok].get("round", 0)),
                str(state.pending_deliveries[tok].get("created_at", "")),
                tok,
            ),
        )
        for tok in matched:
            rec = state.pending_deliveries.pop(tok)
            state.apply_delivery(rec)
            reconciled.append(tok)
    return tuple(reconciled)


def record_pending_delivery(
    state_dir: Path,
    session: str,
    batch_token: str,
    *,
    target_round: int,
    items: Sequence[Mapping[str, Any]],
    seen_conflicts: Mapping[str, str],
    deferred: Sequence[Mapping[str, Any]],
    target: SessionTarget | None = None,
) -> None:
    """Persist an unconfirmed delivery batch before returning `Post`."""
    _validate_session_id(session)
    resolved_target = target.to_dict() if target is not None else None
    with _locked_session(state_dir, session) as state:
        if resolved_target is not None:
            state.target = resolved_target
        state.pending_deliveries[batch_token] = {
            "round": target_round,
            "items": [dict(it) for it in items],
            "seen_conflicts": dict(seen_conflicts),
            "deferred": [dict(it) for it in deferred],
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="microseconds"
            ),
        }
        while len(state.pending_deliveries) > _MAX_PENDING_DELIVERIES:
            oldest = min(
                state.pending_deliveries,
                key=lambda tok: (
                    str(state.pending_deliveries[tok].get("created_at", "")),
                    nonneg_int(state.pending_deliveries[tok].get("round", 0)),
                    tok,
                ),
            )
            del state.pending_deliveries[oldest]


def commit_delivery(
    state_dir: Path,
    session: str,
    batch_token: str,
) -> tuple[str, ...]:
    """Commit a pending delivery on `on_delivered`; idempotent if already reconciled."""
    _validate_session_id(session)
    with _locked_session(state_dir, session) as state:
        rec = state.pending_deliveries.pop(batch_token, None)
        if rec is None:
            return ()
        return tuple(state.apply_delivery(rec))


def advance_selector_round(
    state_dir: Path,
    session: str,
    target_round: int,
    *,
    target: SessionTarget | None = None,
) -> int:
    """Advance `state.round` once for a completed zero-delivery selector run."""
    _validate_session_id(session)
    resolved_target = target.to_dict() if target is not None else None
    with _locked_session(state_dir, session) as state:
        if resolved_target is not None:
            state.target = resolved_target
        if target_round > state.round:
            state.round = target_round
            state.deferred = {}
        return state.round
