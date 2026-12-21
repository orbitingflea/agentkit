"""Receipt-reconciled delivery state mutations for session snapshots."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.agent import SessionTarget
from agentkit.memory._locks import nonneg_int
from agentkit.memory._session_state import _locked_session, _validate_session_id

_MAX_PENDING_DELIVERIES = 32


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
        state.round = max(state.round, target_round)
        return state.round
