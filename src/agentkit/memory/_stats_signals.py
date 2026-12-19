"""Per-channel Compactor recall/usage signals and telemetry JSONL helpers."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import ValidationError
from agentkit.memory._ids import item_id_created_epoch, item_sort_key, pool_for_item_id
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._routing import PoolRouting
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    _TELEMETRY_FILENAME,
    _load_session_state,
    _session_path,
)
from agentkit.memory._source import parse_source_ref
from agentkit.memory._yaml import parse_iso_epoch

COMPACTOR_LOG_FILENAME = "compactor.jsonl"


@dataclass(frozen=True, slots=True)
class ChannelSignal:
    """Code-computed 14-day recall/usage signals for one channel."""

    slug: str
    miss_count_14d: int = 0
    zero_read_ids: tuple[str, ...] = ()
    rediscovery_ids: tuple[str, ...] = ()
    telemetry_span_days: int = 0


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.is_symlink():
        return []
    raw = read_regular_bytes(path)
    if raw is None:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _collect_selector_deliveries(
    selector_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], list[float]]:
    delivered: dict[tuple[str, str], list[float]] = {}
    for row in selector_rows:
        if row.get("status") != "ok":
            continue
        sid, ts = row.get("session"), parse_iso_epoch(row.get("ts"))
        raw_new = row.get("newly_injected")
        if (
            not isinstance(sid, str)
            or not sid
            or ts is None
            or not isinstance(raw_new, list)
        ):
            continue
        for iid in raw_new:
            if isinstance(iid, str) and iid:
                delivered.setdefault((sid, iid), []).append(ts)
    for ts_list in delivered.values():
        ts_list.sort()
    return delivered


def _is_undelivered_read(
    delivered_ts: Mapping[tuple[str, str], Sequence[float]],
    session_id: str,
    item_id: str,
    read_ts: float,
) -> bool:
    times = delivered_ts.get((session_id, item_id))
    return not times or times[0] > read_ts


def extract_session_ids_from_sources(sources: Sequence[str]) -> tuple[str, ...]:
    """Extract unique session IDs referenced by `session:<sid>@...` source locators."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in sources:
        try:
            ref = parse_source_ref(raw)
        except ValidationError:
            continue
        if ref.session_id and ref.session_id not in seen:
            seen.add(ref.session_id)
            found.append(ref.session_id)
    return tuple(found)


def was_item_delivered_to_session(
    state_dir: Path, session_id: str, item_id: str
) -> bool:
    """Return True if `item_id` was delivered to `session_id` via selector or session state."""
    try:
        s_state = _load_session_state(_session_path(state_dir, session_id))
        if item_id in s_state.injected or item_id in s_state.read:
            return True
    except OSError:
        pass
    for row in _iter_jsonl(state_dir / _SELECTOR_LOG_FILENAME):
        if row.get("status") == "ok" and row.get("session") == session_id:
            raw_new = row.get("newly_injected")
            if isinstance(raw_new, list) and item_id in raw_new:
                return True
    return False


def _item_created_epoch(
    item_id: str, item_created_epochs: Mapping[str, float] | None
) -> float:
    if item_created_epochs is not None:
        raw = item_created_epochs.get(item_id)
        if raw is not None and raw > 0.0:
            return raw
    return item_id_created_epoch(item_id)


def compute_channel_signals(
    state_dir: Path,
    routing: PoolRouting,
    *,
    days: int = 14,
    now: float | None = None,
    item_created_epochs: Mapping[str, float] | None = None,
) -> dict[str, ChannelSignal]:
    """Compute per-channel 14-day recall/usage signals with cold-start zero-read gating."""
    cur_now = time.time() if now is None else now
    window_days = max(1, days)
    min_age_s = window_days * 86400.0
    cutoff = cur_now - min_age_s
    delivered_ts = _collect_selector_deliveries(
        _iter_jsonl(state_dir / _SELECTOR_LOG_FILENAME)
    )
    read_counts: Counter[str] = Counter()
    miss_by_item: Counter[str] = Counter()
    earliest_ts: float | None = None
    for row in _iter_jsonl(state_dir / _TELEMETRY_FILENAME):
        ts = parse_iso_epoch(row.get("ts"))
        iid = row.get("id")
        if ts is None or not isinstance(iid, str) or not iid:
            continue
        try:
            row_pool = pool_for_item_id(iid)
        except ValidationError:
            continue
        if row_pool is not routing.pool:
            continue
        if earliest_ts is None or ts < earliest_ts:
            earliest_ts = ts
        if ts < cutoff:
            continue
        read_counts[iid] += 1
        sid = row.get("session")
        if (
            isinstance(sid, str)
            and sid
            and _is_undelivered_read(delivered_ts, sid, iid, ts)
        ):
            miss_by_item[iid] += 1

    telemetry_span_days = (
        int(max(0.0, (cur_now - earliest_ts) / 86400.0))
        if earliest_ts is not None
        else 0
    )
    zero_read_ready = telemetry_span_days >= window_days

    redisc_items: set[str] = set()
    for row in _iter_jsonl(state_dir / COMPACTOR_LOG_FILENAME):
        ts = parse_iso_epoch(row.get("ts"))
        raw_ids = row.get("rediscovery_target_ids")
        if ts is not None and ts >= cutoff and isinstance(raw_ids, list):
            redisc_items.update(i for i in raw_ids if isinstance(i, str) and i)

    def _is_aged_zero_read(item_id: str) -> bool:
        if not zero_read_ready or read_counts.get(item_id, 0) != 0:
            return False
        created = _item_created_epoch(item_id, item_created_epochs)
        return created > 0.0 and (cur_now - created) >= min_age_s

    return {
        slug: ChannelSignal(
            slug=slug,
            miss_count_14d=sum(miss_by_item.get(m, 0) for m in ch.members),
            zero_read_ids=tuple(
                sorted(
                    (m for m in ch.members if _is_aged_zero_read(m)),
                    key=item_sort_key,
                )
            ),
            rediscovery_ids=tuple(
                sorted((m for m in ch.members if m in redisc_items), key=item_sort_key)
            ),
            telemetry_span_days=telemetry_span_days,
        )
        for slug, ch in routing.channels.items()
    }


__all__ = [
    "COMPACTOR_LOG_FILENAME",
    "ChannelSignal",
    "_collect_selector_deliveries",
    "_is_undelivered_read",
    "_iter_jsonl",
    "compute_channel_signals",
    "extract_session_ids_from_sources",
    "was_item_delivered_to_session",
]
