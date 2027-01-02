"""Per-channel Compactor recall/usage signals and telemetry JSONL helpers."""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import Pool, ValidationError
from agentkit.memory._ids import item_id_created_epoch, item_sort_key, pool_for_item_id
from agentkit.memory._locks import iter_jsonl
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
_REVERSE_CUTOFF_SLACK_S = 60.0
_WINDOW_DAYS = 14
_NEWLY_INJECTED_KEY = b'"newly_injected"'
_NEWLY_INJECTED_KEY_LEN = len(_NEWLY_INJECTED_KEY)
_EMPTY_NEWLY_INJECTED_TAIL_RE = re.compile(
    rb"[ \t\r\n]*:[ \t\r\n]*\[[ \t\r\n]*\][ \t\r\n]*[,}]"
)


def _may_have_newly_injected(raw: bytes) -> bool:
    """Conservatively check whether a raw JSONL line may carry a non-empty `newly_injected`."""
    first = raw.find(_NEWLY_INJECTED_KEY)
    if first == -1:
        return b"\\u" in raw
    after = first + _NEWLY_INJECTED_KEY_LEN
    tail = raw[after : after + 5]
    if tail.startswith(b': ["'):
        return True
    if (
        tail != b": [],"
        and tail != b": []}"
        and _EMPTY_NEWLY_INJECTED_TAIL_RE.match(raw, after) is None
    ):
        return True
    return b"\\u" in raw or raw.find(_NEWLY_INJECTED_KEY, first + 1) != -1


@dataclass(frozen=True, slots=True)
class ChannelSignal:
    """Code-computed 14-day recall/usage signals for one channel."""

    slug: str
    miss_count_14d: int = 0
    zero_read_ids: tuple[str, ...] = ()
    rediscovery_ids: tuple[str, ...] = ()
    telemetry_span_days: int = 0


def _iter_jsonl_since(
    path: Path,
    cutoff: float,
    *,
    raw_filter: Callable[[bytes], bool] | None = None,
) -> Iterator[tuple[float, dict[str, Any]]]:
    for row in iter_jsonl(path, reverse=True, raw_filter=raw_filter):
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None:
            continue
        if ts < cutoff - _REVERSE_CUTOFF_SLACK_S:
            break
        if ts >= cutoff:
            yield ts, row


def _selector_deliveries(
    state_dir: Path, read_rows: Sequence[tuple[str, str, float]]
) -> dict[tuple[str, str], float]:
    remaining: dict[tuple[str, str], float] = {}
    for sid, iid, read_ts in read_rows:
        if not sid or not iid:
            continue
        key = (sid, iid)
        prev = remaining.get(key)
        if prev is None or read_ts < prev:
            remaining[key] = read_ts
    if not remaining:
        return {}
    needed_sessions = {sid for sid, _ in remaining}
    delivered: dict[tuple[str, str], float] = {}
    for row in iter_jsonl(
        state_dir / _SELECTOR_LOG_FILENAME,
        reverse=True,
        raw_filter=_may_have_newly_injected,
    ):
        if row.get("status") != "ok":
            continue
        sid, raw_new = row.get("session"), row.get("newly_injected")
        if (
            not isinstance(sid, str)
            or sid not in needed_sessions
            or not isinstance(raw_new, list)
        ):
            continue
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None:
            continue
        for iid in raw_new:
            if not isinstance(iid, str):
                continue
            key = (sid, iid)
            min_read_ts = remaining.get(key)
            if min_read_ts is None:
                continue
            prev = delivered.get(key)
            if prev is None or ts < prev:
                delivered[key] = ts
            if ts <= min_read_ts:
                del remaining[key]
        if not remaining:
            break
    return delivered


def _is_undelivered_read(
    delivered_ts: Mapping[tuple[str, str], float],
    session_id: str,
    item_id: str,
    read_ts: float,
) -> bool:
    first = delivered_ts.get((session_id, item_id))
    return first is None or first > read_ts


def extract_session_ids_from_sources(sources: Sequence[str]) -> tuple[str, ...]:
    """Extract unique session IDs referenced by `session:<sid>@...` source locators."""
    found: dict[str, None] = {}
    for raw in sources:
        try:
            ref = parse_source_ref(raw)
        except ValidationError:
            continue
        if ref.session_id:
            found[ref.session_id] = None
    return tuple(found)


def find_delivered_session_items(
    state_dir: Path, pairs: Iterable[tuple[str, str]]
) -> set[tuple[str, str]]:
    """Return the subset of `(session_id, item_id)` pairs delivered via session state or selector."""
    remaining = set(pairs)
    delivered: set[tuple[str, str]] = set()
    by_session: dict[str, set[str]] = {}
    for sid, iid in remaining:
        by_session.setdefault(sid, set()).add(iid)
    for sid, iids in by_session.items():
        try:
            shown = _load_session_state(_session_path(state_dir, sid)).delivered()
        except OSError:
            continue
        found = {(sid, iid) for iid in iids.intersection(shown)}
        delivered.update(found)
        remaining.difference_update(found)
    if not remaining:
        return delivered
    needed_sessions = {sid for sid, _ in remaining}
    for row in iter_jsonl(
        state_dir / _SELECTOR_LOG_FILENAME,
        reverse=True,
        raw_filter=_may_have_newly_injected,
    ):
        sid, raw_new = row.get("session"), row.get("newly_injected")
        if (
            row.get("status") != "ok"
            or not isinstance(sid, str)
            or sid not in needed_sessions
            or not isinstance(raw_new, list)
        ):
            continue
        for iid in raw_new:
            if isinstance(iid, str) and (sid, iid) in remaining:
                delivered.add((sid, iid))
                remaining.discard((sid, iid))
        if not remaining:
            break
    return delivered


def _row_pool_id(row: Mapping[str, Any], pool: Pool) -> str | None:
    iid = row.get("id")
    if not isinstance(iid, str) or not iid:
        return None
    try:
        return iid if pool_for_item_id(iid) is pool else None
    except ValidationError:
        return None


def compute_channel_signals(
    state_dir: Path,
    routing: PoolRouting,
    *,
    now: float | None = None,
    item_created_epochs: Mapping[str, float] | None = None,
    channel_slug: str | None = None,
) -> dict[str, ChannelSignal]:
    """Compute per-channel 14-day recall/usage signals with cold-start zero-read gating."""
    if channel_slug is not None:
        target_ch = routing.channels.get(channel_slug)
        if target_ch is None:
            return {}
        target_channels = {channel_slug: target_ch}
        target_members: frozenset[str] | None = frozenset(target_ch.members)
    else:
        target_channels = routing.channels
        target_members = None

    cur_now = time.time() if now is None else now
    min_age_s = _WINDOW_DAYS * 86400.0
    cutoff = cur_now - min_age_s
    telemetry_path = state_dir / _TELEMETRY_FILENAME
    earliest_ts = next(
        (
            ts
            for row in iter_jsonl(telemetry_path)
            if (ts := parse_iso_epoch(row.get("ts"))) is not None
            and _row_pool_id(row, routing.pool) is not None
        ),
        None,
    )
    used: set[str] = set()
    miss_by_item: Counter[str] = Counter()
    session_reads: list[tuple[str, str, float]] = []
    if target_members is None or target_members:
        for ts, row in _iter_jsonl_since(telemetry_path, cutoff):
            iid = _row_pool_id(row, routing.pool)
            if iid is None or (
                target_members is not None and iid not in target_members
            ):
                continue
            used.add(iid)
            sid = row.get("session")
            if isinstance(sid, str) and sid:
                session_reads.append((sid, iid, ts))

    if session_reads:
        delivered_ts = _selector_deliveries(state_dir, session_reads)
        for sid, iid, ts in session_reads:
            if _is_undelivered_read(delivered_ts, sid, iid, ts):
                miss_by_item[iid] += 1

    telemetry_span_days = (
        int(max(0.0, (cur_now - earliest_ts) / 86400.0))
        if earliest_ts is not None
        else 0
    )
    zero_read_ready = telemetry_span_days >= _WINDOW_DAYS

    redisc_items: set[str] = set()
    if target_members is None or target_members:
        for _ts, row in _iter_jsonl_since(state_dir / COMPACTOR_LOG_FILENAME, cutoff):
            raw_ids = row.get("rediscovery_target_ids")
            if isinstance(raw_ids, list):
                redisc_items.update(
                    i
                    for i in raw_ids
                    if isinstance(i, str)
                    and i
                    and (target_members is None or i in target_members)
                )

    # A delivery shows the full body, so it counts as a read.
    if zero_read_ready:
        for _ts, row in _iter_jsonl_since(
            state_dir / _SELECTOR_LOG_FILENAME,
            cutoff,
            raw_filter=_may_have_newly_injected,
        ):
            used.update(row.get("newly_injected") or ())

    def _is_aged_zero_read(item_id: str) -> bool:
        if not zero_read_ready or item_id in used:
            return False
        created = (item_created_epochs or {}).get(item_id) or item_id_created_epoch(
            item_id
        )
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
        for slug, ch in target_channels.items()
    }
