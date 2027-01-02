"""Per-channel Compactor recall/usage signals and telemetry JSONL helpers."""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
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
_SESSION_KEY = b'"session"'
_SESSION_KEY_LEN = len(_SESSION_KEY)
_SESSION_VALUE_RE = re.compile(rb'[ \t\r\n]*:[ \t\r\n]*"')


def _may_have_newly_injected(raw: bytes) -> bool:
    """Conservatively check whether a raw JSONL line may carry a non-empty `newly_injected`."""
    first = raw.find(_NEWLY_INJECTED_KEY)
    if first == -1:
        return b"\\u" in raw
    after = first + _NEWLY_INJECTED_KEY_LEN
    tail = raw[after : after + 5]
    if tail == b": []," or tail == b": []}":
        return b"\\u" in raw or raw.find(_NEWLY_INJECTED_KEY, after + 5) != -1
    if tail[:4] == b': ["' or _EMPTY_NEWLY_INJECTED_TAIL_RE.match(raw, after) is None:
        return True
    return b"\\u" in raw or raw.find(_NEWLY_INJECTED_KEY, after) != -1


def _may_match_session(raw: bytes, wanted_sids: Collection[bytes]) -> bool:
    """Conservatively check whether a raw JSONL line's `session` may be in `wanted_sids`."""
    if not wanted_sids:
        return False
    first = raw.find(_SESSION_KEY)
    if first == -1:
        return b"\\u" in raw
    after = first + _SESSION_KEY_LEN
    if raw[after : after + 3] == b': "':
        val_start = after + 3
    elif raw[after : after + 2] == b':"':
        val_start = after + 2
    else:
        match = _SESSION_VALUE_RE.match(raw, after)
        if match is None:
            return True
        val_start = match.end()
    val_end = raw.find(b'"', val_start)
    if val_end == -1:
        return True
    val = raw[val_start:val_end]
    if b"\\" in val or not val.isascii():
        return True
    if val in wanted_sids:
        return True
    return b"\\u" in raw or raw.find(_SESSION_KEY, val_end + 1) != -1


@dataclass(frozen=True, slots=True)
class ChannelSignal:
    """Code-computed 14-day recall/usage signals for one channel."""

    slug: str
    miss_count_14d: int = 0
    zero_read_ids: tuple[str, ...] = ()
    rediscovery_ids: tuple[str, ...] = ()
    telemetry_span_days: int = 0


def _iter_jsonl_since(
    path: Path, cutoff: float
) -> Iterator[tuple[float, dict[str, Any]]]:
    for row in iter_jsonl(path, reverse=True):
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None:
            continue
        if ts < cutoff - _REVERSE_CUTOFF_SLACK_S:
            break
        if ts >= cutoff:
            yield ts, row


def _logged_deliveries(
    state_dir: Path,
    *,
    reverse: bool = True,
    raw_filter: Callable[[bytes], bool] | None = None,
) -> Iterator[tuple[float, str, list[str]]]:
    """Yield the time, session and item IDs of each delivery in the selector log."""
    for row in iter_jsonl(
        state_dir / _SELECTOR_LOG_FILENAME,
        reverse=reverse,
        raw_filter=_may_have_newly_injected if raw_filter is None else raw_filter,
    ):
        ts = parse_iso_epoch(row.get("ts"))
        sid, raw_new = row.get("session"), row.get("newly_injected")
        if (
            row.get("status") == "ok"
            and ts is not None
            and isinstance(sid, str)
            and isinstance(raw_new, list)
        ):
            yield ts, sid, [iid for iid in raw_new if isinstance(iid, str)]


def _build_remaining_reads(
    read_rows: Sequence[tuple[str, str, float]],
) -> tuple[dict[tuple[str, str], float], Counter[str], set[bytes]]:
    remaining: dict[tuple[str, str], float] = {}
    sid_counts: Counter[str] = Counter()
    for sid, iid, read_ts in read_rows:
        if not sid or not iid:
            continue
        key = (sid, iid)
        prev = remaining.get(key)
        if prev is None:
            remaining[key] = read_ts
            sid_counts[sid] += 1
        elif read_ts < prev:
            remaining[key] = read_ts
    wanted_sids = {sid.encode("utf-8") for sid in sid_counts}
    return remaining, sid_counts, wanted_sids


def _scan_selector_deliveries(
    state_dir: Path,
    read_rows: Sequence[tuple[str, str, float]],
    *,
    used_since: float | None = None,
    used_out: set[str] | None = None,
) -> dict[tuple[str, str], float]:
    remaining, sid_counts, wanted_sids = _build_remaining_reads(read_rows)
    collect_used = used_since is not None and used_out is not None
    if not remaining and not collect_used:
        return {}
    used_floor = (
        used_since - _REVERSE_CUTOFF_SLACK_S if used_since is not None else None
    )
    delivered: dict[tuple[str, str], float] = {}

    def _raw_filter(raw: bytes) -> bool:
        if not _may_have_newly_injected(raw):
            return False
        return collect_used or _may_match_session(raw, wanted_sids)

    for ts, sid, item_ids in _logged_deliveries(state_dir, raw_filter=_raw_filter):
        if collect_used:
            assert (
                used_since is not None
                and used_floor is not None
                and used_out is not None
            )
            if ts < used_floor:
                collect_used = False
            elif ts >= used_since:
                used_out.update(item_ids)
        if remaining:
            for iid in item_ids:
                key = (sid, iid)
                min_read_ts = remaining.get(key)
                if min_read_ts is None:
                    continue
                prev = delivered.get(key)
                if prev is None or ts < prev:
                    delivered[key] = ts
                if ts <= min_read_ts:
                    del remaining[key]
                    left = sid_counts[sid] - 1
                    if left == 0:
                        del sid_counts[sid]
                        wanted_sids.discard(sid.encode("utf-8"))
                    else:
                        sid_counts[sid] = left
        if not collect_used and not remaining:
            break
    return delivered


def _selector_deliveries(
    state_dir: Path, read_rows: Sequence[tuple[str, str, float]]
) -> dict[tuple[str, str], float]:
    return _scan_selector_deliveries(state_dir, read_rows)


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
    sid_counts: Counter[str] = Counter(sid for sid, _ in remaining)
    wanted_sids = {sid.encode("utf-8") for sid in sid_counts}

    def _raw_filter(raw: bytes) -> bool:
        return _may_have_newly_injected(raw) and _may_match_session(raw, wanted_sids)

    for _ts, sid, item_ids in _logged_deliveries(state_dir, raw_filter=_raw_filter):
        found = remaining.intersection((sid, iid) for iid in item_ids)
        if not found:
            continue
        delivered.update(found)
        remaining.difference_update(found)
        left = sid_counts[sid] - len(found)
        if left <= 0:
            del sid_counts[sid]
            wanted_sids.discard(sid.encode("utf-8"))
        else:
            sid_counts[sid] = left
        if not remaining:
            break
    return delivered


def _pool_id(iid: object, pool: Pool) -> str | None:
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
    # A delivery shows the full body, so it counts as a read.
    first_read = (
        ts
        for row in iter_jsonl(telemetry_path)
        if (ts := parse_iso_epoch(row.get("ts"))) is not None
        and _pool_id(row.get("id"), routing.pool) is not None
    )
    first_delivery = (
        ts
        for ts, _sid, item_ids in _logged_deliveries(state_dir, reverse=False)
        if any(_pool_id(iid, routing.pool) is not None for iid in item_ids)
    )
    earliest_ts = min(next(first_read, cur_now), next(first_delivery, cur_now))
    used: set[str] = set()
    miss_by_item: Counter[str] = Counter()
    session_reads: list[tuple[str, str, float]] = []
    if target_members is None or target_members:
        for ts, row in _iter_jsonl_since(telemetry_path, cutoff):
            iid = _pool_id(row.get("id"), routing.pool)
            if iid is None or (
                target_members is not None and iid not in target_members
            ):
                continue
            used.add(iid)
            sid = row.get("session")
            if isinstance(sid, str) and sid:
                session_reads.append((sid, iid, ts))

    telemetry_span_days = int((cur_now - earliest_ts) / 86400.0)
    zero_read_ready = telemetry_span_days >= _WINDOW_DAYS
    has_targets = target_members is None or bool(target_members)
    if session_reads or (zero_read_ready and has_targets):
        delivered_ts = _scan_selector_deliveries(
            state_dir,
            session_reads,
            used_since=cutoff if zero_read_ready and has_targets else None,
            used_out=used if zero_read_ready and has_targets else None,
        )
        for sid, iid, ts in session_reads:
            if _is_undelivered_read(delivered_ts, sid, iid, ts):
                miss_by_item[iid] += 1

    redisc_items: set[str] = set()
    if has_targets:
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
