"""Per-channel Compactor recall/usage signals and telemetry JSONL helpers."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import stat
import time
from collections import Counter
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from agentkit.memory import Pool, ValidationError
from agentkit.memory._ids import item_id_created_epoch, item_sort_key, pool_for_item_id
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
_REVERSE_CHUNK_BYTES = 65536
_REVERSE_CUTOFF_SLACK_S = 60.0


@dataclass(frozen=True, slots=True)
class ChannelSignal:
    """Code-computed 14-day recall/usage signals for one channel."""

    slug: str
    miss_count_14d: int = 0
    zero_read_ids: tuple[str, ...] = ()
    rediscovery_ids: tuple[str, ...] = ()
    telemetry_span_days: int = 0


@contextlib.contextmanager
def _open_regular_file(path: Path) -> Generator[BinaryIO | None]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            yield None
            return
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            yield None
            return
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        yield handle


def _parse_jsonl_line(raw: bytes) -> dict[str, Any] | None:
    if not raw.strip():
        return None
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _iter_jsonl(path: Path, *, reverse: bool = False) -> Iterator[dict[str, Any]]:
    with _open_regular_file(path) as handle:
        if handle is None:
            return
        if not reverse:
            for raw in handle:
                if (row := _parse_jsonl_line(raw)) is not None:
                    yield row
            return
        pos, carry = handle.seek(0, os.SEEK_END), b""
        while pos > 0:
            read_start = max(0, pos - _REVERSE_CHUNK_BYTES)
            handle.seek(read_start)
            lines = (handle.read(pos - read_start) + carry).split(b"\n")
            pos, carry = read_start, lines[0]
            for raw in reversed(lines[1:]):
                if (row := _parse_jsonl_line(raw)) is not None:
                    yield row
        if carry and (row := _parse_jsonl_line(carry)) is not None:
            yield row


def _iter_jsonl_since(
    path: Path, cutoff: float, *, slack_s: float = _REVERSE_CUTOFF_SLACK_S
) -> Iterator[tuple[float, dict[str, Any]]]:
    stop_before = cutoff - max(0.0, slack_s)
    for row in _iter_jsonl(path, reverse=True):
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None:
            continue
        if ts < stop_before:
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
    for row in _iter_jsonl(state_dir / _SELECTOR_LOG_FILENAME, reverse=True):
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
            s_state = _load_session_state(_session_path(state_dir, sid))
        except OSError:
            continue
        found = {
            (sid, iid) for iid in iids if iid in s_state.injected or iid in s_state.read
        }
        delivered.update(found)
        remaining.difference_update(found)
    if not remaining:
        return delivered
    needed_sessions = {sid for sid, _ in remaining}
    for row in _iter_jsonl(state_dir / _SELECTOR_LOG_FILENAME, reverse=True):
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


def was_item_delivered_to_session(
    state_dir: Path, session_id: str, item_id: str
) -> bool:
    """Return True if `item_id` was delivered to `session_id` via selector or session state."""
    return bool(find_delivered_session_items(state_dir, ((session_id, item_id),)))


def _item_created_epoch(
    item_id: str, item_created_epochs: Mapping[str, float] | None
) -> float:
    if item_created_epochs is not None:
        raw = item_created_epochs.get(item_id)
        if raw is not None and raw > 0.0:
            return raw
    return item_id_created_epoch(item_id)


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
    days: int = 14,
    now: float | None = None,
    item_created_epochs: Mapping[str, float] | None = None,
) -> dict[str, ChannelSignal]:
    """Compute per-channel 14-day recall/usage signals with cold-start zero-read gating."""
    cur_now = time.time() if now is None else now
    window_days = max(1, days)
    min_age_s = window_days * 86400.0
    cutoff = cur_now - min_age_s
    telemetry_path = state_dir / _TELEMETRY_FILENAME
    earliest_ts = next(
        (
            ts
            for row in _iter_jsonl(telemetry_path)
            if (ts := parse_iso_epoch(row.get("ts"))) is not None
            and _row_pool_id(row, routing.pool) is not None
        ),
        None,
    )
    read_counts: Counter[str] = Counter()
    miss_by_item: Counter[str] = Counter()
    session_reads: list[tuple[str, str, float]] = []
    for ts, row in _iter_jsonl_since(telemetry_path, cutoff):
        iid = _row_pool_id(row, routing.pool)
        if iid is None:
            continue
        read_counts[iid] += 1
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
    zero_read_ready = telemetry_span_days >= window_days

    redisc_items: set[str] = set()
    for _ts, row in _iter_jsonl_since(state_dir / COMPACTOR_LOG_FILENAME, cutoff):
        raw_ids = row.get("rediscovery_target_ids")
        if isinstance(raw_ids, list):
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
    "_is_undelivered_read",
    "_iter_jsonl",
    "_iter_jsonl_since",
    "_selector_deliveries",
    "compute_channel_signals",
    "extract_session_ids_from_sources",
    "find_delivered_session_items",
    "was_item_delivered_to_session",
]
