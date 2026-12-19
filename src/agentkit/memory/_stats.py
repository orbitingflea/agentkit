"""Health telemetry aggregation (`agentkit memory stats`) and per-channel Compactor signals."""

from __future__ import annotations

import datetime
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import (
    DEFAULT_DRAWER_SOFT_MAX,
    DEFAULT_DRAWER_SOFT_MIN,
    Pool,
    ValidationError,
)
from agentkit.memory._bookmarks import REVIEW_NEEDED_FILENAME
from agentkit.memory._ids import item_id_created_epoch, pool_for_item_id
from agentkit.memory._routing import (
    is_channel_oversized,
    is_channel_undersized,
    open_routing_locked,
)
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    _TELEMETRY_FILENAME,
)
from agentkit.memory._stats_signals import (
    COMPACTOR_LOG_FILENAME,
    _collect_selector_deliveries,
    _is_undelivered_read,
    _iter_jsonl,
)
from agentkit.memory._store import load_pool_items
from agentkit.memory._write_lint import WRITE_LINT_LOG_FILENAME
from agentkit.memory._yaml import parse_iso_epoch


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return round(float(ordered[lo]), 2)
    return round(float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)), 2)


def _summarize_ints(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p90": None, "max": None}
    floats = [float(v) for v in values]
    return {
        "count": len(values),
        "p50": _percentile(floats, 50.0),
        "p90": _percentile(floats, 90.0),
        "max": max(values),
    }


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _item_matches_pool(item_id: str, allowed_pools: frozenset[str]) -> bool:
    if not allowed_pools:
        return True
    try:
        return pool_for_item_id(item_id).value in allowed_pools
    except ValidationError:
        return False


def _row_matches_pool(row: Mapping[str, Any], allowed_pools: frozenset[str]) -> bool:
    if not allowed_pools:
        return True
    raw_pool = row.get("pool")
    if isinstance(raw_pool, str) and raw_pool:
        return raw_pool in allowed_pools
    raw_id = row.get("id")
    if isinstance(raw_id, str) and raw_id:
        return _item_matches_pool(raw_id, allowed_pools)
    return False


def _scan_store_stats(
    synced: Path | None,
    local: Path | None,
    *,
    state_dir: Path,
    pools: Sequence[Pool],
    cutoff: float,
    cur_now: float,
    drawer_soft_min: int,
    drawer_soft_max: int,
) -> tuple[
    list[int],
    list[int],
    list[float],
    tuple[int | None, str | None, str | None],
    int,
    dict[str, Any],
]:
    body_all: list[int] = []
    body_win: list[int] = []
    buf_ages: list[float] = []
    oldest_days: int | None = None
    oldest_slug: str | None = None
    oldest_date: str | None = None
    open_conflicts = 0
    pools_summary: dict[str, Any] = {}
    today = datetime.datetime.fromtimestamp(cur_now, tz=datetime.UTC).date()

    with open_routing_locked(
        synced,
        local,
        state_dir=state_dir,
        pools=pools,
        require_configured=False,
    ) as routing:
        if routing is None:
            return body_all, body_win, buf_ages, (None, None, None), 0, {}
        for pool, pr in routing.pools.items():
            pool_items = load_pool_items(pr.root, pool)
            by_id = {it.id: it for it in pool_items}
            for it in pool_items:
                blen = len(it.body)
                body_all.append(blen)
                rec_ts = parse_iso_epoch(it.recorded_at)
                if rec_ts is not None and rec_ts >= cutoff:
                    body_win.append(blen)
            for bid in pr.buffer_ids:
                it = by_id.get(bid)
                created = parse_iso_epoch(it.recorded_at) if it is not None else None
                if created is None:
                    created = item_id_created_epoch(bid)
                buf_ages.append(max(0.0, (cur_now - created) / 3600.0))

            open_conflicts += len(pr.conflicts)
            for slug, ch in pr.channels.items():
                try:
                    age_days = max(
                        0, (today - datetime.date.fromisoformat(ch.checked)).days
                    )
                except ValueError:
                    continue
                if oldest_days is None or age_days > oldest_days:
                    oldest_days = age_days
                    oldest_slug = f"{pool.value}/{slug}"
                    oldest_date = ch.checked
            pools_summary[pool.value] = {
                "items": len(pr.item_ids),
                "channels": len(pr.channels),
                "buffer": len(pr.buffer_ids),
                "open_conflicts": len(pr.conflicts),
                "oversized_channels": sorted(
                    s
                    for s, ch in pr.channels.items()
                    if is_channel_oversized(len(ch.members), drawer_soft_max)
                ),
                "undersized_channels": sorted(
                    s
                    for s, ch in pr.channels.items()
                    if is_channel_undersized(s, len(ch.members), drawer_soft_min)
                ),
            }
    return (
        body_all,
        body_win,
        buf_ages,
        (oldest_days, oldest_slug, oldest_date),
        open_conflicts,
        pools_summary,
    )


def compute_stats(
    synced: Path | None,
    local: Path | None,
    *,
    state_dir: Path,
    days: int = 7,
    pools: Sequence[Pool] = (),
    drawer_soft_min: int = DEFAULT_DRAWER_SOFT_MIN,
    drawer_soft_max: int = DEFAULT_DRAWER_SOFT_MAX,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute recall, write-fidelity, and maintenance health signals (`agentkit memory stats`)."""
    cur_now = time.time() if now is None else now
    window_days = max(1, days)
    cutoff = cur_now - window_days * 86400.0

    allowed_pools = frozenset(p.value for p in pools)
    sel_rows = _iter_jsonl(state_dir / _SELECTOR_LOG_FILENAME)
    delivered_ts = _collect_selector_deliveries(sel_rows)
    reads_total = reads_sess = undelivered = 0
    for row in _iter_jsonl(state_dir / _TELEMETRY_FILENAME):
        if not _row_matches_pool(row, allowed_pools):
            continue
        ts, iid = parse_iso_epoch(row.get("ts")), row.get("id")
        if ts is None or ts < cutoff or not isinstance(iid, str) or not iid:
            continue
        reads_total += 1
        sid = row.get("session")
        if isinstance(sid, str) and sid:
            reads_sess += 1
            if _is_undelivered_read(delivered_ts, sid, iid, ts):
                undelivered += 1

    ovf_events = [
        (sid, iid, ts)
        for row in sel_rows
        if row.get("status") == "ok"
        and (ts := parse_iso_epoch(row.get("ts"))) is not None
        and ts >= cutoff
        and isinstance((sid := row.get("session")), str)
        and sid
        and isinstance((raw_ovf := row.get("overflow_ids")), list)
        for iid in raw_ovf
        if isinstance(iid, str) and iid and _item_matches_pool(iid, allowed_pools)
    ]
    ovf_never = sum(
        1
        for sid, iid, ts_ovf in ovf_events
        if not any(t > ts_ovf for t in delivered_ts.get((sid, iid), ()))
    )

    wl_pass = wl_warn = wl_force = 0
    warn_rule: Counter[str] = Counter()
    force_rule: Counter[str] = Counter()
    wl_errs: Counter[str] = Counter()
    for row in _iter_jsonl(state_dir / WRITE_LINT_LOG_FILENAME):
        if not _row_matches_pool(row, allowed_pools):
            continue
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None or ts < cutoff:
            continue
        outcome = row.get("outcome")
        rules = [r for r in (row.get("rules") or []) if isinstance(r, str) and r]
        if outcome == "pass":
            wl_pass += 1
        elif outcome == "warn":
            wl_warn += 1
            warn_rule.update(rules)
        elif outcome == "force":
            wl_force += 1
            force_rule.update(rules)
        elif outcome == "error":
            wl_errs[str(row.get("error_kind") or "unknown")] += 1

    buf_proc = redisc = flush_disc = retired = unv_logged = cmp_runs = 0
    for row in _iter_jsonl(state_dir / COMPACTOR_LOG_FILENAME):
        if not _row_matches_pool(row, allowed_pools):
            continue
        ts = parse_iso_epoch(row.get("ts"))
        if ts is None or ts < cutoff:
            continue
        cmp_runs += 1
        buf_proc += int(row.get("buffer_processed") or 0)
        redisc += int(row.get("rediscovery_merges") or 0)
        flush_disc += int(row.get("discarded_count") or 0)
        retired += int(row.get("deleted_count") or 0)
        unv_logged += int(row.get("unverified_conflicts") or 0)

    body_all, body_win, buf_ages, oldest, open_conflicts, pools_summary = (
        _scan_store_stats(
            synced,
            local,
            state_dir=state_dir,
            pools=pools,
            cutoff=cutoff,
            cur_now=cur_now,
            drawer_soft_min=drawer_soft_min,
            drawer_soft_max=drawer_soft_max,
        )
    )
    wl_by_rule = {
        r: {
            "warned": warn_rule[r],
            "forced": force_rule[r],
            "forced_to_warned_ratio": _ratio(force_rule[r], warn_rule[r]),
        }
        for r in sorted(set(warn_rule) | set(force_rule))
    }
    return {
        "window_days": window_days,
        "recall": {
            "reads_total": reads_total,
            "reads_with_session": reads_sess,
            "undelivered_reads": undelivered,
            "undelivered_read_miss_rate": _ratio(undelivered, reads_sess),
            "buffer_processed": buf_proc,
            "rediscovery_merges": redisc,
            "rediscovery_rate": _ratio(redisc, buf_proc),
            "overflowed_items": len(ovf_events),
            "overflow_never_delivered": ovf_never,
            "overflow_never_delivered_rate": _ratio(ovf_never, len(ovf_events)),
        },
        "fidelity": {
            "body_chars_window": _summarize_ints(body_win),
            "body_chars_all": _summarize_ints(body_all),
            "write_lint": {
                "passed": wl_pass,
                "warned": wl_warn,
                "forced": wl_force,
                "by_rule": wl_by_rule,
                "errors_by_kind": dict(sorted(wl_errs.items())),
            },
            "flush_discarded": flush_disc,
            "flush_discard_rate": _ratio(flush_disc, buf_proc),
        },
        "maintenance": {
            "compactor_runs": cmp_runs,
            "oldest_channel_checked_age_days": oldest[0],
            "oldest_channel": oldest[1],
            "oldest_channel_checked": oldest[2],
            "buffer_count": len(buf_ages),
            "buffer_p95_age_hours": _percentile(buf_ages, 95.0),
            "retired_count": retired,
            "open_conflicts": open_conflicts,
            "unverified_conflicts_logged": unv_logged,
            "review_needed_count": len(_iter_jsonl(state_dir / REVIEW_NEEDED_FILENAME)),
        },
        "pools": pools_summary,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def format_stats_text(stats: Mapping[str, Any]) -> str:
    """Format `compute_stats()` output as compact human-readable text."""
    rec, fid, mnt = stats["recall"], stats["fidelity"], stats["maintenance"]
    bw, ba, wl = fid["body_chars_window"], fid["body_chars_all"], fid["write_lint"]
    lines = [
        f"agentkit memory stats (last {stats['window_days']}d)",
        "",
        "Recall:",
        (
            f"  undelivered-read miss proxy: {_fmt_pct(rec['undelivered_read_miss_rate'])} "
            f"({rec['undelivered_reads']}/{rec['reads_with_session']} session reads; "
            f"{rec['reads_total']} total)"
        ),
        (
            f"  rediscovery rate: {_fmt_pct(rec['rediscovery_rate'])} "
            f"({rec['rediscovery_merges']}/{rec['buffer_processed']} buffer items)"
        ),
        (
            f"  overflow never delivered: {_fmt_pct(rec['overflow_never_delivered_rate'])} "
            f"({rec['overflow_never_delivered']}/{rec['overflowed_items']})"
        ),
        "",
        "Fidelity:",
        f"  body chars (window n={bw['count']}): p50={bw['p50']} p90={bw['p90']} max={bw['max']}",
        f"  body chars (all n={ba['count']}): p50={ba['p50']} p90={ba['p90']} max={ba['max']}",
        (
            f"  write-lint: pass={wl['passed']} warn={wl['warned']} force={wl['forced']} "
            f"errors={sum(wl['errors_by_kind'].values())}"
        ),
        (
            f"  flush discard rate: {_fmt_pct(fid['flush_discard_rate'])} "
            f"({fid['flush_discarded']}/{rec['buffer_processed']})"
        ),
        "",
        "Maintenance:",
        (
            f"  oldest channel checked: {mnt['oldest_channel_checked_age_days']}d "
            f"({mnt['oldest_channel']} @ {mnt['oldest_channel_checked']})"
            if mnt["oldest_channel"] is not None
            else "  oldest channel checked: n/a"
        ),
        f"  L0 buffer: count={mnt['buffer_count']} p95_age_h={mnt['buffer_p95_age_hours']}",
        (
            f"  retired={mnt['retired_count']} open_conflicts={mnt['open_conflicts']} "
            f"unverified_conflicts={mnt['unverified_conflicts_logged']} "
            f"review_needed={mnt['review_needed_count']}"
        ),
    ]
    for rule, info in wl["by_rule"].items():
        lines.append(
            f"  write-lint[{rule}]: forced/warned={_fmt_pct(info['forced_to_warned_ratio'])} "
            f"({info['forced']}/{info['warned']})"
        )
    for kind, cnt in wl["errors_by_kind"].items():
        lines.append(f"  write-lint error[{kind}]: {cnt}")
    for pname, pinfo in stats["pools"].items():
        lines.append(
            f"  pool[{pname}]: items={pinfo['items']} channels={pinfo['channels']} "
            f"buffer={pinfo['buffer']} conflicts={pinfo['open_conflicts']}"
        )
    return "\n".join(lines)


__all__ = [
    "compute_stats",
    "format_stats_text",
]
