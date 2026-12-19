"""Dry-run rebuild metrics, channel distribution, and 30-item random side-by-side sample."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import (
    DEFAULT_DRAWER_SOFT_MAX,
    DEFAULT_DRAWER_SOFT_MIN,
    Item,
    LintReport,
    Pool,
    ValidationError,
    lint_store,
    load_pool_items,
    load_routing,
    parse_source_ref,
    resolve_redirect,
)
from agentkit.memory._locks import atomic_write_bytes, atomic_write_json
from agentkit.memory._routing import (
    channel_sort_key,
    is_channel_oversized,
    is_channel_undersized,
)
from agentkit.memory._stats import _percentile
from agentkit.memory._yaml import utc_now_rfc3339
from tools.rebuild_v3 import (
    DEFAULT_REPORT_SEED,
    DEFAULT_SAMPLE_SIZE,
    LegacyItem,
    rebuild_state_dir,
)
from tools.rebuild_v3.consolidate import (
    CONSOLIDATE_CHECKPOINT_FILENAME,
    load_consolidate_checkpoint,
)
from tools.rebuild_v3.decompose import DECOMPOSE_CHECKPOINT_FILENAME
from tools.rebuild_v3.decompose_state import load_checkpoint

BandStatus = Literal["always", "below_band", "in_band", "above_band"]


@dataclass(frozen=True, slots=True)
class LengthQuantiles:
    """Body character-length quantiles for before/after rebuild comparison."""

    count: int
    min: int
    p10: float
    p50: float
    p90: float
    p95: float
    max: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "count": self.count,
            "min": self.min,
            "p10": self.p10,
            "p50": self.p50,
            "p90": self.p90,
            "p95": self.p95,
            "max": self.max,
        }


@dataclass(frozen=True, slots=True)
class ChannelSizeRow:
    """One channel's post-rebuild member count and soft-band status."""

    slug: str
    scan: str
    synced_count: int
    local_count: int
    total: int
    status: BandStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "scan": self.scan,
            "synced_count": self.synced_count,
            "local_count": self.local_count,
            "total": self.total,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SamplePair:
    """One side-by-side legacy-vs-v3 item comparison for Human Checkpoint 2."""

    legacy_id: str
    pool: str
    old_body_len: int
    old_summary: str
    old_body_excerpt: str
    action: str
    drop_reason: str
    new_items: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "legacy_id": self.legacy_id,
            "pool": self.pool,
            "old_body_len": self.old_body_len,
            "old_summary": self.old_summary,
            "old_body_excerpt": self.old_body_excerpt,
            "action": self.action,
            "drop_reason": self.drop_reason,
            "new_items": list(self.new_items),
        }


@dataclass(frozen=True, slots=True)
class DryRunReport:
    """Complete dry-run rebuild verification report for Human Checkpoint 2."""

    generated_at: str
    seed: int
    sample_size: int
    legacy_counts: Mapping[str, int]
    v3_counts: Mapping[str, int]
    dispositions_summary: Mapping[str, int]
    drop_reasons: Mapping[str, int]
    missing_dispositions: tuple[str, ...]
    before_lengths: LengthQuantiles
    after_lengths: LengthQuantiles
    anchored_sources: int
    legacy_sources: int
    verified_as_of_items: int
    buffer_count: int
    channels: tuple[ChannelSizeRow, ...]
    lint_report: LintReport
    samples: tuple[SamplePair, ...]
    unresolved_dispositions: tuple[str, ...] = ()
    ref_overflow_items: tuple[str, ...] = ()
    refs_rewritten: bool = True
    has_in_flight_batch: bool = False

    @property
    def ready_for_cutover(self) -> bool:
        return (
            self.lint_report.ok
            and self.refs_rewritten
            and not self.has_in_flight_batch
            and not self.missing_dispositions
            and not self.unresolved_dispositions
            and not self.ref_overflow_items
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "seed": self.seed,
            "sample_size": self.sample_size,
            "ready_for_cutover": self.ready_for_cutover,
            "refs_rewritten": self.refs_rewritten,
            "has_in_flight_batch": self.has_in_flight_batch,
            "legacy_counts": dict(self.legacy_counts),
            "v3_counts": dict(self.v3_counts),
            "dispositions_summary": dict(self.dispositions_summary),
            "drop_reasons": dict(self.drop_reasons),
            "missing_dispositions": list(self.missing_dispositions),
            "unresolved_dispositions": list(self.unresolved_dispositions),
            "ref_overflow_items": list(self.ref_overflow_items),
            "before_lengths": self.before_lengths.to_dict(),
            "after_lengths": self.after_lengths.to_dict(),
            "anchored_sources": self.anchored_sources,
            "legacy_sources": self.legacy_sources,
            "verified_as_of_items": self.verified_as_of_items,
            "buffer_count": self.buffer_count,
            "channels": [row.to_dict() for row in self.channels],
            "lint_ok": self.lint_report.ok,
            "lint_issues": [
                {"file": i.file, "message": i.message} for i in self.lint_report.issues
            ],
            "samples": [s.to_dict() for s in self.samples],
        }


def compute_length_quantiles(lengths: Sequence[int]) -> LengthQuantiles:
    """Compute body length quantiles using the shared linear-interpolation formula."""
    if not lengths:
        return LengthQuantiles(
            count=0, min=0, p10=0.0, p50=0.0, p90=0.0, p95=0.0, max=0
        )
    ordered = sorted(lengths)
    floats = [float(x) for x in ordered]
    return LengthQuantiles(
        count=len(ordered),
        min=ordered[0],
        p10=_percentile(floats, 10.0) or 0.0,
        p50=_percentile(floats, 50.0) or 0.0,
        p90=_percentile(floats, 90.0) or 0.0,
        p95=_percentile(floats, 95.0) or 0.0,
        max=ordered[-1],
    )


def _load_decompose_state(
    work_dir: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, str],
    tuple[str, ...],
    frozenset[str],
    bool,
    bool,
]:
    data = load_checkpoint(
        work_dir / DECOMPOSE_CHECKPOINT_FILENAME, require_exists=True
    )
    dispositions = {
        k: v
        for k, v in data["dispositions"].items()
        if isinstance(k, str) and isinstance(v, dict)
    }
    raw_hashes = data.get("legacy_hashes")
    legacy_hashes = (
        {
            k: v
            for k, v in raw_hashes.items()
            if isinstance(k, str) and isinstance(v, str)
        }
        if isinstance(raw_hashes, dict)
        else {}
    )
    raw_ovf = data.get("ref_overflow_items", [])
    overflows = (
        tuple(str(x) for x in raw_ovf if isinstance(x, str))
        if isinstance(raw_ovf, list)
        else ()
    )
    refs_rewritten = data.get("refs_rewritten") is True
    has_in_flight = data.get("in_flight_batch") is not None
    _, deleted_ids = load_consolidate_checkpoint(
        work_dir / CONSOLIDATE_CHECKPOINT_FILENAME
    )
    return (
        dispositions,
        legacy_hashes,
        overflows,
        frozenset(deleted_ids),
        refs_rewritten,
        has_in_flight,
    )


def _single_id_resolves(
    iid: str,
    v3_by_id: Mapping[str, Item],
    redirects: Mapping[str, Any],
    deleted_ids: frozenset[str],
) -> bool:
    if iid in v3_by_id:
        return True
    if iid in redirects:
        try:
            targets = resolve_redirect(iid, redirects)
        except ValidationError:
            return False
        return bool(targets) and all(
            tid in v3_by_id or (tid in deleted_ids and tid not in redirects)
            for tid in targets
        )
    return iid in deleted_ids


def _disposition_resolves(
    initial_ids: Sequence[str],
    v3_by_id: Mapping[str, Item],
    redirects: Mapping[str, Any],
    deleted_ids: frozenset[str],
) -> bool:
    return bool(initial_ids) and all(
        _single_id_resolves(iid, v3_by_id, redirects, deleted_ids)
        for iid in initial_ids
    )


def _resolve_final_v3_ids(
    initial_ids: Sequence[str],
    v3_by_id: Mapping[str, Item],
    redirects: Mapping[str, Any],
) -> list[str]:
    final: list[str] = []
    for iid in initial_ids:
        if iid in v3_by_id:
            if iid not in final:
                final.append(iid)
            continue
        if iid in redirects:
            try:
                targets = resolve_redirect(iid, redirects)
            except ValidationError:
                continue
            for tid in targets:
                if tid in v3_by_id and tid not in final:
                    final.append(tid)
    return final


def generate_dry_run_report(
    *,
    legacy_items: Sequence[LegacyItem],
    staging_synced: Path | None,
    staging_local: Path | None,
    work_dir: Path,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_REPORT_SEED,
) -> DryRunReport:
    """Generate before/after metrics, lint check, and seeded 30-item side-by-side sample."""
    state_dir = rebuild_state_dir(work_dir)
    (
        dispositions,
        legacy_hashes,
        ref_overflow_items,
        compactor_deleted,
        refs_rewritten,
        has_in_flight_batch,
    ) = _load_decompose_state(work_dir)
    lint_report = lint_store(
        staging_synced,
        staging_local,
        state_dir=state_dir,
        allow_legacy_sources=True,
    )
    routing = load_routing(staging_synced, staging_local, state_dir=state_dir)

    v3_items: list[Item] = []
    if staging_synced is not None:
        v3_items.extend(load_pool_items(staging_synced, Pool.SYNCED))
    if staging_local is not None:
        v3_items.extend(load_pool_items(staging_local, Pool.LOCAL))
    v3_by_id = {item.id: item for item in v3_items}

    legacy_counts = {
        "synced": sum(1 for i in legacy_items if i.pool is Pool.SYNCED),
        "local": sum(1 for i in legacy_items if i.pool is Pool.LOCAL),
        "total": len(legacy_items),
    }
    v3_counts = {
        "synced": sum(1 for i in v3_items if i.pool is Pool.SYNCED),
        "local": sum(1 for i in v3_items if i.pool is Pool.LOCAL),
        "total": len(v3_items),
    }

    action_counts: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    missing: list[str] = []
    unresolved: list[str] = []
    for item in legacy_items:
        disp = (
            dispositions.get(item.id)
            if legacy_hashes.get(item.id) == item.sha256
            else None
        )
        if disp is None:
            missing.append(item.id)
            continue
        act = str(disp.get("action", "unknown"))
        action_counts[act] += 1
        if act == "dropped":
            reason = str(disp.get("drop_reason", "")).strip() or "unspecified"
            drop_reasons[reason] += 1
        elif act in {"migrated", "split"}:
            raw_ids = disp.get("new_ids", [])
            init_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else []
            if not _disposition_resolves(
                init_ids, v3_by_id, routing.redirects, compactor_deleted
            ):
                unresolved.append(item.id)

    anchored_cnt = 0
    legacy_src_cnt = 0
    verified_as_of_cnt = 0
    for item in v3_items:
        if item.as_of != "unknown":
            verified_as_of_cnt += 1
        for src in item.sources:
            try:
                parsed = parse_source_ref(src)
                if parsed.is_legacy:
                    legacy_src_cnt += 1
                else:
                    anchored_cnt += 1
            except ValidationError:
                legacy_src_cnt += 1

    channel_rows: list[ChannelSizeRow] = []
    for slug in sorted(routing.channels.keys(), key=channel_sort_key):
        ch = routing.channels[slug]
        total = len(ch.all_members)
        if is_channel_oversized(total, DEFAULT_DRAWER_SOFT_MAX):
            status: BandStatus = "above_band"
        elif is_channel_undersized(slug, total, DEFAULT_DRAWER_SOFT_MIN):
            status = "below_band"
        elif ch.scan == "always":
            status = "always"
        else:
            status = "in_band"
        channel_rows.append(
            ChannelSizeRow(
                slug=slug,
                scan=ch.scan,
                synced_count=len(ch.synced_members),
                local_count=len(ch.local_members),
                total=total,
                status=status,
            )
        )

    rng = random.Random(seed)
    k = min(max(0, sample_size), len(legacy_items))
    picked = rng.sample(list(legacy_items), k) if k > 0 else []
    samples: list[SamplePair] = []
    for legacy in picked:
        disp = (
            dispositions.get(legacy.id, {})
            if legacy_hashes.get(legacy.id) == legacy.sha256
            else {}
        )
        action = str(disp.get("action", "missing"))
        drop_reason = str(disp.get("drop_reason", ""))
        raw_new_ids = disp.get("new_ids", [])
        initial_ids = (
            [str(x) for x in raw_new_ids] if isinstance(raw_new_ids, list) else []
        )
        final_ids = _resolve_final_v3_ids(initial_ids, v3_by_id, routing.redirects)
        rendered_new: list[dict[str, Any]] = []
        for nid in final_ids:
            v3_item = v3_by_id[nid]
            rendered_new.append(
                {
                    "id": v3_item.id,
                    "channels": list(routing.item_channels.get(v3_item.id, ())),
                    "as_of": v3_item.as_of,
                    "body_len": len(v3_item.body),
                    "summary": v3_item.summary,
                    "sources": list(v3_item.sources),
                    "body": v3_item.body,
                }
            )
        excerpt = legacy.body[:280] + ("..." if len(legacy.body) > 280 else "")
        samples.append(
            SamplePair(
                legacy_id=legacy.id,
                pool=legacy.pool.value,
                old_body_len=len(legacy.body),
                old_summary=legacy.summary,
                old_body_excerpt=excerpt,
                action=action,
                drop_reason=drop_reason,
                new_items=tuple(rendered_new),
            )
        )

    return DryRunReport(
        generated_at=utc_now_rfc3339(),
        seed=seed,
        sample_size=len(samples),
        legacy_counts=legacy_counts,
        v3_counts=v3_counts,
        dispositions_summary=dict(action_counts),
        drop_reasons=dict(drop_reasons),
        missing_dispositions=tuple(sorted(missing)),
        before_lengths=compute_length_quantiles([len(i.body) for i in legacy_items]),
        after_lengths=compute_length_quantiles([len(i.body) for i in v3_items]),
        anchored_sources=anchored_cnt,
        legacy_sources=legacy_src_cnt,
        verified_as_of_items=verified_as_of_cnt,
        buffer_count=len(routing.buffer_ids),
        channels=tuple(channel_rows),
        lint_report=lint_report,
        samples=tuple(samples),
        unresolved_dispositions=tuple(sorted(unresolved)),
        ref_overflow_items=ref_overflow_items,
        refs_rewritten=refs_rewritten,
        has_in_flight_batch=has_in_flight_batch,
    )


def format_report_markdown(report: DryRunReport) -> str:
    """Format Human Checkpoint 2 dry-run report as Markdown."""
    bl = report.before_lengths
    al = report.after_lengths
    lines = [
        "# v2-to-v3 Dry-Run Rebuild Report (Human Checkpoint 2)",
        "",
        f"- Generated at: `{report.generated_at}`",
        f"- Ready for cutover: `{'yes' if report.ready_for_cutover else 'no'}`",
        f"- Refs rewritten: `{'yes' if report.refs_rewritten else 'no'}`",
        f"- In-flight batch: `{'yes' if report.has_in_flight_batch else 'no'}`",
        f"- Lint issues: `{len(report.lint_report.issues)}`",
        f"- Missing dispositions: `{len(report.missing_dispositions)}`",
        f"- Unresolved dispositions: `{len(report.unresolved_dispositions)}`",
        f"- Ref overflow items: `{len(report.ref_overflow_items)}`",
        "",
        "## Counts & Dispositions",
        (
            f"- Legacy items: total={report.legacy_counts.get('total', 0)} "
            f"(synced={report.legacy_counts.get('synced', 0)}, "
            f"local={report.legacy_counts.get('local', 0)})"
        ),
        (
            f"- v3 items: total={report.v3_counts.get('total', 0)} "
            f"(synced={report.v3_counts.get('synced', 0)}, "
            f"local={report.v3_counts.get('local', 0)}, buffer={report.buffer_count})"
        ),
        f"- Dispositions: `{dict(report.dispositions_summary)}`",
        (
            f"- Sources: anchored={report.anchored_sources}, "
            f"legacy={report.legacy_sources}, verified_as_of={report.verified_as_of_items}"
        ),
        "",
        "## Body Length Quantiles (chars)",
        (
            f"- Before (v2): count={bl.count}, min={bl.min}, p10={bl.p10}, "
            f"p50={bl.p50}, p90={bl.p90}, p95={bl.p95}, max={bl.max}"
        ),
        (
            f"- After (v3): count={al.count}, min={al.min}, p10={al.p10}, "
            f"p50={al.p50}, p90={al.p90}, p95={al.p95}, max={al.max}"
        ),
        "",
        "## Channels",
    ]
    for row in report.channels:
        lines.append(
            f"- `{row.slug}` ({row.scan}): total={row.total} "
            f"(synced={row.synced_count}, local={row.local_count}) [{row.status}]"
        )
    lines.extend(
        [
            "",
            f"## Random Side-by-Side Sample ({report.sample_size} items, seed={report.seed})",
        ]
    )
    for idx, sample in enumerate(report.samples, start=1):
        lines.append(
            f"### {idx}. `{sample.legacy_id}` ({sample.pool}, {sample.old_body_len} chars) -> `{sample.action}`"
        )
        lines.append(f"- Old summary: {sample.old_summary}")
        lines.append(f"- Old excerpt: {sample.old_body_excerpt}")
        if sample.action == "dropped":
            lines.append(f"- Drop reason: {sample.drop_reason}")
        else:
            for item_d in sample.new_items:
                chs = ", ".join(item_d["channels"])
                lines.append(
                    f"- New `{item_d['id']}` ({item_d['body_len']} chars, channels=[{chs}], "
                    f"as_of={item_d['as_of']}): {item_d['summary']}"
                )
    return "\n".join(lines) + "\n"


def save_report(
    report: DryRunReport,
    *,
    json_path: Path | None = None,
    md_path: Path | None = None,
) -> None:
    """Atomically write the dry-run report to JSON and/or Markdown files."""
    if json_path is not None:
        atomic_write_json(json_path, report.to_dict())
    if md_path is not None:
        atomic_write_bytes(
            md_path,
            format_report_markdown(report).encode("utf-8"),
            mode=0o644,
        )


__all__ = [
    "BandStatus",
    "ChannelSizeRow",
    "DryRunReport",
    "LengthQuantiles",
    "SamplePair",
    "compute_length_quantiles",
    "format_report_markdown",
    "generate_dry_run_report",
    "save_report",
]
