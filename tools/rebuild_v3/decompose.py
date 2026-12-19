"""Checkpointed batch decomposition and staged v3 pool emission."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import (
    AgentKitMemoryError,
    HostConfig,
    LintReport,
    Pool,
    RunnerFn,
    SeatProfile,
    ValidationError,
)
from agentkit.memory._ids import mint_item_id
from agentkit.memory._lint import lint_store
from agentkit.memory._locks import (
    atomic_write_bytes,
    atomic_write_json,
    ensure_safe_dir,
)
from agentkit.memory._runners import _parse_json_reply
from agentkit.memory._store import format_item, pool_items_dir, pool_tmp_dir
from agentkit.memory._yaml import utc_now_rfc3339
from tools.rebuild_v3 import (
    DEFAULT_BATCH_SIZE,
    ChannelTaxonomy,
    LegacyItem,
    rebuild_state_dir,
    run_model_prompt,
    select_strong_seat,
)
from tools.rebuild_v3.decompose_state import (
    init_staging_pools,
    load_checkpoint,
    recover_in_flight_batch,
    taxonomy_digest,
    update_channel_members,
    validate_resume_state,
)
from tools.rebuild_v3.decompose_validate import (
    ParsedDisposition,
    rewrite_cross_references,
    validate_batch_response,
)
from tools.rebuild_v3.prompts import build_decompose_batch_prompt
from tools.rebuild_v3.taxonomy import validate_taxonomy
from tools.rebuild_v3.v2_reader import anchor_legacy_source

DECOMPOSE_CHECKPOINT_FILENAME = "decompose-checkpoint.json"
_MAX_BATCH_RETRIES = 2


@dataclass(frozen=True, slots=True)
class DecomposeResult:
    """Summary of a checkpointed v2-to-v3 decomposition run."""

    total_legacy: int
    processed_legacy: int
    migrated_legacy: int
    split_legacy: int
    dropped_legacy: int
    emitted_items: int
    refs_rewritten: int
    dangling_refs: tuple[str, ...]
    ref_overflow_items: tuple[str, ...]
    lint_report: LintReport


def _run_batch_model(
    *,
    batch_idx: int,
    batch: Sequence[LegacyItem],
    taxonomy: ChannelTaxonomy,
    allowed_slugs: frozenset[str],
    seat: SeatProfile,
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None,
) -> list[ParsedDisposition]:
    """Run model prompt and validation retries for one batch."""
    retry_errors: list[str] = []
    for attempt in range(_MAX_BATCH_RETRIES + 1):
        prompt = build_decompose_batch_prompt(
            batch, taxonomy, retry_errors=retry_errors
        )
        res = run_model_prompt(
            prompt,
            seat=seat,
            config=config,
            runner_override=runner_override,
            call_id=f"rebuild-v3-decompose-b{batch_idx}-a{attempt}",
        )
        if res.error_kind is not None or res.reply is None:
            raise AgentKitMemoryError(
                f"decomposition runner failed on batch {batch_idx} "
                f"({res.error_kind}): {res.error_message}"
            )
        parsed, parse_err = _parse_json_reply(
            res.reply,
            expected=dict,
            invalid_prefix="decomposition model returned invalid JSON",
            wrong_type_msg="decomposition model must return a JSON object",
        )
        if parsed is None:
            retry_errors = [parse_err]
            continue
        disps, errs = validate_batch_response(parsed, batch, allowed_slugs)
        if not errs:
            return disps
        retry_errors = errs
    raise ValidationError(
        f"decomposition batch {batch_idx} failed validation after "
        f"{_MAX_BATCH_RETRIES + 1} attempt(s): {'; '.join(retry_errors)}"
    )


def run_checkpointed_decomposition(
    *,
    items: Sequence[LegacyItem],
    taxonomy: ChannelTaxonomy,
    staging_synced: Path | None,
    staging_local: Path | None,
    work_dir: Path,
    config: HostConfig,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = 1,
    runner_override: Mapping[str, RunnerFn] | None = None,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
    checked_date: str | None = None,
) -> DecomposeResult:
    """Run crash-safe resumable batch decomposition of legacy v2 items into staged v3 pool(s)."""
    if batch_size < 1:
        raise ValidationError("batch_size must be >= 1")
    if isinstance(workers, bool) or workers < 1:
        raise ValidationError("workers must be >= 1")
    validate_taxonomy(taxonomy)

    pool_roots: dict[Pool, Path | None] = {
        Pool.SYNCED: staging_synced,
        Pool.LOCAL: staging_local,
    }
    for item in items:
        if pool_roots.get(item.pool) is None:
            raise ValidationError(
                f"staging directory not configured for pool {item.pool.value}"
            )

    ensure_safe_dir(work_dir)
    state_dir = rebuild_state_dir(work_dir)
    ensure_safe_dir(state_dir)

    today = (
        checked_date
        if checked_date is not None
        else datetime.datetime.now(datetime.UTC).date().isoformat()
    )
    init_staging_pools(staging_synced, staging_local, taxonomy, today)

    ckpt_path = work_dir / DECOMPOSE_CHECKPOINT_FILENAME
    ckpt = load_checkpoint(ckpt_path)
    recover_in_flight_batch(ckpt, ckpt_path, pool_roots)

    tax_sha = taxonomy_digest(taxonomy)
    dispositions_map: dict[str, dict[str, Any]] = {
        k: v
        for k, v in ckpt.get("dispositions", {}).items()
        if isinstance(k, str) and isinstance(v, dict)
    }
    legacy_hashes: dict[str, str] = {
        k: str(v) for k, v in ckpt.get("legacy_hashes", {}).items()
    }

    validate_resume_state(
        ckpt=ckpt,
        items=items,
        taxonomy_sha=tax_sha,
        dispositions=dispositions_map,
        pool_roots=pool_roots,
    )
    ckpt["taxonomy_sha256"] = tax_sha

    allowed_slugs = frozenset(ch.slug for ch in taxonomy.channels)
    seat = select_strong_seat(config)
    pending_items = [item for item in items if item.id not in dispositions_map]

    existing_ids_by_pool: dict[Pool, set[str]] = {}
    for pool, root in pool_roots.items():
        if root is not None:
            existing_ids_by_pool[pool] = {
                p.stem for p in pool_items_dir(root, pool).glob("*.md")
            }

    def _commit_batch(
        batch: Sequence[LegacyItem], validated: Sequence[ParsedDisposition]
    ) -> None:
        by_id = {item.id: item for item in batch}
        staged_writes: list[tuple[Pool, str, bytes]] = []
        channel_additions: dict[Pool, dict[str, list[str]]] = {
            Pool.SYNCED: {},
            Pool.LOCAL: {},
        }
        batch_disps: dict[str, dict[str, Any]] = {}
        in_flight_ids: dict[str, list[str]] = {
            Pool.SYNCED.value: [],
            Pool.LOCAL.value: [],
        }

        for disp in validated:
            legacy = by_id[disp.legacy_id]
            if disp.action == "dropped":
                batch_disps[legacy.id] = {
                    "legacy_id": legacy.id,
                    "pool": legacy.pool.value,
                    "action": "dropped",
                    "new_ids": [],
                    "channels": [],
                    "drop_reason": disp.drop_reason,
                }
                continue

            minted_ids: list[str] = []
            assigned_channels: list[str] = []

            for atom in disp.atoms:
                raw_sources = atom.raw_sources if atom.raw_sources else legacy.sources
                anchored_sources: list[str] = []
                verified_dates: list[str] = []
                for raw_src in raw_sources:
                    v3_src, verified_date, _ = anchor_legacy_source(
                        raw_src,
                        pool=legacy.pool,
                        transcript_roots=transcript_roots,
                        repo_root=repo_root,
                    )
                    if v3_src not in anchored_sources:
                        anchored_sources.append(v3_src)
                    if verified_date is not None:
                        verified_dates.append(verified_date)
                as_of = max(verified_dates) if verified_dates else "unknown"
                recorded_at = legacy.git_recorded_at or utc_now_rfc3339()
                new_id = mint_item_id(
                    legacy.pool,
                    host_tag=config.host.tag,
                    state_dir=state_dir,
                    existing_ids=existing_ids_by_pool[legacy.pool],
                )
                existing_ids_by_pool[legacy.pool].add(new_id)
                rendered = format_item(
                    new_id,
                    atom.keywords,
                    atom.summary,
                    anchored_sources,
                    atom.body,
                    as_of=as_of,
                    recorded_at=recorded_at,
                )
                staged_writes.append((legacy.pool, new_id, rendered.encode("utf-8")))
                in_flight_ids[legacy.pool.value].append(new_id)
                minted_ids.append(new_id)
                for slug in atom.channels:
                    channel_additions[legacy.pool].setdefault(slug, []).append(new_id)
                    if slug not in assigned_channels:
                        assigned_channels.append(slug)

            batch_disps[legacy.id] = {
                "legacy_id": legacy.id,
                "pool": legacy.pool.value,
                "action": disp.action,
                "new_ids": minted_ids,
                "channels": assigned_channels,
                "drop_reason": "",
            }

        if staged_writes:
            ckpt["in_flight_batch"] = {"items": in_flight_ids}
            atomic_write_json(ckpt_path, ckpt)

        for pool, new_id, payload_bytes in staged_writes:
            target_root = pool_roots[pool]
            assert target_root is not None
            atomic_write_bytes(
                pool_items_dir(target_root, pool) / f"{new_id}.md",
                payload_bytes,
                tmp_dir=pool_tmp_dir(target_root, pool),
                mode=0o644,
                create_only=True,
            )

        for pool, root in pool_roots.items():
            if root is not None and channel_additions[pool]:
                update_channel_members(root, pool, channel_additions[pool])

        for lid, rec in batch_disps.items():
            legacy_hashes[lid] = by_id[lid].sha256
            dispositions_map[lid] = rec

        ckpt.update(
            {
                "legacy_hashes": legacy_hashes,
                "in_flight_batch": None,
                "dispositions": dispositions_map,
                "refs_rewritten": False,
            }
        )
        atomic_write_json(ckpt_path, ckpt)

    batches = [
        (start // batch_size, pending_items[start : start + batch_size])
        for start in range(0, len(pending_items), batch_size)
    ]

    if workers == 1 or len(batches) <= 1:
        for batch_idx, batch in batches:
            validated = _run_batch_model(
                batch_idx=batch_idx,
                batch=batch,
                taxonomy=taxonomy,
                allowed_slugs=allowed_slugs,
                seat=seat,
                config=config,
                runner_override=runner_override,
            )
            _commit_batch(batch, validated)
    else:
        max_workers = min(workers, len(batches))
        batch_iter = iter(batches)
        in_flight: dict[
            Future[list[ParsedDisposition]], tuple[int, list[LegacyItem]]
        ] = {}
        first_error: Exception | None = None

        with ThreadPoolExecutor(max_workers=max_workers) as executor:

            def _refill() -> None:
                while first_error is None and len(in_flight) < max_workers:
                    nxt = next(batch_iter, None)
                    if nxt is None:
                        break
                    b_idx, b_items = nxt
                    fut = executor.submit(
                        _run_batch_model,
                        batch_idx=b_idx,
                        batch=b_items,
                        taxonomy=taxonomy,
                        allowed_slugs=allowed_slugs,
                        seat=seat,
                        config=config,
                        runner_override=runner_override,
                    )
                    in_flight[fut] = (b_idx, b_items)

            _refill()
            while in_flight:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in sorted(done, key=lambda f: in_flight[f][0]):
                    _, b_items = in_flight.pop(fut)
                    exc = fut.exception()
                    if exc is not None:
                        if not isinstance(exc, Exception):
                            raise exc
                        if first_error is None:
                            first_error = exc
                        continue
                    _commit_batch(b_items, fut.result())
                _refill()

        if first_error is not None:
            raise first_error

    old_to_new: dict[str, list[str]] = {
        lid: [str(x) for x in raw] if isinstance(raw, list) else []
        for lid, d in dispositions_map.items()
        for raw in (d.get("new_ids", ()),)
    }

    if not ckpt.get("refs_rewritten", False):
        rw_count, dangling, overflowed = rewrite_cross_references(
            staging_synced=staging_synced,
            staging_local=staging_local,
            old_to_new=old_to_new,
        )
        ckpt["refs_rewritten"] = True
        ckpt["refs_rewritten_count"] = rw_count
        ckpt["dangling_refs"] = list(dangling)
        ckpt["ref_overflow_items"] = list(overflowed)
        atomic_write_json(ckpt_path, ckpt)
    else:
        rw_count = int(ckpt.get("refs_rewritten_count", 0))
        dangling = tuple(ckpt.get("dangling_refs", ()))
        overflowed = tuple(ckpt.get("ref_overflow_items", ()))

    lint_report = lint_store(
        staging_synced,
        staging_local,
        state_dir=state_dir,
        allow_legacy_sources=True,
    )
    migrated_n = sum(
        1 for d in dispositions_map.values() if d.get("action") == "migrated"
    )
    split_n = sum(1 for d in dispositions_map.values() if d.get("action") == "split")
    dropped_n = sum(
        1 for d in dispositions_map.values() if d.get("action") == "dropped"
    )
    emitted_n = sum(len(v) for v in old_to_new.values())

    return DecomposeResult(
        total_legacy=len(items),
        processed_legacy=len(dispositions_map),
        migrated_legacy=migrated_n,
        split_legacy=split_n,
        dropped_legacy=dropped_n,
        emitted_items=emitted_n,
        refs_rewritten=rw_count,
        dangling_refs=dangling,
        ref_overflow_items=overflowed,
        lint_report=lint_report,
    )


__all__ = [
    "DECOMPOSE_CHECKPOINT_FILENAME",
    "DecomposeResult",
    "run_checkpointed_decomposition",
]
