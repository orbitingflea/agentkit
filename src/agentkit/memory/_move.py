"""Remove a fact from its memory item after a doc page holds it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentkit.memory import Pool, StoreLayout, ValidationError
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._ids import pool_for_item_id
from agentkit.memory._publish import PublishRequest, PublishResult, publish
from agentkit.memory._routing import load_routing


@dataclass(frozen=True, slots=True)
class KeptText:
    """What an item says after the moved fact is gone."""

    body: str
    summary: str
    keywords: str


def move_item_to_page(
    layout: StoreLayout,
    item_id: str,
    page: Path,
    *,
    keep: KeptText | None,
    state_dir: Path,
) -> PublishResult:
    """Delete `item_id`, or rewrite it to `keep`, because `page` now holds the fact."""
    if not page.is_file():
        raise ValidationError(f"doc page not found: {page}")
    page = page.resolve()
    if any(
        root is not None and page.is_relative_to(root.resolve())
        for root in (layout.synced, layout.local)
    ):
        raise ValidationError(f"doc page is inside a memory pool: {page}")
    pool = pool_for_item_id(item_id)
    pool_root = layout.pool_root(pool)
    if pool_root is None:
        raise ValidationError(f"{pool.value} pool is not configured")
    synced_root = layout.synced if pool is Pool.LOCAL else None
    routing = load_routing(layout.synced, layout.local, state_dir=state_dir)
    if any(
        item_id in (rec.id_a, rec.id_b, *rec.resolved_partner_ids)
        for rec in routing.conflicts
    ):
        raise ValidationError(
            f"{item_id} is in an unresolved conflict; move it after the Compactor resolves it"
        )
    snap = load_pool_snapshot(
        pool_root, pool, synced_root=synced_root, state_dir=state_dir
    )
    operation = (
        {"op": "delete_item", "id": item_id, "reason": "superseded"}
        if keep is None
        else {
            "op": "update_item",
            "id": item_id,
            "body": keep.body,
            "summary": keep.summary,
            "keywords": keep.keywords,
        }
    )
    plan = compile_compactor_operations(
        pool=pool,
        routing=snap.routing,
        items=snap.items,
        before_files=snap.before_files,
        operations=[operation],
        synced_items=snap.synced_items,
        host_tag="",
        state_dir=state_dir,
    )
    verb = "move" if keep is None else "move part of"
    # The synced pool is pushed, so its history must not name local paths.
    destination = str(page) if pool is Pool.LOCAL else "a doc page"
    return publish(
        PublishRequest(
            pool=pool,
            pool_root=pool_root,
            state_dir=state_dir,
            ops=plan.ops,
            read_deps=plan.read_deps,
            synced_read_deps=plan.synced_read_deps,
            synced_root=synced_root,
            commit_message=f"agentkit-memory: {verb} {item_id} to {destination}",
        )
    )


__all__ = ["KeptText", "move_item_to_page"]
