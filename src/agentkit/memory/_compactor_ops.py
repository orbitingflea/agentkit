"""Parse Compactor JSON replies and dispatch maintenance operations onto `OpState`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import Item, Pool, ValidationError
from agentkit.memory._compactor_plan import (
    CompiledCompactorPlan,
    MutableChannel,
    OpState,
    merge_sources,
    opt_str_list,
    req_str,
)
from agentkit.memory._conflicts import RedirectEntry, canonical_conflict_pair
from agentkit.memory._ids import item_sort_key, mint_item_id, validate_channel_slug
from agentkit.memory._routing import ChannelScan, PoolRouting
from agentkit.memory._source import parse_source_ref
from agentkit.memory._store import item_rel_path

DELETE_ITEM_REASONS: frozenset[str] = frozenset(
    {"obsolete", "progress_log", "superseded", "no_longer_useful"}
)


def validate_triage_reply(parsed: dict[str, Any]) -> str | None:
    """Validate buffer triage reply structure, channel slugs, and discard reasons."""
    for key, kind, desc in (
        ("operations", list, "a JSON list"),
        ("channel_assignments", Mapping, "a JSON object"),
        ("new_channels", list, "a JSON list"),
        ("discard_ids", list, "a JSON list"),
        ("discard_reasons", Mapping, "a JSON object"),
    ):
        val = parsed.get(key)
        if val is not None and not isinstance(val, kind):
            return f"{key} must be {desc}"
    if not any(
        parsed.get(k) is not None
        for k in ("operations", "channel_assignments", "discard_ids", "new_channels")
    ):
        return (
            "triage reply must include `channel_assignments`, `discard_ids`, "
            "`new_channels`, or `operations`"
        )
    for nc in parsed.get("new_channels") or ():
        if not isinstance(nc, Mapping):
            return "new_channels entries must be JSON objects"
        raw_slug = nc.get("slug")
        if not isinstance(raw_slug, str) or not raw_slug.strip():
            return "new_channels entry must include a non-empty string slug"
        slug = raw_slug.strip()
        if slug == "cold":
            return "new_channels: `cold` archive drawer is forbidden"
        try:
            validate_channel_slug(slug)
        except ValidationError as exc:
            return f"new_channels: {exc}"
    reason_map: Mapping[str, Any] = parsed.get("discard_reasons") or {}
    allowed = ", ".join(sorted(DELETE_ITEM_REASONS))
    for entry in parsed.get("discard_ids") or ():
        if isinstance(entry, str):
            did = entry.strip()
            if did in reason_map:
                raw_r = reason_map[did]
                if (
                    not isinstance(raw_r, str)
                    or raw_r.strip() not in DELETE_ITEM_REASONS
                ):
                    return f"discard_reasons[{did!r}] must be one of: {allowed}"
        elif isinstance(entry, Mapping):
            raw_id = entry.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                return "discard_ids object must include a non-empty string id"
            did = raw_id.strip()
            raw_r = entry.get("reason")
            if raw_r is None and did in reason_map:
                raw_r = reason_map[did]
            if not isinstance(raw_r, str) or raw_r.strip() not in DELETE_ITEM_REASONS:
                return f"discard_ids[{did!r}].reason must be one of: {allowed}"
        else:
            return "discard_ids entries must be item IDs or {id, reason} objects"
    return None


def parse_triage_discard(
    entry: Any,
    buf_set: set[str],
    reason_map: Mapping[str, Any],
) -> tuple[str, str] | None:
    """Parse a buffer triage `discard_ids` string or `{id, reason}` object."""
    if isinstance(entry, str):
        did = entry.strip()
        if did not in buf_set:
            return None
        raw_r = reason_map.get(did)
        if raw_r is None:
            return did, "progress_log"
        if not isinstance(raw_r, str) or not raw_r.strip():
            raise ValidationError(
                f"discard_reasons[{did!r}] must be a non-empty string"
            )
        return did, raw_r.strip()
    if isinstance(entry, Mapping):
        raw_id = entry.get("id")
        if not isinstance(raw_id, str) or raw_id.strip() not in buf_set:
            return None
        did = raw_id.strip()
        raw_r = entry.get("reason")
        if raw_r is None:
            raw_r = reason_map.get(did)
        if not isinstance(raw_r, str) or not raw_r.strip():
            raise ValidationError(
                f"discard_ids[{did!r}].reason must be a non-empty string"
            )
        return did, raw_r.strip()
    return None


def _validate_no_new_legacy_sources(
    new_sources: Sequence[str],
    inherited_sources: Sequence[str],
    op_name: str,
) -> None:
    allowed_legacy = {
        s.strip() for s in inherited_sources if s.strip().startswith("legacy:")
    }
    for src in new_sources:
        ref = parse_source_ref(src)
        if ref.is_legacy and src.strip() not in allowed_legacy:
            raise ValidationError(
                f"{op_name}: H1 cannot introduce new legacy source {src!r}"
            )


def _opt_str(obj: Mapping[str, Any], key: str, default: str, op: str) -> str:
    val = obj.get(key)
    if val is None:
        return default
    if not isinstance(val, str):
        raise ValidationError(f"{op}: {key!r} must be a string")
    return val.strip() or default


def _apply_merge(st: OpState, raw_op: Mapping[str, Any]) -> None:
    src_ids = opt_str_list(raw_op, "source_ids", "merge")
    target_id = req_str(raw_op, "target_id", "merge")
    if not src_ids or target_id in src_ids:
        raise ValidationError("merge: invalid source_ids/target_id")
    target = st.owned(target_id)
    src_items = [st.owned(sid) for sid in src_ids]
    inherited_srcs = (*target.sources, *(s for it in src_items for s in it.sources))
    extra_srcs = opt_str_list(raw_op, "sources", "merge")
    _validate_no_new_legacy_sources(extra_srcs, inherited_srcs, "merge")
    srcs = merge_sources(
        [
            target.sources,
            *(s.sources for s in src_items),
            extra_srcs,
        ]
    )
    dated = [
        c for c in (target.as_of, *(s.as_of for s in src_items)) if c and c != "unknown"
    ]
    as_of = _opt_str(raw_op, "as_of", max(dated) if dated else "unknown", "merge")
    st.write_item(
        target_id,
        _opt_str(raw_op, "keywords", target.keywords, "merge"),
        _opt_str(raw_op, "summary", target.summary, "merge"),
        srcs,
        _opt_str(raw_op, "body", target.body, "merge"),
        as_of,
    )
    is_redisc = bool(raw_op.get("rediscovery", False))
    is_contra = bool(raw_op.get("contradiction", False))
    for sid in src_ids:
        src_chs = [s for s, ch in st.channels.items() if sid in ch.members]
        pair = canonical_conflict_pair(sid, target_id)
        if is_contra or pair in st.conflicts:
            st.add_resolved(sid, target_id)
            if pair in st.conflicts:
                del st.conflicts[pair]
                st.conflicts_resolved += 1
        st.remove_item(sid, reason=f"merged:{target_id}")
        if st.ch_count(target_id) == 0 and src_chs:
            for slug in sorted(src_chs)[:2]:
                st.channels[slug].members.add(target_id)
        if sid not in st.existing_redir_olds:
            st.redirects.append(
                RedirectEntry(old_id=sid, new_ids=(target_id,), date=st.today)
            )
            st.existing_redir_olds.add(sid)
        st.merged_pairs.append((sid, target_id, is_redisc))


def _apply_split(st: OpState, raw_op: Mapping[str, Any]) -> None:
    source_id = req_str(raw_op, "source_id", "split_item")
    src = st.owned(source_id)
    raw_new = raw_op.get("new_items")
    if not isinstance(raw_new, list) or len(raw_new) < 2:
        raise ValidationError("split_item: new_items must list >= 2 cards")
    inherited = sorted(s for s, ch in st.channels.items() if source_id in ch.members)
    minted: list[str] = []
    for entry in raw_new:
        if not isinstance(entry, Mapping):
            raise ValidationError("split_item: each new_items entry must be object")
        nid = mint_item_id(
            st.pool,
            host_tag=st.host_tag,
            state_dir=st.state_dir,
            now_epoch=st.now_epoch,
            existing_ids=st.all_seen_ids,
        )
        st.all_seen_ids.add(nid)
        minted.append(nid)
        st.created_ids.append(nid)
        supplied_srcs = opt_str_list(entry, "sources", "split_item")
        _validate_no_new_legacy_sources(supplied_srcs, src.sources, "split_item")
        srcs = tuple(supplied_srcs) or src.sources
        st.write_item(
            nid,
            req_str(entry, "keywords", "split_item"),
            req_str(entry, "summary", "split_item"),
            srcs,
            req_str(entry, "body", "split_item"),
            _opt_str(entry, "as_of", src.as_of, "split_item"),
        )
        target_chs = opt_str_list(entry, "channels", "split_item") or inherited
        if len(target_chs) > 2:
            raise ValidationError(f"split_item: {nid} cannot belong to > 2 channels")
        for slug in target_chs:
            if slug not in st.channels:
                raise ValidationError(f"split_item: unknown channel {slug!r}")
            st.channels[slug].members.add(nid)
    st.remove_item(source_id, reason=f"split:{','.join(minted)}")
    if source_id not in st.existing_redir_olds:
        st.redirects.append(
            RedirectEntry(old_id=source_id, new_ids=tuple(minted), date=st.today)
        )
        st.existing_redir_olds.add(source_id)


def _apply_op(st: OpState, raw_op: Mapping[str, Any]) -> None:
    op = req_str(raw_op, "op", "operation")
    if op == "file":
        iid = req_str(raw_op, "id", op)
        st.owned(iid)
        slugs = opt_str_list(raw_op, "channels", op)
        if not 1 <= len(slugs) <= 2:
            raise ValidationError(f"file: {iid} must be assigned to 1..2 channels")
        for s in slugs:
            if s not in st.channels:
                raise ValidationError(f"file: unknown channel {s!r}")
        for s, ch in st.channels.items():
            if s in slugs:
                ch.members.add(iid)
            else:
                ch.members.discard(iid)
        if iid in st.initial_buffer and iid not in st.filed_ids:
            st.filed_ids.append(iid)
    elif op == "update_item":
        iid = req_str(raw_op, "id", op)
        cur = st.owned(iid)
        supplied_srcs = opt_str_list(raw_op, "sources", op)
        _validate_no_new_legacy_sources(supplied_srcs, cur.sources, op)
        srcs = tuple(supplied_srcs) or cur.sources
        st.write_item(
            iid,
            _opt_str(raw_op, "keywords", cur.keywords, op),
            _opt_str(raw_op, "summary", cur.summary, op),
            srcs,
            _opt_str(raw_op, "body", cur.body, op),
            _opt_str(raw_op, "as_of", cur.as_of, op),
        )
    elif op == "merge":
        _apply_merge(st, raw_op)
    elif op == "split_item":
        _apply_split(st, raw_op)
    elif op == "delete_item":
        iid = req_str(raw_op, "id", op)
        reason = req_str(raw_op, "reason", op)
        if reason not in DELETE_ITEM_REASONS:
            raise ValidationError(
                f"delete_item: invalid reason {reason!r} "
                f"(expected one of {', '.join(sorted(DELETE_ITEM_REASONS))})"
            )
        st.owned(iid)
        st.remove_item(iid, reason=reason)
        if iid in st.initial_buffer and iid not in st.discarded_buffer:
            st.discarded_buffer.append(iid)
    elif op == "create_channel":
        slug = validate_channel_slug(req_str(raw_op, "slug", op))
        if slug == "cold":
            raise ValidationError("create_channel: 'cold' archive drawer is forbidden")
        if slug in st.channels:
            raise ValidationError(f"create_channel: {slug!r} already exists")
        label = req_str(raw_op, "label", op)
        scan: ChannelScan = (
            "always" if str(raw_op.get("scan") or "matched") == "always" else "matched"
        )
        members = opt_str_list(raw_op, "members", op)
        for mid in members:
            st.owned(mid)
        st.channels[slug] = MutableChannel(slug, label, scan, st.today, set(members))
    elif op == "update_channel":
        slug = validate_channel_slug(req_str(raw_op, "slug", op))
        ch = st.channels.get(slug)
        if ch is None:
            raise ValidationError(f"update_channel: unknown channel {slug!r}")
        if raw_op.get("label") is not None:
            ch.label = req_str(raw_op, "label", op)
        if raw_op.get("members") is not None:
            members = opt_str_list(raw_op, "members", op)
            for mid in members:
                st.owned(mid)
            ch.members = set(members)
    elif op == "delete_channel":
        slug = validate_channel_slug(req_str(raw_op, "slug", op))
        if slug == "global":
            raise ValidationError("delete_channel: cannot delete 'global'")
        ch = st.channels.pop(slug, None)
        if ch is None:
            raise ValidationError(f"delete_channel: unknown channel {slug!r}")
        target_raw = raw_op.get("merge_into")
        if isinstance(target_raw, str) and target_raw.strip():
            tslug = validate_channel_slug(target_raw.strip())
            tch = st.channels.get(tslug)
            if tch is None:
                raise ValidationError(f"delete_channel: unknown merge_into {tslug!r}")
            for mid in sorted(ch.members, key=item_sort_key):
                if mid in st.live_items and st.ch_count(mid) < 2:
                    st.track_read(item_rel_path(mid))
                    tch.members.add(mid)
        st.channels_deleted.append(slug)
    elif op == "record_conflict":
        st.apply_record_conflict(raw_op)
    elif op == "resolve_conflict":
        st.apply_resolve_conflict(raw_op)
    else:
        raise ValidationError(f"unsupported compactor operation: {op!r}")


def compile_compactor_operations(
    *,
    pool: Pool,
    routing: PoolRouting,
    items: Mapping[str, Item],
    before_files: Mapping[str, bytes],
    operations: Sequence[Any],
    declared_resolved_pairs: Sequence[Any] = (),
    synced_items: Mapping[str, Item] = {},
    host_tag: str,
    state_dir: Path,
    mark_checked_channel: str | None = None,
    now_epoch: float | None = None,
) -> CompiledCompactorPlan:
    """Compile validated Compactor operations into `FileOp`s and CAS preconditions."""
    st = OpState(
        pool=pool,
        routing=routing,
        items=items,
        before_files=before_files,
        synced_items=synced_items,
        host_tag=host_tag,
        state_dir=state_dir,
        now_epoch=now_epoch,
    )
    for raw_pair in declared_resolved_pairs:
        if (
            not isinstance(raw_pair, (list, tuple))
            or len(raw_pair) != 2
            or not all(isinstance(x, str) for x in raw_pair)
        ):
            raise ValidationError("resolved_pairs entries must be [id_a, id_b] pairs")
        st.add_resolved(raw_pair[0].strip(), raw_pair[1].strip())
    for raw_op in operations:
        if not isinstance(raw_op, Mapping):
            raise ValidationError("each operation must be a JSON object")
        _apply_op(st, raw_op)
    return st.finalize(mark_checked_channel)


__all__ = [
    "DELETE_ITEM_REASONS",
    "compile_compactor_operations",
    "parse_triage_discard",
    "validate_triage_reply",
]
