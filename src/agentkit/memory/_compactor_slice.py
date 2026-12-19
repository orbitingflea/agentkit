"""Full-input token-budget pagination for Compactor context slices (R6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agentkit._markdown import render
from agentkit.memory import CompactorConfig, Item, ValidationError
from agentkit.memory._conflicts import ConflictRecord
from agentkit.memory._ids import item_sort_key
from agentkit.memory._routing import Channel, channel_sort_key, is_channel_oversized
from agentkit.memory._selector_format import (
    _est_tokens,
    _pack_entries,
    available_input_tokens,
)

DEFAULT_COMPACTOR_MAX_INPUT_TOKENS: int = 120_000

_LABELS = "\n" + render("memory/slice#labels") + "\n"
_GLOBAL_LINES = "\n" + render("memory/slice#global_lines") + "\n"
_CONFLICTS = "\n" + render("memory/slice#conflicts") + "\n"
_SIGNALS = "\n" + render("memory/slice#signals") + "\n"
_ITEMS = "\n" + render("memory/slice#items") + "\n"
_EXTRA = "\n" + render("memory/slice#extra") + "\n"
_SECTION_HEADERS_OVERHEAD = sum(
    _est_tokens("\n" + heading)
    for heading in (_LABELS, _GLOBAL_LINES, _CONFLICTS, _SIGNALS, _ITEMS, _EXTRA)
)


@dataclass(frozen=True, slots=True)
class CompactorSlice:
    """One token-budget-bounded Compactor context page across all input sections."""

    is_final_page: bool
    item_ids: tuple[str, ...]
    cursor_item_id: str
    section_text: str
    aux_lines: tuple[
        tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]
    ] = ((), (), (), ())


def format_item_card(
    item: Item,
    *,
    channels: Sequence[str] = (),
    triage_channels: Sequence[str] = (),
) -> str:
    """Format one full atomic item card verbatim for Compactor inspection."""
    loc = f"channels={','.join(channels)}" if channels else "L0-buffer"
    if triage_channels:
        loc = f"{loc}; triage_suggested={','.join(triage_channels)}"
    src_lines = "\n".join(render("memory/slice#source", value=s) for s in item.sources)
    return render(
        "memory/slice#item",
        id=item.id,
        location=loc,
        as_of=item.as_of,
        recorded_at=item.recorded_at,
        keywords=item.keywords,
        summary=item.summary,
        sources=src_lines,
        body=item.body,
    )


def format_channel_label_line(ch: Channel, *, small_streak: int = 0) -> str:
    """Render one channel summary line for Compactor routing decisions."""
    streak_note = f", small_streak={small_streak}" if small_streak > 0 else ""
    return render(
        "memory/slice#label",
        slug=ch.slug,
        scan=ch.scan,
        count=len(ch.members),
        checked=ch.checked,
        streak=streak_note,
        label=ch.label,
    )


def format_conflict_line(rec: ConflictRecord) -> str:
    """Render one open conflict entry for Compactor inspection."""
    parts = [
        render(
            "memory/slice#conflict",
            first=rec.id_a,
            second=rec.id_b,
            status=rec.status,
            noted=rec.noted_at,
        )
    ]
    if rec.resolved_partner_ids and rec.id_b not in rec.resolved_partner_ids:
        parts.append(f"redirected_to={','.join(rec.resolved_partner_ids)}")
    if rec.status == "orphaned_synced_partner":
        parts.append(render("memory/slice#orphan"))
    if rec.partner_snapshot is not None:
        snap = rec.partner_snapshot
        parts.append(f"partner_snapshot=[{snap.id} as_of={snap.as_of}: {snap.summary}]")
    return " ".join(parts)


def _paginate_lines(
    entries: Sequence[tuple[str | None, str]], budget: int
) -> list[tuple[tuple[str, ...], frozenset[str]]]:
    if not entries:
        return [((), frozenset())]
    packed = _pack_entries(entries, max(1, budget))
    return packed if packed else [((), frozenset())]


def _render_section_block(
    *,
    header: str,
    label_lines: Sequence[str],
    global_lines: Sequence[str],
    conflict_lines: Sequence[str],
    signal_lines: Sequence[str],
    item_blocks: Sequence[str],
    extra_blocks: Sequence[str],
    page_num: int,
    total_pages: int,
) -> str:
    parts = [f"{header} (page {page_num}/{total_pages})"]
    if label_lines:
        parts.append(_LABELS + "\n".join(label_lines))
    if global_lines:
        parts.append(_GLOBAL_LINES + "\n".join(global_lines))
    if conflict_lines:
        parts.append(_CONFLICTS + "\n".join(conflict_lines))
    if signal_lines:
        parts.append(_SIGNALS + "\n".join(signal_lines))
    if item_blocks:
        parts.append(_ITEMS + "\n\n".join(item_blocks))
    if extra_blocks:
        parts.append(_EXTRA + "\n\n".join(extra_blocks))
    return "\n".join(parts)


def _aux_block_tokens(lines: Sequence[str], heading: str) -> int:
    if not lines:
        return 0
    return _est_tokens("\n" + heading + "\n".join(lines))


def paginate_compactor_slices(
    *,
    wake_header: str,
    guide_tokens: int,
    channel_labels: Sequence[str],
    global_lines: Sequence[str],
    conflict_lines: Sequence[str],
    signal_lines: Sequence[str],
    primary_items: Sequence[tuple[str, str]],
    extra_items: Sequence[tuple[str, str]] = (),
    cursor_item_id: str = "",
    page_offset: int = 0,
    max_input_tokens: int | None = None,
) -> list[CompactorSlice]:
    """Paginate ALL Compactor input sections strictly within `max_input_tokens` without cutting items."""
    effective_max = (
        max_input_tokens
        if max_input_tokens is not None
        else DEFAULT_COMPACTOR_MAX_INPUT_TOKENS
    )
    total_budget = available_input_tokens(effective_max)
    verify_headroom = (
        min(2048, total_budget // 8) if conflict_lines and total_budget >= 4096 else 0
    )
    max_section_tok = total_budget - guide_tokens - verify_headroom
    header_tok = _est_tokens(f"{wake_header} (page 9999/9999)") + 8
    base_framing = header_tok + _SECTION_HEADERS_OVERHEAD
    if max_section_tok <= base_framing:
        raise ValidationError(
            f"max_input_tokens={effective_max} (available={total_budget}) is too small "
            f"for compactor guide ({guide_tokens} tokens) and page framing ({base_framing} tokens)"
        )

    filtered_primary = [
        (iid, block)
        for iid, block in primary_items
        if not cursor_item_id or item_sort_key(iid) > item_sort_key(cursor_item_id)
    ]

    full_item_cap = (
        max_section_tok
        - header_tok
        - _est_tokens("\n" + _ITEMS)
        - _est_tokens("\n" + _EXTRA)
    )
    for iid, blk in (*filtered_primary, *extra_items):
        card_tok = _est_tokens("\n\n" + blk)
        if card_tok > full_item_cap:
            raise ValidationError(
                f"item {iid} ({card_tok} tokens) exceeds compactor page budget ({full_item_cap} tokens)"
            )

    avail_body = max_section_tok - base_framing
    first_card = (
        filtered_primary[0][1]
        if filtered_primary
        else (extra_items[0][1] if extra_items else "")
    )
    first_item_tok = _est_tokens("\n\n" + first_card) if first_card else 0
    active_aux = max(
        1,
        sum(
            bool(sec)
            for sec in (channel_labels, global_lines, conflict_lines, signal_lines)
        ),
    )
    if first_card and (avail_body - first_item_tok) >= active_aux * 16:
        aux_budget = min(max(4, avail_body // 2), avail_body - first_item_tok)
    else:
        aux_budget = max(4, avail_body // 2)
    per_aux = max(1, aux_budget // active_aux)
    label_pages = _paginate_lines([(ln, ln) for ln in channel_labels], per_aux)
    global_pages = _paginate_lines([(ln, ln) for ln in global_lines], per_aux)
    conflict_pages = _paginate_lines([(ln, ln) for ln in conflict_lines], per_aux)
    signal_pages = _paginate_lines([(ln, ln) for ln in signal_lines], per_aux)

    aux_page_count = max(
        len(label_pages),
        len(global_pages),
        len(conflict_pages),
        len(signal_pages),
    )

    prim_idx = 0
    extra_idx = 0
    raw_pages: list[
        tuple[
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[
                frozenset[str],
                frozenset[str],
                frozenset[str],
                frozenset[str],
            ],
        ]
    ] = []

    base_offset = max(0, page_offset)
    page_idx = 0
    while (
        page_idx < aux_page_count
        or prim_idx < len(filtered_primary)
        or extra_idx < len(extra_items)
        or not raw_pages
    ):
        lbls, lbl_keys = (
            label_pages[page_idx] if page_idx < len(label_pages) else ((), frozenset())
        )
        glbs, glb_keys = (
            global_pages[page_idx]
            if page_idx < len(global_pages)
            else ((), frozenset())
        )
        cnfs, cnf_keys = (
            conflict_pages[page_idx]
            if page_idx < len(conflict_pages)
            else ((), frozenset())
        )
        sigs, sig_keys = (
            signal_pages[page_idx]
            if page_idx < len(signal_pages)
            else ((), frozenset())
        )

        used_tok = (
            header_tok
            + _aux_block_tokens(lbls, _LABELS)
            + _aux_block_tokens(glbs, _GLOBAL_LINES)
            + _aux_block_tokens(cnfs, _CONFLICTS)
            + _aux_block_tokens(sigs, _SIGNALS)
        )
        rem = max_section_tok - used_tok

        it_blocks: list[str] = []
        it_ids: list[str] = []
        ex_blocks: list[str] = []
        ex_ids: list[str] = []

        if prim_idx < len(filtered_primary):
            hdr_p = _est_tokens("\n" + _ITEMS)
            p_rem = rem - hdr_p
            if extra_idx < len(extra_items) and p_rem > 0:
                extra_reserve = min(
                    p_rem // 3,
                    _est_tokens("\n" + _EXTRA)
                    + _est_tokens("\n\n" + extra_items[extra_idx][1]),
                )
                p_budget = max(0, p_rem - extra_reserve)
            else:
                p_budget = max(0, p_rem)
            p_used = 0
            while prim_idx < len(filtered_primary):
                iid, blk = filtered_primary[prim_idx]
                cost = _est_tokens(("\n\n" if it_blocks else "") + blk)
                if p_used + cost > p_budget:
                    if not it_blocks and p_used + cost <= p_rem:
                        pass
                    else:
                        break
                it_blocks.append(blk)
                it_ids.append(iid)
                p_used += cost
                prim_idx += 1
            if it_blocks:
                rem -= hdr_p + p_used

        if extra_idx < len(extra_items):
            hdr_e = _est_tokens("\n" + _EXTRA)
            e_budget = max(0, rem - hdr_e)
            e_used = 0
            while extra_idx < len(extra_items):
                iid, blk = extra_items[extra_idx]
                cost = _est_tokens(("\n\n" if ex_blocks else "") + blk)
                if e_used + cost > e_budget:
                    break
                ex_blocks.append(blk)
                ex_ids.append(iid)
                e_used += cost
                extra_idx += 1

        raw_pages.append(
            (
                lbls,
                glbs,
                cnfs,
                sigs,
                tuple(it_blocks),
                tuple(it_ids),
                tuple(ex_blocks),
                tuple(ex_ids),
                (lbl_keys, glb_keys, cnf_keys, sig_keys),
            )
        )
        page_idx += 1

    page_count = base_offset + len(raw_pages)
    slices: list[CompactorSlice] = []
    last_cursor = cursor_item_id
    for idx, (
        p_lbls,
        p_glbs,
        p_cnfs,
        p_sigs,
        p_blocks,
        p_ids,
        e_blocks,
        e_ids,
        aux_keys,
    ) in enumerate(raw_pages):
        ordered_primary_ids = tuple(sorted(p_ids, key=item_sort_key))
        ordered_all_ids = tuple(sorted(set(p_ids) | set(e_ids), key=item_sort_key))
        if ordered_primary_ids:
            last_cursor = ordered_primary_ids[-1]
        section_text = _render_section_block(
            header=wake_header,
            label_lines=p_lbls,
            global_lines=p_glbs,
            conflict_lines=p_cnfs,
            signal_lines=p_sigs,
            item_blocks=p_blocks,
            extra_blocks=e_blocks,
            page_num=base_offset + idx + 1,
            total_pages=page_count,
        )
        slices.append(
            CompactorSlice(
                is_final_page=(idx + 1 == len(raw_pages)),
                item_ids=ordered_all_ids,
                cursor_item_id=last_cursor,
                section_text=section_text,
                aux_lines=(
                    tuple(sorted(aux_keys[0])),
                    tuple(sorted(aux_keys[1])),
                    tuple(sorted(aux_keys[2])),
                    tuple(sorted(aux_keys[3])),
                ),
            )
        )
    return slices


def build_channel_signal_lines(
    *,
    slug: str,
    member_count: int,
    policy: CompactorConfig,
    small_streak: int,
    miss_count_14d: int,
    zero_read_ids: Sequence[str],
    rediscovery_ids: Sequence[str],
    telemetry_span_days: int = 0,
) -> list[str]:
    """Build deterministic code-computed maintenance signal lines for one channel."""
    span_note = (
        render("memory/slice#span", telemetry_span_days=telemetry_span_days)
        if telemetry_span_days >= 14
        else render("memory/slice#short_span", telemetry_span_days=telemetry_span_days)
    )
    lines = [
        (
            render(
                "memory/slice#target",
                slug=slug,
                count=member_count,
                minimum=policy.drawer_soft_min,
                maximum=policy.drawer_soft_max,
            )
        ),
        render("memory/slice#misses", count=miss_count_14d),
        span_note,
    ]
    if small_streak > 0:
        lines.append(
            render(
                "memory/slice#small",
                streak=small_streak,
                minimum=policy.drawer_soft_min,
            )
        )
    if is_channel_oversized(member_count, policy.drawer_soft_max):
        lines.append(
            render(
                "memory/slice#large", count=member_count, maximum=policy.drawer_soft_max
            )
        )
    if zero_read_ids:
        lines.append(
            render(
                "memory/slice#unread",
                count=len(zero_read_ids),
                items=", ".join(zero_read_ids),
            )
        )
    if rediscovery_ids:
        lines.append(
            render(
                "memory/slice#rediscovered",
                count=len(rediscovery_ids),
                items=", ".join(rediscovery_ids),
            )
        )
    return lines


def build_channel_label_lines(
    channels: Mapping[str, Channel],
    small_streaks: Mapping[str, int] = {},
) -> list[str]:
    """Return sorted channel label lines across one pool."""
    return [
        format_channel_label_line(ch, small_streak=small_streaks.get(ch.slug, 0))
        for _, ch in sorted(channels.items(), key=lambda kv: channel_sort_key(kv[0]))
    ]
