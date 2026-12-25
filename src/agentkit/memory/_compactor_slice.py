"""Full-input token-budget pagination for Compactor context slices (R6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from agentkit._markdown import render
from agentkit.memory import CompactorConfig, Item, ValidationError
from agentkit.memory._conflicts import ConflictRecord
from agentkit.memory._routing import Channel, channel_sort_key, is_channel_oversized
from agentkit.memory._selector_format import (
    _est_tokens,
    _pack_entries,
    available_input_tokens,
)
from agentkit.memory._stats_signals import ChannelSignal

DEFAULT_COMPACTOR_MAX_INPUT_TOKENS: int = 120_000


SECTIONS = ("labels", "global_lines", "conflicts", "signals")
_HEADINGS = {
    name: "\n" + render(f"memory/slice#{name}") + "\n" for name in (*SECTIONS, "items")
}
_FRAMING_TOKENS = sum(_est_tokens("\n" + heading) for heading in _HEADINGS.values())


@dataclass(frozen=True, slots=True)
class CompactorSlice:
    """One token-budget-bounded Compactor context page across all input sections."""

    is_final_page: bool
    item_ids: tuple[str, ...]
    section_text: str
    shown_lines: frozenset[str] = frozenset()


def format_item_card(
    item: Item,
    *,
    channels: Sequence[str] = (),
) -> str:
    """Format one full atomic item card verbatim for Compactor inspection."""
    loc = f"channels={','.join(channels)}" if channels else "L0-buffer"
    src_lines = "\n".join(render("memory/slice#source", value=s) for s in item.sources)
    return render(
        "memory/slice#item",
        id=item.id,
        location=loc,
        as_of=item.as_of,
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


def next_slice(
    *,
    wake_header: str,
    guide_tokens: int,
    sections: Mapping[str, Sequence[str]],
    cards: Sequence[tuple[str, str]],
    shown: AbstractSet[str] = frozenset(),
    page_number: int = 1,
    max_input_tokens: int | None = None,
) -> CompactorSlice:
    """Fill one page with section lines not in `shown`, then with whole item cards."""
    limit = (
        DEFAULT_COMPACTOR_MAX_INPUT_TOKENS
        if max_input_tokens is None
        else max_input_tokens
    )
    available = available_input_tokens(limit)
    rest = {
        name: lines
        for name in SECTIONS
        if (lines := [ln for ln in sections.get(name, ()) if ln not in shown])
    }
    budget = available - guide_tokens
    if "conflicts" in rest and available >= 4096:
        budget -= min(2048, available // 8)  # Leave room for source checks.
    header_tok = _est_tokens(f"{wake_header} (page 9999, more pages follow)") + 8
    body = budget - header_tok - _FRAMING_TOKENS
    if body <= 0:
        raise ValidationError(
            f"max_input_tokens={limit} (available={available}) is too small for "
            f"the compactor guide ({guide_tokens} tokens) and page framing"
        )
    items_tok = _est_tokens("\n" + _HEADINGS["items"])
    card_cap = budget - header_tok - items_tok
    for iid, card in cards:
        if (cost := _est_tokens("\n\n" + card)) > card_cap:
            raise ValidationError(
                f"item {iid} ({cost} tokens) exceeds compactor page budget ({card_cap} tokens)"
            )

    section_count = max(1, len(rest))
    aux_budget = max(4, body // 2)
    if cards:
        beside_card = body - _est_tokens("\n\n" + cards[0][1])
        if beside_card >= section_count * 16:
            aux_budget = min(aux_budget, beside_card)
    left = budget - header_tok
    is_final = True
    blocks: list[str] = []
    shown_lines: set[str] = set()
    for name, lines in rest.items():
        pages = _pack_entries(
            [(ln, ln) for ln in lines], max(1, aux_budget // section_count)
        )
        if not pages:
            continue
        fitted, keys = pages[0]
        block = _HEADINGS[name] + "\n".join(fitted)
        blocks.append(block)
        shown_lines |= keys
        left -= _est_tokens("\n" + block)
        is_final = is_final and len(pages) == 1

    left -= items_tok
    page_cards: list[tuple[str, str]] = []
    for iid, card in cards:
        left -= _est_tokens(("\n\n" if page_cards else "") + card)
        if left < 0:
            is_final = False
            break
        page_cards.append((iid, card))
    if page_cards:
        blocks.append(_HEADINGS["items"] + "\n\n".join(card for _, card in page_cards))
    position = "last page" if is_final else "more pages follow"
    return CompactorSlice(
        is_final_page=is_final,
        item_ids=tuple(iid for iid, _ in page_cards),
        section_text="\n".join(
            [f"{wake_header} (page {page_number}, {position})", *blocks]
        ),
        shown_lines=frozenset(shown_lines),
    )


def build_channel_signal_lines(
    signal: ChannelSignal,
    *,
    member_count: int,
    policy: CompactorConfig,
    small_streak: int,
) -> list[str]:
    """Build deterministic code-computed maintenance signal lines for one channel."""
    span = signal.telemetry_span_days
    span_note = render(
        "memory/slice#span" if span >= 14 else "memory/slice#short_span",
        telemetry_span_days=span,
    )
    lines = [
        (
            render(
                "memory/slice#target",
                slug=signal.slug,
                count=member_count,
                minimum=policy.drawer_soft_min,
                maximum=policy.drawer_soft_max,
            )
        ),
        render("memory/slice#misses", count=signal.miss_count_14d),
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
    if signal.zero_read_ids:
        lines.append(
            render(
                "memory/slice#unread",
                count=len(signal.zero_read_ids),
                items=", ".join(signal.zero_read_ids),
            )
        )
    if signal.rediscovery_ids:
        lines.append(
            render(
                "memory/slice#rediscovered",
                count=len(signal.rediscovery_ids),
                items=", ".join(signal.rediscovery_ids),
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
