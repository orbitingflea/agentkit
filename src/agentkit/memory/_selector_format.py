"""Selector prompt formatting and token-budget pagination."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit._markdown import render

if TYPE_CHECKING:
    from agentkit.memory._routing import MergedChannel

_DEFAULT_MAX_INPUT_TOKENS = 75_000
_MAX_PROMPTS_CHARS = 4000
_BAD_PROMPT_RE = re.compile(r"[\x00\ud800-\udfff]")


def _est_tokens(text: str) -> int:
    from agentkit.agent._limits import estimate_text_tokens

    return estimate_text_tokens(_BAD_PROMPT_RE.sub("\ufffd", text))


@dataclass(frozen=True, slots=True)
class PageSpec:
    """One paginated selector request with the exact item IDs and channel slugs on it."""

    key: str
    system_prompt: str
    user_prompt: str
    item_ids: frozenset[str] = frozenset()
    channel_slugs: frozenset[str] = frozenset()


def available_input_tokens(
    max_input_tokens: int | None,
    *,
    prompt_budget: int | None = None,
) -> int:
    """Compute available prompt input token budget after launcher/framing overhead."""
    if prompt_budget is not None:
        return max(0, prompt_budget)
    from agentkit.agent._limits import CLI_OVERHEAD_TOKENS

    total = max_input_tokens or _DEFAULT_MAX_INPUT_TOKENS
    return total - min(CLI_OVERHEAD_TOKENS + 2, total // 5)


BULLET = render("memory/selector#bullet", text="")


def format_catalog_line(
    item_id: str,
    as_of: str,
    keywords: str,
    summary: str,
    *,
    is_buffer: bool = False,
    prefix: str = BULLET,
) -> str:
    """Render one canonical v3 catalog/delivery item line."""
    date_tag = f"new {as_of}" if is_buffer else as_of
    return render(
        "memory/selector#catalog",
        prefix=prefix,
        id=item_id,
        date=date_tag,
        keywords=keywords,
        summary=summary,
    )


def format_turn_context(
    cwd: str,
    repo: str,
    prompts_text: str,
    delta_text: str,
) -> str:
    """Format stateless turn context with zero `already_injected` list."""
    sections = [
        render("memory/selector#workspace", cwd=cwd or "(unknown)"),
        render("memory/selector#repository", repo=repo or "(none)"),
    ]
    if prompts_text:
        sections.append("\n" + render("memory/selector#requests", text=prompts_text))
    if delta_text:
        sections.append("\n" + render("memory/selector#activity", text=delta_text))
    return "\n".join(sections)


def _truncate_to_tokens(
    text: str, max_tokens: int, *, keep_tail: bool = False, prefix: str = ""
) -> str:
    if _est_tokens(prefix + text) <= max_tokens:
        return text
    marker = "..."
    if _est_tokens(prefix + marker) > max_tokens:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = marker + text[-mid:] if keep_tail else text[:mid] + marker
        if _est_tokens(prefix + cand) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return marker
    return (marker + text[-lo:]) if keep_tail else (text[:lo] + marker)


def _pack_entries(
    entries: Sequence[tuple[str | None, str]],
    budget_tokens: int,
    *,
    require_id: bool = False,
) -> list[tuple[tuple[str, ...], frozenset[str]]]:
    pages: list[tuple[tuple[str, ...], frozenset[str]]] = []
    cur_lines: list[str] = []
    cur_ids: set[str] = set()
    cur_tok = 0
    for item_id, raw_line in entries:
        line = _truncate_to_tokens(raw_line, budget_tokens, prefix="\n")
        if not line:
            continue
        if require_id and item_id is not None and item_id not in line:
            continue
        tok = _est_tokens("\n" + line)
        if cur_lines and cur_tok + tok > budget_tokens:
            pages.append((tuple(cur_lines), frozenset(cur_ids)))
            cur_lines = []
            cur_ids = set()
            cur_tok = 0
        cur_lines.append(line)
        if item_id is not None:
            cur_ids.add(item_id)
        cur_tok += tok
    if cur_lines:
        pages.append((tuple(cur_lines), frozenset(cur_ids)))
    return pages


def _scan_prompt(turn_context: str, reply_format: str) -> str:
    """Mark the session as quoted material, so that the model does not answer its requests."""
    if not turn_context:
        return reply_format
    session = render("memory/selector#scan_session", text=turn_context)
    return f"{session}\n\n{reply_format}"


def paginate_root_requests(
    matched_channels: Sequence[MergedChannel],
    buffer_items: Sequence[tuple[str, str]],
    turn_context: str,
    *,
    max_input_tokens: int | None = None,
    prompt_budget: int | None = None,
) -> list[PageSpec]:
    """Build token-budget-paginated Wave 0 `root` `PageSpec` requests."""
    if not matched_channels and not buffer_items:
        return []
    from agentkit.memory._selector_parse import RANKED_CHANNELS

    has_channels = bool(matched_channels)
    root_system_header = (
        render(
            "memory/selector#root",
            count=min(RANKED_CHANNELS, len(matched_channels)),
        )
        if has_channels
        else render("memory/selector#root_empty")
    )
    budget = available_input_tokens(max_input_tokens, prompt_budget=prompt_budget)
    picks_reply_format = render("memory/selector#reply")
    reply_format = (
        render("memory/selector#router_reply") if has_channels else picks_reply_format
    )
    buf_hdr = "\n\n" + render("memory/selector#buffer") + "\n"
    none_tok = _est_tokens("\n(none on this page)")
    static_tok = (
        _est_tokens(root_system_header)
        + _est_tokens(_scan_prompt("\n", reply_format))
        + _est_tokens(buf_hdr)
        + none_tok
        + 4
    )
    if static_tok >= budget:
        return []
    avail = budget - static_tok
    min_catalog = min(64, max(1, avail // 2))
    ctx_text = _truncate_to_tokens(turn_context, avail - min_catalog, keep_tail=True)
    user_base = _scan_prompt(ctx_text, reply_format)
    user_picks_only = (
        _scan_prompt(ctx_text, picks_reply_format) if has_channels else user_base
    )
    remaining = (
        budget
        - _est_tokens(root_system_header)
        - _est_tokens(user_base)
        - _est_tokens(buf_hdr)
        - none_tok
        - 2
    )
    if remaining <= 0:
        return []

    label_entries: list[tuple[str | None, str]] = [
        (ch.slug, render("memory/selector#label", slug=ch.slug, label=ch.label))
        for ch in sorted(matched_channels, key=lambda c: c.slug)
    ]
    buf_entries: list[tuple[str | None, str]] = [(iid, ln) for iid, ln in buffer_items]
    total_label_tok = sum(_est_tokens("\n" + ln) for _, ln in label_entries)
    total_buf_tok = sum(_est_tokens("\n" + ln) for _, ln in buf_entries)

    page_pairs: list[
        tuple[tuple[str, ...], frozenset[str], tuple[str, ...], frozenset[str]]
    ] = []
    if total_label_tok + total_buf_tok <= remaining:
        page_pairs.append(
            (
                tuple(ln for _, ln in label_entries),
                frozenset(ch.slug for ch in matched_channels),
                tuple(ln for _, ln in buf_entries),
                frozenset(iid for iid, _ in buffer_items),
            )
        )
    elif label_entries and buf_entries and remaining < 64:
        for bufs, bids in _pack_entries(buf_entries, remaining):
            page_pairs.append(((), frozenset(), bufs, bids))
        for lbls, slugs in _pack_entries(label_entries, remaining):
            page_pairs.append((lbls, slugs, (), frozenset()))
    else:
        label_budget = (
            (remaining // 2) if (label_entries and buf_entries) else remaining
        )
        label_pages = (
            _pack_entries(label_entries, label_budget)
            if label_entries
            else [((), frozenset())]
        )
        max_label_tok = max(
            (sum(_est_tokens("\n" + ln) for ln in page) for page, _ in label_pages),
            default=0,
        )
        buf_budget = max(1, remaining - max_label_tok)
        buf_pages = (
            _pack_entries(buf_entries, buf_budget)
            if buf_entries
            else [((), frozenset())]
        )
        page_count = max(len(label_pages), len(buf_pages))
        for idx in range(page_count):
            lbls, slugs = (
                label_pages[idx] if idx < len(label_pages) else ((), frozenset())
            )
            bufs, bids = buf_pages[idx] if idx < len(buf_pages) else ((), frozenset())
            page_pairs.append((lbls, slugs, bufs, bids))

    out: list[PageSpec] = []
    total_pages = len(page_pairs)
    for idx, (lbls, slugs, bufs, bids) in enumerate(page_pairs):
        if lbls:
            count = min(RANKED_CHANNELS, len(lbls))
            sys_lines = [render("memory/selector#root", count=count), *lbls]
            user_prompt = user_base
        else:
            sys_lines = [render("memory/selector#root_empty"), "(none on this page)"]
            user_prompt = user_picks_only
        sys_prompt = "\n".join(sys_lines)
        if bufs:
            sys_prompt += buf_hdr + "\n".join(bufs)
        key = "root" if total_pages == 1 else f"root#{idx + 1}"
        out.append(PageSpec(key, sys_prompt, user_prompt, bids, slugs))
    return out


def paginate_channel_requests(
    slug: str,
    channel_items: Sequence[tuple[str, str]],
    turn_context: str,
    *,
    key_prefix: str,
    max_input_tokens: int | None = None,
    prompt_budget: int | None = None,
) -> list[PageSpec]:
    """Build token-budget-paginated `PageSpec` requests for one channel."""
    if not channel_items:
        return []
    budget = available_input_tokens(max_input_tokens, prompt_budget=prompt_budget)
    header = render("memory/selector#channel", slug=slug)
    reply_format = render("memory/selector#reply")
    static_tok = _est_tokens(header) + _est_tokens(_scan_prompt("\n", reply_format)) + 4
    if static_tok >= budget:
        return []
    avail = budget - static_tok
    min_catalog = min(64, max(1, avail // 2))
    ctx_text = _truncate_to_tokens(turn_context, avail - min_catalog, keep_tail=True)
    user_prompt = _scan_prompt(ctx_text, reply_format)
    remaining = budget - _est_tokens(header) - _est_tokens(user_prompt) - 2
    if remaining <= 0:
        return []
    entries: list[tuple[str | None, str]] = [(iid, ln) for iid, ln in channel_items]
    pages = _pack_entries(entries, remaining)
    out: list[PageSpec] = []
    for idx, (page_lines, page_ids) in enumerate(pages, start=1):
        sys_prompt = header + "\n" + "\n".join(page_lines)
        key = key_prefix if len(pages) == 1 else f"{key_prefix}#{idx}"
        out.append(PageSpec(key, sys_prompt, user_prompt, page_ids))
    return out


def event_prompts(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the text of each `PromptSubmit` event."""
    parts: list[str] = []
    for ev in events:
        if ev.get("event") != "PromptSubmit":
            continue
        raw = ev.get("prompt")
        if isinstance(raw, str) and raw.strip():
            parts.append(raw.strip())
    return parts


def _timestamp_of(raw: object) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    if isinstance(raw, str) and any(ch in raw for ch in ("T", "t", " ")):
        from agentkit.memory._yaml import parse_iso_epoch

        return parse_iso_epoch(raw)
    return None


def merge_session_requests(
    transcript_requests: Sequence[str],
    events: Sequence[Mapping[str, Any]],
    *,
    transcript_timestamps: Sequence[float | None] = (),
    event_timestamps: Sequence[float | None] = (),
) -> tuple[str, ...]:
    """Merge transcript requests and hook prompts chronologically when both sides are timed."""
    transcript: list[tuple[str, float | None]] = []
    for idx, raw in enumerate(transcript_requests):
        if isinstance(raw, str) and raw.strip():
            ts = (
                _timestamp_of(transcript_timestamps[idx])
                if idx < len(transcript_timestamps)
                else None
            )
            transcript.append((raw.strip(), ts))

    hooks: list[tuple[str, float | None]] = []
    for idx, ev in enumerate(events):
        if ev.get("event") != "PromptSubmit":
            continue
        raw = ev.get("prompt")
        if not isinstance(raw, str) or not raw.strip():
            continue
        ts = (
            _timestamp_of(event_timestamps[idx])
            if idx < len(event_timestamps)
            else None
        )
        if ts is None:
            ts = _timestamp_of(ev.get("ts"))
        if ts is None:
            ts = _timestamp_of(ev.get("timestamp"))
        hooks.append((raw.strip(), ts))

    if not transcript:
        return tuple(text for text, _ in hooks)
    if not hooks:
        return tuple(text for text, _ in transcript)
    if all(ts is not None for _, ts in transcript) and all(
        ts is not None for _, ts in hooks
    ):
        merged: list[str] = []
        i = j = 0
        while i < len(transcript) and j < len(hooks):
            t_ts = transcript[i][1]
            h_ts = hooks[j][1]
            assert t_ts is not None and h_ts is not None
            if t_ts <= h_ts:
                merged.append(transcript[i][0])
                i += 1
            else:
                merged.append(hooks[j][0])
                j += 1
        merged.extend(text for text, _ in transcript[i:])
        merged.extend(text for text, _ in hooks[j:])
        return tuple(merged)
    return tuple(text for text, _ in transcript) + tuple(text for text, _ in hooks)


def collect_prompts(events: Sequence[Mapping[str, Any]]) -> str:
    """Join and cap the prompts of a batch of hook events."""
    separator = "\n" + render("memory/selector#separator") + "\n"
    return separator.join(event_prompts(events))[-_MAX_PROMPTS_CHARS:]


def delivery_header(
    session: str, *, is_first: bool, host_config: Path | None = None
) -> str:
    """Format the top header line of a selector inbox delivery."""
    from agentkit.memory._session_state import format_read_cmd

    read_cmd = format_read_cmd(session, host_config=host_config)
    if is_first:
        return render("memory/selector#session", session=session, command=read_cmd)
    return render("memory/selector#additional", command=read_cmd)
