"""Two-wave selector prompt formatting and token-budget pagination."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import CatalogEntry
from agentkit.memory._ids import item_sort_key
from agentkit.memory._routing import MergedChannel
from agentkit.memory._session_state import format_overflow_cmd, format_read_cmd

_DEFAULT_MAX_INPUT_TOKENS = 75_000
_MAX_PROMPTS_CHARS = 4000
_MAX_INBOX_CHARS = 8500
_OVERFLOW_FOOTER_RESERVE = 120

_PREAMBLE_HEADER = (
    "You select relevant memory catalog IDs for a coding-agent session.\n"
    "Review the catalog below and pick every ID that could help with the session's\n"
    "workspace, repository, user request, tools, or errors.\n"
    "Prefer broad recall over missing a relevant rule or fact.\n"
    'Reply with JSON only: {"picks": [["s-...", 3], ["l-...", 2]]} '
    '(grades 1-3; or {"picks": []} if none apply).\n'
    "\n"
    "Catalog:"
)

_ROOT_SYSTEM_HEADER = (
    "Route a coding-agent turn to 0-2 relevant `channels` below and score relevant L0 buffer items\n"
    "as `[id, grade]` (3=required, 2=relevant, 1=background; prefer broad recall).\n"
    'Reply JSON only: {"channels": ["slug1", "slug2"], "picks": [["s-...", 3]]}.\n'
    "\n"
    "Matched channels:"
)

_CHANNEL_SYSTEM_TEMPLATE = (
    "You select relevant memory items from channel `{slug}` ({label}) for a coding-agent turn.\n"
    "Pick every item ID below that could help with the workspace, repository, user prompt,\n"
    "tools, or errors. Score each pick `[id, grade]` where grade 3 = directly required,\n"
    "2 = strongly relevant, 1 = useful background. Prefer broad recall over missing a rule.\n"
    'Reply with JSON only: {{"picks": [["s-...", 3], ["l-...", 2]]}} '
    '(or {{"picks": []}} if none apply).\n'
    "\n"
    "Channel `{slug}` items:"
)


@dataclass(frozen=True, slots=True)
class PageSpec:
    """One paginated selector request with the exact item IDs presented on it."""

    key: str
    system_prompt: str
    user_prompt: str
    item_ids: frozenset[str] = frozenset()


def _est_tokens(text: str) -> int:
    if text.isascii():
        return (len(text) * 3 + 4) // 5
    asc = len(text.encode("ascii", "ignore"))
    non_asc = len(text.encode("utf-8", "replace")) - asc
    return (asc * 3 + 4) // 5 + (non_asc * 2 + 2) // 3


def available_input_tokens(max_input_tokens: int | None) -> int:
    """Compute available prompt input token budget after response/framing reserve."""
    total = (
        max_input_tokens
        if isinstance(max_input_tokens, int)
        and not isinstance(max_input_tokens, bool)
        and max_input_tokens > 0
        else _DEFAULT_MAX_INPUT_TOKENS
    )
    reserve = min(2048, total // 5)
    return max(1, total - reserve)


def format_catalog_line(
    item_id: str,
    as_of: str,
    keywords: str,
    summary: str,
    *,
    is_buffer: bool = False,
    prefix: str = "- ",
) -> str:
    """Render one canonical v3 catalog/delivery item line."""
    date_tag = f"new {as_of}" if is_buffer else as_of
    return f"{prefix}{item_id} [{date_tag}]: {keywords} | {summary}"


def format_catalog_system(entries: Sequence[CatalogEntry]) -> str:
    """Format full sorted catalog for single-turn `preamble()` fallback."""
    lines = [_PREAMBLE_HEADER]
    for entry in sorted(entries, key=lambda e: item_sort_key(e.id)):
        lines.append(f"- {entry.id}: {entry.catalog_line}")
    return "\n".join(lines)


def format_turn_context(
    cwd: str,
    repo: str,
    prompts_text: str,
    delta_text: str,
) -> str:
    """Format stateless turn context with zero `already_injected` list."""
    sections = [
        f"Workspace cwd: {cwd or '(unknown)'}",
        f"Git repo: {repo or '(none)'}",
    ]
    if prompts_text:
        sections.append(f"\nUser prompt(s):\n{prompts_text}")
    if delta_text:
        sections.append(f"\nRecent session activity:\n{delta_text}")
    return "\n".join(sections)


def format_turn_prompt(
    cwd: str,
    repo: str,
    prompts_text: str,
    delta_text: str,
) -> str:
    """Format user prompt for `global`, matched channels, or single-turn fallback."""
    base = format_turn_context(cwd, repo, prompts_text, delta_text)
    return base + '\n\nReply with JSON only: {"picks": [["<id>", <1-3>], ...]}.'


def _truncate_to_tokens(
    text: str, max_tokens: int, *, keep_tail: bool = False, prefix: str = ""
) -> str:
    if max_tokens <= 0:
        return ""
    if _est_tokens(prefix + text) <= max_tokens:
        return text
    marker = "..."
    if _est_tokens(prefix + marker) > max_tokens:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = (
            (marker + text[-mid:] if mid else marker)
            if keep_tail
            else (text[:mid] + marker)
        )
        if _est_tokens(prefix + cand) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return marker
    return (marker + text[-lo:]) if keep_tail else (text[:lo] + marker)


def _pack_entries(
    entries: Sequence[tuple[str | None, str]], budget_tokens: int
) -> list[tuple[tuple[str, ...], frozenset[str]]]:
    if not entries or budget_tokens <= 0:
        return []
    pages: list[tuple[tuple[str, ...], frozenset[str]]] = []
    cur_lines: list[str] = []
    cur_ids: set[str] = set()
    cur_tok = 0
    for item_id, raw_line in entries:
        line = _truncate_to_tokens(raw_line, budget_tokens, prefix="\n")
        if not line:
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


def paginate_root_requests(
    matched_channels: Sequence[MergedChannel],
    buffer_items: Sequence[tuple[str, str]],
    turn_context: str,
    *,
    max_input_tokens: int | None = None,
) -> list[PageSpec]:
    """Build token-budget-paginated Wave 0 `root` `PageSpec` requests."""
    if not matched_channels and not buffer_items:
        return []
    budget = available_input_tokens(max_input_tokens)
    footer = (
        '\n\nReply with JSON only: {"channels": ["slug1", "slug2"], '
        '"picks": [["<id>", <1-3>], ...]}.'
    )
    buf_hdr = "\n\nNewly buffered items (L0):\n"
    none_tok = _est_tokens("\n(none on this page)")
    static_tok = (
        _est_tokens(_ROOT_SYSTEM_HEADER)
        + _est_tokens(footer)
        + _est_tokens(buf_hdr)
        + none_tok
        + 4
    )
    if static_tok >= budget:
        return []
    avail = budget - static_tok
    min_catalog = min(64, max(1, avail // 2))
    ctx_text = _truncate_to_tokens(turn_context, avail - min_catalog, keep_tail=True)
    user_base = (ctx_text + footer) if ctx_text else footer.lstrip("\n")
    remaining = (
        budget
        - _est_tokens(_ROOT_SYSTEM_HEADER)
        - _est_tokens(user_base)
        - _est_tokens(buf_hdr)
        - none_tok
        - 2
    )
    if remaining <= 0:
        return []

    label_entries: list[tuple[str | None, str]] = [
        (None, f"- {ch.slug}: {ch.label}")
        for ch in sorted(matched_channels, key=lambda c: c.slug)
    ]
    buf_entries: list[tuple[str | None, str]] = [(iid, ln) for iid, ln in buffer_items]
    total_label_tok = sum(_est_tokens("\n" + ln) for _, ln in label_entries)
    total_buf_tok = sum(_est_tokens("\n" + ln) for _, ln in buf_entries)

    page_pairs: list[tuple[tuple[str, ...], tuple[str, ...], frozenset[str]]] = []
    if total_label_tok + total_buf_tok <= remaining:
        page_pairs.append(
            (
                tuple(ln for _, ln in label_entries),
                tuple(ln for _, ln in buf_entries),
                frozenset(iid for iid, _ in buffer_items),
            )
        )
    elif label_entries and buf_entries and remaining < 64:
        for bufs, bids in _pack_entries(buf_entries, remaining):
            page_pairs.append(((), bufs, bids))
        for lbls, _ in _pack_entries(label_entries, remaining):
            page_pairs.append((lbls, (), frozenset()))
    else:
        label_budget = (
            (remaining // 2) if (label_entries and buf_entries) else remaining
        )
        label_pages = (
            [p for p, _ in _pack_entries(label_entries, label_budget)]
            if label_entries
            else [()]
        )
        max_label_tok = max(
            (sum(_est_tokens("\n" + ln) for ln in page) for page in label_pages),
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
            lbls = label_pages[idx] if idx < len(label_pages) else ()
            bufs, bids = buf_pages[idx] if idx < len(buf_pages) else ((), frozenset())
            page_pairs.append((lbls, bufs, bids))

    out: list[PageSpec] = []
    total_pages = len(page_pairs)
    for idx, (lbls, bufs, bids) in enumerate(page_pairs):
        sys_lines = [_ROOT_SYSTEM_HEADER]
        if lbls:
            sys_lines.extend(lbls)
        else:
            sys_lines.append("(none on this page)")
        sys_prompt = "\n".join(sys_lines)
        if bufs:
            prefix = (ctx_text + buf_hdr) if ctx_text else buf_hdr.lstrip("\n")
            user_prompt = prefix + "\n".join(bufs) + footer
        else:
            user_prompt = user_base
        key = "root" if total_pages == 1 else f"root#{idx + 1}"
        out.append(PageSpec(key, sys_prompt, user_prompt, bids))
    return out


def paginate_channel_requests(
    slug: str,
    label: str,
    channel_items: Sequence[tuple[str, str]],
    turn_context: str,
    *,
    key_prefix: str,
    max_input_tokens: int | None = None,
) -> list[PageSpec]:
    """Build token-budget-paginated `PageSpec` requests for one channel."""
    if not channel_items:
        return []
    budget = available_input_tokens(max_input_tokens)
    header = _CHANNEL_SYSTEM_TEMPLATE.format(slug=slug, label=label)
    footer = '\n\nReply with JSON only: {"picks": [["<id>", <1-3>], ...]}.'
    static_tok = _est_tokens(header) + _est_tokens(footer) + 4
    if static_tok >= budget:
        return []
    avail = budget - static_tok
    min_catalog = min(64, max(1, avail // 2))
    ctx_text = _truncate_to_tokens(turn_context, avail - min_catalog, keep_tail=True)
    user_prompt = (ctx_text + footer) if ctx_text else footer.lstrip("\n")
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


def collect_prompts(events: Sequence[Mapping[str, Any]]) -> str:
    """Extract and cap `PromptSubmit` prompts from a batch of hook events."""
    parts: list[str] = []
    for ev in events:
        if ev.get("event") != "PromptSubmit":
            continue
        raw = ev.get("prompt")
        if isinstance(raw, str) and raw.strip():
            parts.append(raw.strip())
    if not parts:
        return ""
    combined = "\n---\n".join(parts)
    if len(combined) <= _MAX_PROMPTS_CHARS:
        return combined
    return combined[-_MAX_PROMPTS_CHARS:]


def delivery_header(
    session: str, *, is_first: bool, host_config: Path | None = None
) -> str:
    """Format the top header line of a selector inbox delivery."""
    read_cmd = format_read_cmd(session, host_config=host_config)
    if is_first:
        return (
            f"[agentkit-memory] Relevant memory catalog "
            f"(session `{session}`; read via `{read_cmd}`):"
        )
    return f"[agentkit-memory] Additional memory items (read via `{read_cmd}`):"


def format_overflow_footer(
    conflict_group_count: int,
    item_count: int,
    token: str | None,
    *,
    host_config: Path | None = None,
) -> str:
    """Format one unified overflow pointer line (including `--host` when configured)."""
    cg_label = "conflict group" if conflict_group_count == 1 else "conflict groups"
    it_label = "item" if item_count == 1 else "items"
    if token is None:
        return (
            f"[overflow: {conflict_group_count} {cg_label}, {item_count} {it_label} "
            "omitted; overflow storage unavailable]"
        )
    cmd = format_overflow_cmd(token, host_config=host_config)
    return (
        f"[overflow: {conflict_group_count} {cg_label}, {item_count} {it_label} "
        f"-> run {cmd}]"
    )
