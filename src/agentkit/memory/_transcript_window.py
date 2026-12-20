"""Sliding-window stream chunker, CJK-aware token sizing, and quote verifier."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agentkit._source_hash import normalize_excerpt
from agentkit.agent import SessionStreamBatch

TRUNCATION_MARKER = "\n[... truncated ...]\n"

__all__ = [
    "TRUNCATION_MARKER",
    "TranscriptWindow",
    "build_next_window",
    "derive_as_of_date",
    "estimate_tokens",
    "evidence_touches_new_content",
    "slice_head_by_tokens",
    "slice_tail_by_tokens",
    "verify_quote_in_window",
    "visible_text_parts",
]


def estimate_tokens(text: str) -> int:
    """Return a deterministic CJK-aware token estimate over readable text."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, (ascii_chars + 3) // 4 + non_ascii)


def slice_head_by_tokens(text: str, token_budget: int) -> str:
    """Return the longest prefix of `text` fitting within `token_budget` tokens."""
    if not text or token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    hi = min(len(text), token_budget * 4)
    if estimate_tokens(text[:hi]) <= token_budget:
        return text[:hi]
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= token_budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def slice_tail_by_tokens(text: str, token_budget: int) -> str:
    """Return the longest suffix of `text` fitting within `token_budget` tokens."""
    if not text or token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    lo = max(0, len(text) - token_budget * 4)
    if estimate_tokens(text[lo:]) <= token_budget:
        return text[lo:]
    hi = len(text) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[mid:]) <= token_budget:
            hi = mid
        else:
            lo = mid + 1
    return text[hi:]


def visible_text_parts(text: str, token_budget: int) -> tuple[str, ...]:
    """Return the visible source fragments, reserving space for the display marker."""
    budget = max(1, token_budget)
    if estimate_tokens(text) <= budget:
        return (text,)
    marker_tokens = estimate_tokens(TRUNCATION_MARKER)
    if budget <= marker_tokens + 2:
        return (slice_head_by_tokens(text, budget),)
    rem = budget - marker_tokens
    head_budget = rem // 2
    tail_budget = rem - head_budget
    head = slice_head_by_tokens(text, head_budget)
    tail = slice_tail_by_tokens(text, tail_budget)
    return head, tail


@dataclass(frozen=True, slots=True)
class TranscriptWindow:
    """One sliding extraction window: read-only preceding overlap + new whole-line chunk."""

    stream: SessionStreamBatch
    overlap_text: str
    new_text: str
    chunk_start_line: int
    new_start_line: int
    new_end_line: int
    has_more: bool
    line_parts: Mapping[int, tuple[str, ...]]
    line_dates: Mapping[int, str]

    def evidence_spans(self, start: int, end: int) -> list[str]:
        """Keep adjacent lines together, with a break at each omitted stretch."""
        spans: list[list[str]] = [[]]
        for line in range(start, end + 1):
            for index, part in enumerate(self.line_parts.get(line, ())):
                if index:
                    spans.append([])
                spans[-1].append(part)
        return [normalize_excerpt("\n".join(span)) for span in spans]

    @property
    def combined_chunk_text(self) -> str:
        if self.overlap_text:
            return (
                "[READ-ONLY PRECEDING CONTEXT — do not extract from this section alone]\n"
                f"{self.overlap_text}\n\n"
                "[NEW CONTENT TO EXTRACT]\n"
                f"{self.new_text}"
            )
        return f"[NEW CONTENT TO EXTRACT]\n{self.new_text}"


def _format_numbered(line_no: int, parts: tuple[str, ...]) -> str:
    return f"[L{line_no}] {TRUNCATION_MARKER.join(parts)}"


def _group_by_seq(
    stream: SessionStreamBatch,
) -> list[tuple[int, str, str | None]]:
    grouped: dict[int, tuple[list[str], str | None]] = {}
    for ev in stream.events:
        if ev.seq not in grouped:
            grouped[ev.seq] = ([ev.text], ev.as_of)
        else:
            texts, day = grouped[ev.seq]
            texts.append(ev.text)
            if ev.as_of is not None and (day is None or ev.as_of > day):
                grouped[ev.seq] = (texts, ev.as_of)
    return [
        (seq, "\n".join(texts), day) for seq, (texts, day) in sorted(grouped.items())
    ]


def build_next_window(
    stream: SessionStreamBatch,
    *,
    through_line: int,
    step_tokens: int,
    overlap_tokens: int,
) -> TranscriptWindow | None:
    """Build the next `(overlap_tokens read-only + step_tokens new)` whole-line window."""
    by_seq = _group_by_seq(stream)
    unread = [entry for entry in by_seq if entry[0] > through_line]
    if not unread:
        return None

    step_budget = max(1, step_tokens)
    overlap_budget = max(0, overlap_tokens)

    new_entries: list[tuple[int, tuple[str, ...], str | None]] = []
    first_seq, first_text, first_day = unread[0]
    if estimate_tokens(first_text) > step_budget:
        clipped_parts = visible_text_parts(first_text, step_budget)
        new_entries.append((first_seq, clipped_parts, first_day))
        taken = 1
    else:
        used_tokens = 0
        taken = 0
        for seq, text, day in unread:
            toks = estimate_tokens(text)
            if taken > 0 and used_tokens + toks > step_budget:
                break
            new_entries.append((seq, (text,), day))
            used_tokens += toks
            taken += 1

    new_start_line = new_entries[0][0]
    new_end_line = new_entries[-1][0]
    has_more = taken < len(unread)

    prior = [entry for entry in by_seq if entry[0] < new_start_line]
    overlap_entries: list[tuple[int, tuple[str, ...], str | None]] = []
    if overlap_budget > 0 and prior:
        used_ov = 0
        rev_ov: list[tuple[int, tuple[str, ...], str | None]] = []
        for seq, text, day in reversed(prior):
            toks = estimate_tokens(text)
            if used_ov + toks > overlap_budget:
                if not rev_ov:
                    tail = slice_tail_by_tokens(text, overlap_budget)
                    if tail:
                        rev_ov.append((seq, (tail,), day))
                break
            rev_ov.append((seq, (text,), day))
            used_ov += toks
            if used_ov >= overlap_budget:
                break
        overlap_entries = list(reversed(rev_ov))

    line_parts: dict[int, tuple[str, ...]] = {}
    line_dates: dict[int, str] = {}
    for ln, txt, day in (*overlap_entries, *new_entries):
        line_parts[ln] = txt
        if day is not None:
            line_dates[ln] = day

    overlap_text = "\n".join(
        _format_numbered(ln, txt) for ln, txt, _ in overlap_entries
    )
    new_text = "\n".join(_format_numbered(ln, txt) for ln, txt, _ in new_entries)
    chunk_start = overlap_entries[0][0] if overlap_entries else new_start_line

    return TranscriptWindow(
        stream=stream,
        overlap_text=overlap_text,
        new_text=new_text,
        chunk_start_line=chunk_start,
        new_start_line=new_start_line,
        new_end_line=new_end_line,
        has_more=has_more,
        line_parts=line_parts,
        line_dates=line_dates,
    )


def verify_quote_in_window(
    window: TranscriptWindow,
    *,
    line_start: int,
    line_end: int,
    quote: str,
) -> tuple[bool, str, str]:
    """Verify verbatim `quote` in rendered `[line_start..line_end]` and return `(ok, raw_slice, err)`."""
    if line_start < window.chunk_start_line or line_end > window.new_end_line:
        return (
            False,
            "",
            (
                f"evidence line range L{line_start}-L{line_end} outside window "
                f"L{window.chunk_start_line}-L{window.new_end_line}"
            ),
        )
    if line_end < line_start:
        return False, "", f"invalid evidence line range L{line_start}-L{line_end}"

    raw_slice = window.stream.source_excerpt(line_start, line_end)
    if raw_slice is None or not normalize_excerpt(raw_slice):
        return False, "", f"evidence line range L{line_start}-L{line_end} is empty"

    norm_quote = normalize_excerpt(quote)
    if not norm_quote:
        return False, "", "evidence quote cannot be empty"

    excerpts = window.evidence_spans(line_start, line_end)
    if not any(excerpts):
        return (
            False,
            "",
            f"evidence line range L{line_start}-L{line_end} has no rendered text in window",
        )
    if not any(norm_quote in part for part in excerpts):
        return (
            False,
            "",
            f"evidence quote not found verbatim in L{line_start}-L{line_end}",
        )
    return True, raw_slice, ""


def evidence_touches_new_content(
    window: TranscriptWindow,
    *,
    line_start: int,
    line_end: int,
    quote: str,
) -> bool:
    """Return True when a verified evidence entry is grounded in `[new_start_line..new_end_line]`."""
    if line_end < window.new_start_line:
        return False
    if line_start >= window.new_start_line:
        return True
    overlap = window.evidence_spans(line_start, window.new_start_line - 1)
    norm_quote = normalize_excerpt(quote)
    return not any(norm_quote in part for part in overlap)


def derive_as_of_date(
    window: TranscriptWindow, line_ranges: Sequence[tuple[int, int]]
) -> str:
    """Derive newest `YYYY-MM-DD` timestamp from cited lines, or `'unknown'` if absent."""
    dates: list[str] = []
    for start, end in line_ranges:
        for ln in range(start, end + 1):
            day = window.line_dates.get(ln)
            if day is not None:
                dates.append(day)
    return max(dates) if dates else "unknown"
