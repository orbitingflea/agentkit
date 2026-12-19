"""Duplicate-repost guard and latest-agent-message selection for in-place edits."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Sequence

from agentkit.chat._types import Message

_MENTION_RE = re.compile(r"<@!?\d+>|@_?\*\*[^*\r\n]+\*\*")
_WS_RE = re.compile(r"\s+")
_MAX_COMPARE_CHARS = 20_000
_SHINGLE_SIZE = 4

MIN_NEW_EFFECTIVE_LEN = 120
MIN_PREV_EFFECTIVE_LEN = 80
DICE_THRESHOLD = 0.72
CONTAINMENT_THRESHOLD = 0.82
CONTAINMENT_DICE_FLOOR = 0.50
RECENT_AGENT_LIMIT = 3
RECENT_MESSAGE_WINDOW = 8

CanEditCheck = Callable[[str, str, bool], bool]


class DuplicateRepostError(ValueError):
    """Raised when a new post heavily overlaps a recent editable agent message."""

    def __init__(
        self,
        matched_msg_id: str,
        *,
        is_latest: bool,
        similarity: float,
        message: str | None = None,
    ) -> None:
        self.matched_msg_id = matched_msg_id
        self.is_latest = is_latest
        self.similarity = similarity
        super().__init__(
            format_repost_error(
                matched_msg_id, is_latest=is_latest, similarity=similarity
            )
            if message is None
            else message
        )

    def with_thread(self, thread_id: str | None) -> DuplicateRepostError:
        """Return a copy whose message includes `--thread <thread_id>` when given."""
        return DuplicateRepostError(
            self.matched_msg_id,
            is_latest=self.is_latest,
            similarity=self.similarity,
            message=format_repost_error(
                self.matched_msg_id,
                is_latest=self.is_latest,
                similarity=self.similarity,
                thread_id=thread_id,
            ),
        )


def format_repost_error(
    msg_id: str,
    *,
    is_latest: bool,
    similarity: float,
    thread_id: str | None = None,
) -> str:
    """Format an error directing the caller to edit the overlapping message in place."""
    pct = round(similarity * 100)
    thread_flag = f" --thread {thread_id}" if thread_id is not None else ""
    if is_latest:
        return (
            f"post rejected: new message heavily overlaps your latest message "
            f"({msg_id}, {pct}% match). Edit it in place with "
            f"`edit --last{thread_flag} - <<'MSG'` (or "
            f"`edit{thread_flag} {msg_id} - <<'MSG'`) instead of reposting, "
            "or pass `--force-no-edit` if a separate message is needed."
        )
    return (
        f"post rejected: new message heavily overlaps your recent message "
        f"({msg_id}, {pct}% match). Edit it in place with "
        f"`edit{thread_flag} {msg_id} - <<'MSG'` instead of reposting, "
        "or pass `--force-no-edit` if a separate message is needed."
    )


def select_last_agent_record(
    records: Sequence[tuple[Message, str]],
    *,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
) -> tuple[Message, str] | None:
    """Return the latest live `(Message, ext_id)` for `edit --last`, or None."""
    if author_ids is not None:
        for msg, ext_id in reversed(records):
            if msg.role == "agent" and msg.author_id in author_ids:
                return msg, ext_id
        if not fallback_any_agent:
            return None
    for msg, ext_id in reversed(records):
        if msg.role == "agent":
            return msg, ext_id
    return None


def recent_agent_records(
    records: Sequence[tuple[Message, str]],
    *,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
    max_candidates: int = RECENT_AGENT_LIMIT,
    window: int = RECENT_MESSAGE_WINDOW,
) -> list[tuple[Message, str]]:
    """Return up to `max_candidates` recent live agent records, newest first."""
    restrict_author = author_ids is not None and not fallback_any_agent
    found: list[tuple[Message, str]] = []
    for msg, ext_id in reversed(records[-window:]):
        if msg.role != "agent":
            continue
        if restrict_author and (author_ids is None or msg.author_id not in author_ids):
            continue
        found.append((msg, ext_id))
        if len(found) >= max_candidates:
            break
    return found


def _normalize(text: str) -> str:
    stripped = _MENTION_RE.sub("", text)
    return _WS_RE.sub(" ", stripped).strip().casefold()[:_MAX_COMPARE_CHARS]


def _effective_length(normalized: str) -> int:
    total = 0
    for ch in normalized:
        code = ord(ch)
        if (
            (0x4E00 <= code <= 0x9FFF)
            or (0x3400 <= code <= 0x4DBF)
            or (0x3040 <= code <= 0x30FF)
            or (0xAC00 <= code <= 0xD7AF)
        ):
            total += 2
        else:
            total += 1
    return total


def _shingles(normalized: str) -> Counter[str]:
    if len(normalized) < _SHINGLE_SIZE:
        return Counter()
    end = len(normalized) - _SHINGLE_SIZE + 1
    return Counter(normalized[idx : idx + _SHINGLE_SIZE] for idx in range(end))


def _score_shingles(
    prev_shingles: Counter[str], new_shingles: Counter[str]
) -> tuple[float, float]:
    total_prev = prev_shingles.total()
    total_new = new_shingles.total()
    if total_prev == 0 or total_new == 0:
        return 0.0, 0.0
    shared = (prev_shingles & new_shingles).total()
    return (2.0 * shared) / (total_prev + total_new), shared / total_prev


def find_repost_match(
    records: Sequence[tuple[Message, str]],
    text: str,
    *,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
    reply_to: str | None = None,
    can_edit: CanEditCheck | None = None,
) -> tuple[Message, bool, float] | None:
    """Return `(matched_message, is_latest, dice)` if `text` looks like a repost."""
    norm_new = _normalize(text)
    if _effective_length(norm_new) < MIN_NEW_EFFECTIVE_LEN:
        return None
    new_shingles = _shingles(norm_new)
    if not new_shingles:
        return None
    latest = select_last_agent_record(
        records, author_ids=author_ids, fallback_any_agent=fallback_any_agent
    )
    latest_id = latest[0].id if latest is not None else None
    tail_id = records[-1][0].id if records else None
    candidates = recent_agent_records(
        records, author_ids=author_ids, fallback_any_agent=fallback_any_agent
    )
    best: tuple[Message, bool, float] | None = None
    for prev, ext_id in candidates:
        if reply_to is not None and prev.reply_to != reply_to:
            continue
        norm_prev = _normalize(prev.text)
        if _effective_length(norm_prev) < MIN_PREV_EFFECTIVE_LEN:
            continue
        dice, old_covered = _score_shingles(_shingles(norm_prev), new_shingles)
        if not (
            dice >= DICE_THRESHOLD
            or (old_covered >= CONTAINMENT_THRESHOLD and dice >= CONTAINMENT_DICE_FLOOR)
        ):
            continue
        if can_edit is not None:
            allow_append = prev.id == tail_id and not prev.files
            if not can_edit(ext_id, text, allow_append):
                continue
        if best is None or dice > best[2]:
            best = (prev, prev.id == latest_id, dice)
    return best


def resolve_edit_record(
    records: Sequence[tuple[Message, str]],
    *,
    msg_id: str | None = None,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
) -> tuple[Message, str, bool]:
    """Resolve an editable agent record and whether it is the thread's tail message."""
    if msg_id is not None:
        found = next(((m, ext) for m, ext in records if m.id == msg_id), None)
        if found is None:
            raise ValueError(f"Unknown message id: {msg_id!r}")
        existing, ext_id = found
        if existing.role != "agent":
            raise ValueError(f"Cannot edit non-agent message: {msg_id!r}")
    else:
        found = select_last_agent_record(
            records, author_ids=author_ids, fallback_any_agent=fallback_any_agent
        )
        if found is None:
            if author_ids is not None and not fallback_any_agent:
                raise ValueError("No previous agent message by this session to edit")
            raise ValueError("No previous agent message to edit")
        existing, ext_id = found
    is_tail = bool(records) and records[-1][0].id == existing.id
    return existing, ext_id, is_tail


def check_repost_records(
    records: Sequence[tuple[Message, str]],
    text: str,
    *,
    adapter: object,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
    reply_to: str | None = None,
) -> None:
    """Raise `DuplicateRepostError` if `text` heavily overlaps a recent editable post."""
    adapter_can_edit = getattr(adapter, "can_edit", None)
    can_edit: CanEditCheck | None = (
        None
        if adapter_can_edit is None
        else lambda ext, body, append: bool(
            adapter_can_edit(ext, body, allow_append=append)
        )
    )
    matched = find_repost_match(
        records,
        text,
        author_ids=author_ids,
        fallback_any_agent=fallback_any_agent,
        reply_to=reply_to,
        can_edit=can_edit,
    )
    if matched is not None:
        prev, is_latest, similarity = matched
        raise DuplicateRepostError(prev.id, is_latest=is_latest, similarity=similarity)
