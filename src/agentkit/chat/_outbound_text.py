"""Checks, message-ID parsing, chunk splitting, and edit planning shared by chat services."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agentkit.chat._validate import require_str


def require_text(text: str) -> str:
    if not require_str(text, "text", non_empty=False).strip():
        raise ValueError("message text must not be blank")
    return text


def is_positive_id(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit() and int(value) > 0


def parse_message_ids(value: str, *, service: str = "chat") -> list[int]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {service} message id: {value!r}")
    ids: list[int] = []
    for part in value.split(","):
        if not is_positive_id(part):
            raise ValueError(f"Invalid {service} message id: {value!r}")
        ids.append(int(part))
    return ids


@dataclass(frozen=True, slots=True)
class EditPlan:
    """Planned chunk edits (run first) and dropped message IDs (run second)."""

    edits: tuple[tuple[int, str], ...]
    drops: tuple[int, ...]


def plan_edit(
    old_ids: Sequence[int],
    chunks: Sequence[str],
    *,
    has_files: bool = False,
    service: str = "chat",
) -> EditPlan:
    """Plan chunk edits and drops, keeping `old_ids[0]` and `old_ids[-1]` when `has_files`."""
    if not old_ids:
        raise ValueError("old_ids must be non-empty")
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) > len(old_ids):
        raise ValueError(
            f"{service} edit text needs {len(chunks)} messages, "
            f"exceeding the original {len(old_ids)}"
        )
    if not has_files or len(old_ids) == 1:
        kept = tuple(old_ids[: len(chunks)])
        return EditPlan(
            edits=tuple(zip(kept, chunks, strict=True)),
            drops=tuple(old_ids[len(chunks) :]),
        )
    if len(chunks) == 1:
        return EditPlan(
            edits=((old_ids[0], chunks[0]), (old_ids[-1], "")),
            drops=tuple(old_ids[1:-1]),
        )
    kept = (*old_ids[: len(chunks) - 1], old_ids[-1])
    return EditPlan(
        edits=tuple(zip(kept, chunks, strict=True)),
        drops=tuple(old_ids[len(chunks) - 1 : -1]),
    )


def split_message(text: str, *, limit: int) -> list[str]:
    """Split text into chunks of at most `limit` characters.

    Services reject a message of only whitespace, so such chunks are left out.
    """
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
            while len(line) > limit:
                chunks.append(line[:limit])
                line = line[limit:]
        current += line
    chunks.append(current)
    return [chunk for chunk in chunks if chunk.strip()]
