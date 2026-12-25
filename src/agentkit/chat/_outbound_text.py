"""Checks and splitting of message text that every chat service shares."""

from __future__ import annotations

from agentkit.chat._validate import require_str


def require_text(text: str) -> str:
    if not require_str(text, "text", non_empty=False).strip():
        raise ValueError("message text must not be blank")
    return text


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
