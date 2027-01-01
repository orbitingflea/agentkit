"""Marks messages as parts of one spoken message, sent while its speaker still talks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

VoiceChunkRole = Literal["preliminary", "final"]
# T3 Code ignores the whole voice context of a message with any other utterance id.
_UTTERANCE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True, slots=True)
class VoicePart:
    """One of several parts of an utterance: `preliminary` until the `final` one ends it."""

    utterance_id: str
    role: VoiceChunkRole

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not _UTTERANCE_ID.fullmatch(
            self.utterance_id
        ):
            raise ValueError("utterance_id must be 1 to 64 letters, digits, '-' or '_'")
        if self.role not in ("preliminary", "final"):
            raise ValueError("role must be 'preliminary' or 'final'")

    def to_record(self) -> dict[str, str]:
        return {"utterance_id": self.utterance_id, "role": self.role}

    @classmethod
    def from_record(cls, record: Any) -> VoicePart:
        if not isinstance(record, dict) or record.keys() != {"utterance_id", "role"}:
            raise ValueError("voice_part must have an utterance_id and a role")
        return cls(**record)


def join_voice_parts(parts: Sequence[VoicePart | None]) -> VoicePart | None:
    """Return what messages sent as one are a part of, or `None` if they say more than that."""
    last = parts[-1] if parts else None
    if last is None or any(
        part is None or part.utterance_id != last.utterance_id for part in parts
    ):
        return None
    return last
