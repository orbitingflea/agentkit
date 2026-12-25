"""Core data models and exceptions for the artifact store."""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_ALIAS_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_MAX_ALIAS_KEY_LEN = 512
_MAX_ALIASES_PER_CALL = 1024


class StoreError(Exception):
    """Base error raised by the artifact store."""


class StoreValidationError(StoreError):
    """Raised when a caller supplies an invalid store identifier or alias."""


class ArtifactNotFoundError(StoreError):
    """Raised when a target artifact or alias does not exist."""


class ArtifactOwnershipError(StoreError):
    """Raised when a caller attempts to mutate another owner's artifact or alias."""


class ArtifactPreconditionError(StoreError):
    """Raised when an owned artifact does not satisfy a write precondition."""


class AliasConflictError(StoreError):
    """Raised when aliases conflict with an existing artifact mapping."""


def validate_alias(raw: str) -> str:
    """Validate and return a canonical '<namespace>:<key>' external alias."""
    namespace, sep, key = raw.partition(":")
    if (
        not sep
        or not _ALIAS_NAMESPACE_RE.fullmatch(namespace)
        or not key
        or len(key) > _MAX_ALIAS_KEY_LEN
        or key != key.strip()
        or any(
            ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in key
        )
    ):
        raise StoreValidationError(f"invalid alias: {raw!r}")
    return f"{namespace}:{key}"


def normalize_aliases(aliases: Sequence[str]) -> tuple[str, ...]:
    """Validate, deduplicate, and canonically sort a sequence of external aliases."""
    if len(aliases) > _MAX_ALIASES_PER_CALL:
        raise StoreValidationError(
            f"too many aliases: maximum is {_MAX_ALIASES_PER_CALL}"
        )
    return tuple(sorted({validate_alias(alias) for alias in aliases}))


class StoreHttpError(StoreError):
    """HTTP error raised or returned by the artifact store."""

    def __init__(self, status: int, message: str = "") -> None:
        detail = f"HTTP {status}: {message}" if message else f"HTTP {status}"
        super().__init__(detail)
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class Artifact:
    """Metadata describing a stored artifact."""

    artifact_id: str
    owner: str
    size: int
    sha256: str
    content_type: str
    created_at: str
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "owner": self.owner,
            "size": self.size,
            "sha256": self.sha256,
            "content_type": self.content_type,
            "created_at": self.created_at,
            "aliases": list(self.aliases),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Artifact:
        artifact_id = data.get("artifact_id")
        owner = data.get("owner")
        size = data.get("size")
        sha256 = data.get("sha256")
        content_type = data.get("content_type")
        created_at = data.get("created_at")
        raw_aliases = data.get("aliases", [])
        if (
            not isinstance(artifact_id, str)
            or not isinstance(owner, str)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or not isinstance(sha256, str)
            or not isinstance(content_type, str)
            or not isinstance(created_at, str)
            or not isinstance(raw_aliases, list)
            or not all(isinstance(item, str) for item in raw_aliases)
        ):
            raise StoreError("invalid artifact metadata payload")
        try:
            aliases = tuple(validate_alias(item) for item in raw_aliases)
        except StoreValidationError as exc:
            raise StoreError("invalid artifact metadata payload") from exc
        if any(a >= b for a, b in itertools.pairwise(aliases)):
            raise StoreError("invalid artifact metadata payload")
        return cls(
            artifact_id=artifact_id,
            owner=owner,
            size=size,
            sha256=sha256,
            content_type=content_type,
            created_at=created_at,
            aliases=aliases,
        )


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """Connection target and bearer token for an artifact store client."""

    url: str
    token: str


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Counts produced by one cold-archive sync and hot-cache eviction pass."""

    uploaded_blobs: int
    skipped_blobs: int
    evicted_blobs: int
    evicted_bytes: int

    def to_dict(self) -> dict[str, int]:
        return {
            "uploaded_blobs": self.uploaded_blobs,
            "skipped_blobs": self.skipped_blobs,
            "evicted_blobs": self.evicted_blobs,
            "evicted_bytes": self.evicted_bytes,
        }
