"""Core data models and exceptions for the artifact store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


class StoreError(Exception):
    """Base error raised by the artifact store."""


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

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "owner": self.owner,
            "size": self.size,
            "sha256": self.sha256,
            "content_type": self.content_type,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Artifact:
        artifact_id = data.get("artifact_id")
        owner = data.get("owner")
        size = data.get("size")
        sha256 = data.get("sha256")
        content_type = data.get("content_type")
        created_at = data.get("created_at")
        if (
            not isinstance(artifact_id, str)
            or not isinstance(owner, str)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or not isinstance(sha256, str)
            or not isinstance(content_type, str)
            or not isinstance(created_at, str)
        ):
            raise StoreError("invalid artifact metadata payload")
        return cls(
            artifact_id=artifact_id,
            owner=owner,
            size=size,
            sha256=sha256,
            content_type=content_type,
            created_at=created_at,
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
