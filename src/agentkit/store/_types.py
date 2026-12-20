"""Shared types and defaults for the artifact store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHUNK_SIZE = 65536
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 17925
DEFAULT_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024


def default_config_path() -> Path:
    return Path.home() / ".agentkit" / "store.json"


class StoreError(RuntimeError):
    """Error raised by the store client or configuration loader."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class ArtifactMeta:
    """Metadata describing a stored artifact."""

    artifact_id: str
    sha256: str
    size: int
    content_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "sha256": self.sha256,
            "size": self.size,
            "content_type": self.content_type,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactMeta:
        artifact_id = data.get("artifact_id")
        sha256 = data.get("sha256")
        size = data.get("size")
        content_type = data.get("content_type")
        if (
            not isinstance(artifact_id, str)
            or not isinstance(sha256, str)
            or type(size) is not int
            or size < 0
            or not isinstance(content_type, str)
        ):
            raise StoreError("invalid artifact metadata from server")
        return cls(
            artifact_id=artifact_id,
            sha256=sha256,
            size=size,
            content_type=content_type,
        )
