"""Core data models and input validators for the centralized store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

from agentkit.store._errors import StoreConfigError

ArtifactKind = Literal["blob", "transcript"]
StorageState = Literal["hot", "synced", "cold"]
TokenRole = Literal["trusted", "sandbox"]
AliasNamespace = Literal[
    "t3",
    "claude",
    "codex",
    "antigravity",
    "chat",
    "file_hash8",
]

_VALID_ROLES: frozenset[str] = frozenset(get_args(TokenRole))
_VALID_KINDS: frozenset[str] = frozenset(get_args(ArtifactKind))
_VALID_NAMESPACES: frozenset[str] = frozenset(get_args(AliasNamespace))

ARTIFACT_ID_RE = re.compile(r"^art_[0-9a-f]{32}\Z")
PRINCIPAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
EXTERNAL_ID_RE = re.compile(r"^[^\x00-\x1f\x7f\s/\\]{1,256}\Z")
CONTENT_TYPE_RE = re.compile(
    r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+(?:;[^\r\n]{0,128})?\Z"
)

DEFAULT_MAX_UPLOAD_BYTES = 256 * 1024 * 1024
DEFAULT_CACHE_MAX_BYTES = 5 * 1024 * 1024 * 1024
DEFAULT_MAX_VIEW_BYTES = 32 * 1024 * 1024
DEFAULT_ROTATE_INTERVAL_SECONDS = 300.0


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 second precision."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def mint_artifact_id() -> str:
    """Generate a 128-bit random unguessable artifact identifier."""
    return f"art_{secrets.token_hex(16)}"


def mint_raw_token() -> str:
    """Generate a 256-bit random bearer token."""
    return secrets.token_hex(32)


def hash_token(raw_token: str) -> str:
    """Hash a raw bearer token with SHA-256."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Atomically write bytes to `path` via a temp file with explicit permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp = Path(raw_tmp)
    try:
        os.chmod(tmp, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validate_artifact_id(value: str) -> str:
    """Validate an `art_<32hex>` artifact identifier."""
    if not ARTIFACT_ID_RE.match(value):
        raise StoreConfigError(f"invalid artifact id: {value!r}")
    return value


def validate_principal(value: str) -> str:
    """Validate a machine or sandbox principal name."""
    if not PRINCIPAL_RE.match(value):
        raise StoreConfigError(f"invalid principal name: {value!r}")
    return value


def validate_role(value: str) -> TokenRole:
    """Validate a token role (`trusted` or `sandbox`)."""
    if value not in _VALID_ROLES:
        raise StoreConfigError(f"invalid role: {value!r}")
    return cast(TokenRole, value)


def validate_kind(value: str) -> ArtifactKind:
    """Validate an artifact kind (`blob` or `transcript`)."""
    if value not in _VALID_KINDS:
        raise StoreConfigError(f"invalid artifact kind: {value!r}")
    return cast(ArtifactKind, value)


def validate_namespace(value: str) -> AliasNamespace:
    """Validate an external alias namespace."""
    if value not in _VALID_NAMESPACES:
        raise StoreConfigError(f"invalid alias namespace: {value!r}")
    return cast(AliasNamespace, value)


def validate_external_id(value: str) -> str:
    """Validate an external conversation or hash identifier."""
    if not EXTERNAL_ID_RE.match(value):
        raise StoreConfigError(f"invalid external id: {value!r}")
    return value


def sanitize_filename(value: str | None) -> str | None:
    """Sanitize an optional display filename to a single safe basename."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        raise StoreConfigError("filename contains control characters")
    name = Path(cleaned.replace("\\", "/")).name
    if not name or name in {".", ".."} or len(name) > 255:
        raise StoreConfigError(f"invalid filename: {value!r}")
    return name


def validate_content_type(value: str | None) -> str:
    """Validate an HTTP MIME content type, defaulting to octet-stream."""
    if value is None or not value.strip():
        return "application/octet-stream"
    cleaned = value.strip()
    if not CONTENT_TYPE_RE.match(cleaned):
        raise StoreConfigError(f"invalid content type: {value!r}")
    return cleaned


def validate_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate a bounded JSON-serializable artifact metadata object."""
    if meta is None:
        return {}
    if not isinstance(meta, Mapping):
        raise StoreConfigError("meta must be a JSON object")
    encoded = json.dumps(dict(meta), ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 16_384:
        raise StoreConfigError("meta exceeds 16 KiB limit")
    return json.loads(encoded)


def validate_aliases(
    aliases: Sequence[tuple[str, str]] | None,
) -> tuple[tuple[AliasNamespace, str], ...]:
    """Validate and deduplicate `(namespace, external_id)` alias pairs."""
    if not aliases:
        return ()
    seen: set[tuple[AliasNamespace, str]] = set()
    ordered: list[tuple[AliasNamespace, str]] = []
    for raw_ns, raw_ext in aliases:
        ns = validate_namespace(raw_ns)
        ext = validate_external_id(raw_ext)
        pair = (ns, ext)
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    if len(ordered) > 256:
        raise StoreConfigError("too many aliases on one artifact")
    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class ArtifactAlias:
    """One external identifier mapped to a unified artifact identifier."""

    namespace: AliasNamespace
    external_id: str
    artifact_id: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Artifact:
    """Catalog record for one stored artifact or transcript bundle."""

    id: str
    kind: ArtifactKind
    owner: str
    version: int
    content_type: str
    filename: str | None
    size_bytes: int
    sha256: str
    meta: dict[str, Any]
    cache_path: str | None
    cold_key: str | None
    created_at: str
    updated_at: str
    last_accessed_at: str
    aliases: tuple[ArtifactAlias, ...] = ()

    @property
    def storage_state(self) -> StorageState:
        if self.cache_path is not None and self.cold_key is not None:
            return "synced"
        if self.cache_path is not None:
            return "hot"
        return "cold"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "owner": self.owner,
            "version": self.version,
            "content_type": self.content_type,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "meta": self.meta,
            "storage_state": self.storage_state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_accessed_at": self.last_accessed_at,
            "aliases": [
                {"namespace": a.namespace, "external_id": a.external_id}
                for a in self.aliases
            ],
        }


@dataclass(frozen=True, slots=True)
class TokenRecord:
    """Metadata for an issued principal bearer token without raw secret material."""

    token_hash: str
    principal: str
    role: TokenRole
    created_at: str
    last_used_at: str | None
    revoked_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal": self.principal,
            "role": self.role,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "revoked_at": self.revoked_at,
            "active": self.revoked_at is None,
        }
