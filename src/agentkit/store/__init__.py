"""Authenticated local artifact store."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from agentkit._store_access._client import StoreClient, resolve_client_config
    from agentkit._store_access._sessions import fetch_session_excerpt, upload_session
    from agentkit._store_access._tokens import (
        authenticate,
        default_client_config_path,
        issue_token,
        list_tokens,
        load_client_config,
        private_file_lock,
        revoke_token,
        write_client_config,
        write_private_json,
    )
    from agentkit._store_access._transcript import (
        JSONL_TRANSCRIPT_CONTENT_TYPE,
        T3_ARCHIVE_CONTENT_TYPE,
        T3_TRANSCRIPT_CONTENT_TYPE,
        decode_stored_transcript,
        fetch_transcript_view,
    )
    from agentkit._store_access._types import (
        AliasConflictError,
        Artifact,
        ArtifactNotFoundError,
        ArtifactOwnershipError,
        StoreError,
        StoreHttpError,
        StoreValidationError,
        SyncResult,
        validate_alias,
    )
    from agentkit.store import _archive as _archive
    from agentkit.store import _export as _export
    from agentkit.store import _server as _server
    from agentkit.store import _storage as _storage
    from agentkit.store import _sync as _sync
    from agentkit.store._archive import ResticArchive
    from agentkit.store._server import StoreServer, serve
    from agentkit.store._storage import LocalStore

_SUBMODULES: frozenset[str] = frozenset(
    {"_archive", "_export", "_server", "_storage", "_sync"}
)

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("agentkit._store_access._client", ("StoreClient", "resolve_client_config")),
        (
            "agentkit._store_access._sessions",
            ("fetch_session_excerpt", "upload_session"),
        ),
        (
            "agentkit._store_access._tokens",
            (
                "authenticate",
                "default_client_config_path",
                "issue_token",
                "list_tokens",
                "load_client_config",
                "private_file_lock",
                "revoke_token",
                "write_client_config",
                "write_private_json",
            ),
        ),
        (
            "agentkit._store_access._transcript",
            (
                "JSONL_TRANSCRIPT_CONTENT_TYPE",
                "T3_ARCHIVE_CONTENT_TYPE",
                "T3_TRANSCRIPT_CONTENT_TYPE",
                "decode_stored_transcript",
                "fetch_transcript_view",
            ),
        ),
        (
            "agentkit._store_access._types",
            (
                "AliasConflictError",
                "Artifact",
                "ArtifactNotFoundError",
                "ArtifactOwnershipError",
                "StoreError",
                "StoreHttpError",
                "StoreValidationError",
                "SyncResult",
                "validate_alias",
            ),
        ),
        ("._archive", ("ResticArchive",)),
        ("._server", ("StoreServer", "serve")),
        ("._storage", ("LocalStore",)),
    )
    for name in names
}

__all__ = [
    "JSONL_TRANSCRIPT_CONTENT_TYPE",
    "T3_ARCHIVE_CONTENT_TYPE",
    "T3_TRANSCRIPT_CONTENT_TYPE",
    "AliasConflictError",
    "Artifact",
    "ArtifactNotFoundError",
    "ArtifactOwnershipError",
    "LocalStore",
    "ResticArchive",
    "StoreClient",
    "StoreError",
    "StoreHttpError",
    "StoreServer",
    "StoreValidationError",
    "SyncResult",
    "authenticate",
    "decode_stored_transcript",
    "default_client_config_path",
    "fetch_session_excerpt",
    "fetch_transcript_view",
    "issue_token",
    "list_tokens",
    "load_client_config",
    "private_file_lock",
    "resolve_client_config",
    "revoke_token",
    "serve",
    "upload_session",
    "validate_alias",
    "write_client_config",
    "write_private_json",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        if name in _SUBMODULES:
            value = _import_module(f".{name}", __name__)
            globals()[name] = value
            return value
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__, *_SUBMODULES})
