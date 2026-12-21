"""Authenticated local artifact store."""

from agentkit.store._archive import RcloneArchive
from agentkit.store._client import StoreClient, resolve_client_config
from agentkit.store._server import StoreServer, serve
from agentkit.store._storage import LocalStore, StagedBlob
from agentkit.store._tokens import (
    authenticate,
    default_client_config_path,
    issue_token,
    list_tokens,
    load_client_config,
    revoke_token,
    write_client_config,
)
from agentkit.store._types import (
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    ClientConfig,
    StoreError,
    StoreHttpError,
    StoreValidationError,
    SyncResult,
    validate_alias,
)

__all__ = [
    "AliasConflictError",
    "Artifact",
    "ArtifactNotFoundError",
    "ArtifactOwnershipError",
    "ClientConfig",
    "LocalStore",
    "RcloneArchive",
    "StagedBlob",
    "StoreClient",
    "StoreError",
    "StoreHttpError",
    "StoreServer",
    "StoreValidationError",
    "SyncResult",
    "authenticate",
    "default_client_config_path",
    "issue_token",
    "list_tokens",
    "load_client_config",
    "resolve_client_config",
    "revoke_token",
    "serve",
    "validate_alias",
    "write_client_config",
]
