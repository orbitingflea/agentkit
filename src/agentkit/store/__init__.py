"""Authenticated artifact store with optional cold-archive tiering."""

from agentkit.store._archive import ColdArchive, RcloneArchive
from agentkit.store._client import StoreClient, resolve_client_config
from agentkit.store._server import StoreServer, serve
from agentkit.store._storage import (
    ColdSyncReport,
    LocalStore,
    StagedBlob,
    restore_catalog,
)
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
    Artifact,
    ClientConfig,
    StoreError,
    StoreHttpError,
)

__all__ = [
    "Artifact",
    "ClientConfig",
    "ColdArchive",
    "ColdSyncReport",
    "LocalStore",
    "RcloneArchive",
    "StagedBlob",
    "StoreClient",
    "StoreError",
    "StoreHttpError",
    "StoreServer",
    "authenticate",
    "default_client_config_path",
    "issue_token",
    "list_tokens",
    "load_client_config",
    "resolve_client_config",
    "restore_catalog",
    "revoke_token",
    "serve",
    "write_client_config",
]
