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
from agentkit.store._transcript import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
    decode_stored_transcript,
    fetch_transcript_view,
)
from agentkit.store._transcript_sync import (
    TranscriptSyncResult,
    default_transcript_sync_state_path,
    sync_jsonl_transcripts,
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
    "JSONL_TRANSCRIPT_CONTENT_TYPE",
    "T3_TRANSCRIPT_CONTENT_TYPE",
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
    "TranscriptSyncResult",
    "authenticate",
    "decode_stored_transcript",
    "default_client_config_path",
    "default_transcript_sync_state_path",
    "fetch_transcript_view",
    "issue_token",
    "list_tokens",
    "load_client_config",
    "resolve_client_config",
    "revoke_token",
    "serve",
    "sync_jsonl_transcripts",
    "validate_alias",
    "write_client_config",
]
