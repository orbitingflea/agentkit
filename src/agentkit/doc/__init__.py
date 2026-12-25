"""Manage standalone OKF v0.2 documentation repositories."""

from agentkit.doc._check import CheckIssue, RepoCheckResult, check_page, check_repo
from agentkit.doc._config import (
    ENV_CONFIG,
    ENV_STATE_DIR,
    ConfigError,
    DocConfig,
    DocError,
    PatrolConfig,
    RepoConfig,
    default_config_path,
    default_state_dir,
    load_config,
)
from agentkit.doc._git import (
    CommitSummary,
    RepoStatus,
    discover_folders,
    inspect_repo_status,
    list_markdown_files,
    select_oldest_unvisited,
)
from agentkit.doc._state import (
    DocState,
    RepoState,
    load_state,
    normalize_folder,
    record_folder_visit,
    set_checkpoint,
    set_checkpoints,
)

__all__ = [
    "ENV_CONFIG",
    "ENV_STATE_DIR",
    "CheckIssue",
    "CommitSummary",
    "ConfigError",
    "DocConfig",
    "DocError",
    "DocState",
    "PatrolConfig",
    "RepoCheckResult",
    "RepoConfig",
    "RepoState",
    "RepoStatus",
    "check_page",
    "check_repo",
    "default_config_path",
    "default_state_dir",
    "discover_folders",
    "inspect_repo_status",
    "list_markdown_files",
    "load_config",
    "load_state",
    "normalize_folder",
    "record_folder_visit",
    "select_oldest_unvisited",
    "set_checkpoint",
    "set_checkpoints",
]
