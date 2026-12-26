"""Manage standalone OKF v0.2 documentation repositories."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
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
        collect_unconfirmed_diff,
        discover_folders,
        inspect_repo_status,
        list_folder_markdown_files,
        list_markdown_files,
        select_global_oldest_unvisited,
        select_oldest_unvisited,
    )
    from agentkit.doc._init import InitResult, init_repo
    from agentkit.doc._patrol import (
        ORGANIZER_ENV_VAR,
        PatrolRunResult,
        build_incremental_prompt,
        build_refresh_prompt,
        run_patrol_incremental,
        run_patrol_refresh,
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
    from agentkit.doc._sync import SyncResult, ensure_private_remote, sync_repo

_EXPORTS = {
    "CheckIssue": "._check",
    "RepoCheckResult": "._check",
    "check_page": "._check",
    "check_repo": "._check",
    "ENV_CONFIG": "._config",
    "ENV_STATE_DIR": "._config",
    "ConfigError": "._config",
    "DocConfig": "._config",
    "DocError": "._config",
    "PatrolConfig": "._config",
    "RepoConfig": "._config",
    "default_config_path": "._config",
    "default_state_dir": "._config",
    "load_config": "._config",
    "CommitSummary": "._git",
    "RepoStatus": "._git",
    "collect_unconfirmed_diff": "._git",
    "discover_folders": "._git",
    "inspect_repo_status": "._git",
    "list_folder_markdown_files": "._git",
    "list_markdown_files": "._git",
    "select_global_oldest_unvisited": "._git",
    "select_oldest_unvisited": "._git",
    "InitResult": "._init",
    "init_repo": "._init",
    "ORGANIZER_ENV_VAR": "._patrol",
    "PatrolRunResult": "._patrol",
    "build_incremental_prompt": "._patrol",
    "build_refresh_prompt": "._patrol",
    "run_patrol_incremental": "._patrol",
    "run_patrol_refresh": "._patrol",
    "DocState": "._state",
    "RepoState": "._state",
    "load_state": "._state",
    "normalize_folder": "._state",
    "record_folder_visit": "._state",
    "set_checkpoint": "._state",
    "set_checkpoints": "._state",
    "SyncResult": "._sync",
    "ensure_private_remote": "._sync",
    "sync_repo": "._sync",
}

__all__ = [
    "ENV_CONFIG",
    "ENV_STATE_DIR",
    "ORGANIZER_ENV_VAR",
    "CheckIssue",
    "CommitSummary",
    "ConfigError",
    "DocConfig",
    "DocError",
    "DocState",
    "InitResult",
    "PatrolConfig",
    "PatrolRunResult",
    "RepoCheckResult",
    "RepoConfig",
    "RepoState",
    "RepoStatus",
    "SyncResult",
    "build_incremental_prompt",
    "build_refresh_prompt",
    "check_page",
    "check_repo",
    "collect_unconfirmed_diff",
    "default_config_path",
    "default_state_dir",
    "discover_folders",
    "ensure_private_remote",
    "init_repo",
    "inspect_repo_status",
    "list_folder_markdown_files",
    "list_markdown_files",
    "load_config",
    "load_state",
    "normalize_folder",
    "record_folder_visit",
    "run_patrol_incremental",
    "run_patrol_refresh",
    "select_global_oldest_unvisited",
    "select_oldest_unvisited",
    "set_checkpoint",
    "set_checkpoints",
    "sync_repo",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__})
