"""Incremental and folder-refresh patrol rendering and execution."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from agentkit import agent
from agentkit._markdown import render
from agentkit.agent import CallResult, FullTools, HostWorkspace, LaunchConfig
from agentkit.doc._config import resolve_single_repo, select_repos
from agentkit.doc._git import (
    collect_unconfirmed_diff,
    ensure_git_repo,
    inspect_repo_status,
    list_folder_markdown_files,
    resolve_repo_folder,
    select_global_oldest_unvisited,
)
from agentkit.doc._state import load_state
from agentkit.doc._types import (
    DEFAULT_MAX_CONTEXT_CHARS,
    ORGANIZER_ENV_VAR,
    ConfigError,
    DocConfig,
    PatrolConfig,
    PatrolRunResult,
    RepoConfig,
    RepoStatus,
)

AgentRunFn = Callable[..., CallResult]


def build_check_cmd(repo_name: str, *, config_arg: Path | None = None) -> str:
    """Format the exact CLI check command passed into patrol prompts."""
    parts = ["agentkit", "doc", "check", "--repo", repo_name]
    if config_arg is not None:
        parts.extend(["--config", str(config_arg)])
    return shlex.join(parts)


def build_checkpoint_cmd(
    repo_name: str,
    *,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
) -> str:
    """Format the exact CLI checkpoint command passed into incremental patrol prompts."""
    parts = ["agentkit", "doc", "checkpoint", "--repo", repo_name]
    if config_arg is not None:
        parts.extend(["--config", str(config_arg)])
    if state_dir_arg is not None:
        parts.extend(["--state-dir", str(state_dir_arg)])
    return shlex.join(parts)


def build_mark_visited_cmd(
    repo_name: str,
    folder: str,
    *,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
) -> str:
    """Format the exact CLI mark-visited command passed into refresh patrol prompts."""
    parts = ["agentkit", "doc", "mark-visited", folder, "--repo", repo_name]
    if config_arg is not None:
        parts.extend(["--config", str(config_arg)])
    if state_dir_arg is not None:
        parts.extend(["--state-dir", str(state_dir_arg)])
    return shlex.join(parts)


def _render_code_section(heading: str, values: tuple[str, ...] | list[str]) -> str:
    items = "\n".join(
        render("doc/patrol_context#code_item", value=val) for val in values
    )
    return render("doc/patrol_context#section_list", heading=heading, items=items)


def _append_configured_roots(blocks: list[str], repo: RepoConfig) -> None:
    if repo.code_roots:
        blocks.append(
            _render_code_section("Code roots", [str(p) for p in repo.code_roots])
        )
    if repo.transcript_roots:
        blocks.append(
            _render_code_section(
                "Transcript roots", [str(p) for p in repo.transcript_roots]
            )
        )
    if repo.transcript_archives:
        blocks.append(
            _render_code_section(
                "Transcript archives", [str(p) for p in repo.transcript_archives]
            )
        )


def render_incremental_prompt(
    repo: RepoConfig,
    status: RepoStatus,
    *,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Render the incremental patrol prompt for one repository with unconfirmed edits."""
    blocks: list[str] = [
        render(
            "doc/patrol_context#incremental_header",
            repo_name=repo.name,
            repo_path=str(status.path),
            checkpoint=status.checkpoint or "none",
            head=status.head or "none",
        )
    ]
    if status.checkpoint_missing:
        blocks.append(
            render(
                "doc/patrol_context#checkpoint_note",
                note="Recorded checkpoint commit is not present in repository history.",
            )
        )
    elif status.checkpoint_diverged:
        blocks.append(
            render(
                "doc/patrol_context#checkpoint_note",
                note="Recorded checkpoint is not an ancestor of current HEAD.",
            )
        )

    _append_configured_roots(blocks, repo)

    if status.unconfirmed_commits:
        commit_items = "\n".join(
            render(
                "doc/patrol_context#commit_item",
                sha=commit.sha[:12],
                subject=commit.subject,
            )
            for commit in status.unconfirmed_commits
        )
        blocks.append(
            render(
                "doc/patrol_context#section_list",
                heading="Unconfirmed commits",
                items=commit_items,
            )
        )

    if status.dirty_files:
        blocks.append(
            _render_code_section("Working tree changes", list(status.dirty_files))
        )

    diff_text, untracked_files, truncated, total_chars = collect_unconfirmed_diff(
        repo, status, max_chars=max_context_chars
    )
    if diff_text:
        blocks.append(render("doc/patrol_context#diff_block", diff=diff_text))
    for rel, content in untracked_files:
        blocks.append(
            render("doc/patrol_context#untracked_file", path=rel, content=content)
        )
    if truncated:
        shown = len(diff_text) + sum(len(body) for _, body in untracked_files)
        blocks.append(
            render(
                "doc/patrol_context#truncation_note",
                shown=shown,
                total=total_chars,
                repo_path=str(status.path),
            )
        )

    return render(
        "doc/patrol_incremental",
        context="\n\n".join(blocks),
        check_cmd=build_check_cmd(repo.name, config_arg=config_arg),
        checkpoint_cmd=build_checkpoint_cmd(
            repo.name, config_arg=config_arg, state_dir_arg=state_dir_arg
        ),
    )


def render_refresh_prompt(
    repo: RepoConfig,
    folder: str,
    last_visited: str | None,
    *,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
) -> str:
    """Render the folder-refresh patrol prompt for one repository and folder."""
    resolved = ensure_git_repo(repo.path)
    normalized = resolve_repo_folder(resolved, folder)
    md_files = list_folder_markdown_files(resolved, normalized)

    blocks: list[str] = [
        render(
            "doc/patrol_context#refresh_header",
            repo_name=repo.name,
            repo_path=str(resolved),
            target_folder=normalized,
            last_visited=last_visited or "never",
        )
    ]
    if md_files:
        blocks.append(_render_code_section("Markdown files in folder", list(md_files)))
    _append_configured_roots(blocks, repo)

    return render(
        "doc/patrol_refresh",
        target_folder=normalized,
        repo_name=repo.name,
        repo_path=str(resolved),
        context="\n\n".join(blocks),
        check_cmd=build_check_cmd(repo.name, config_arg=config_arg),
        mark_visited_cmd=build_mark_visited_cmd(
            repo.name,
            normalized,
            config_arg=config_arg,
            state_dir_arg=state_dir_arg,
        ),
    )


def _require_patrol_config(config: DocConfig) -> PatrolConfig:
    if config.patrol is None:
        raise ConfigError(
            "[patrol] runner and model must be configured in config.toml to invoke patrol"
        )
    return config.patrol


def _invoke_patrol(
    patrol: PatrolConfig,
    repo: RepoConfig,
    mode: Literal["incremental", "refresh"],
    prompt: str,
    *,
    folder: str | None,
    run_fn: AgentRunFn | None = None,
) -> PatrolRunResult:
    resolved = ensure_git_repo(repo.path)
    launch = LaunchConfig(
        runner=patrol.runner,
        model=patrol.model,
        effort=patrol.effort,
        timeout_seconds=patrol.timeout_seconds,
        extra_env={ORGANIZER_ENV_VAR: "1"},
    )
    tags = {"mode": mode, "repo": repo.name}
    if folder is not None:
        tags["folder"] = folder
    caller = agent.run if run_fn is None else run_fn
    call_res = caller(
        prompt,
        config=launch,
        workspace=HostWorkspace(cwd=resolved, writable=True),
        tools=FullTools(),
        source="agentkit-doc",
        tags=tags,
        ledger_path=agent.default_ledger_path(),
    )
    record = call_res.record
    return PatrolRunResult(
        repo=repo.name,
        mode=mode,
        folder=folder,
        prompt=prompt,
        invoked=True,
        ok=record.ok,
        error_kind=record.error_kind,
        error_message=record.error_message,
        reply=record.reply,
    )


def run_incremental_patrol(
    config: DocConfig,
    state_dir: Path,
    *,
    repo_name: str | None = None,
    dry_run: bool = False,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
    run_fn: AgentRunFn | None = None,
) -> list[PatrolRunResult]:
    """Run incremental patrol for each selected repository with unconfirmed changes."""
    repos = select_repos(config, repo_name)
    state = load_state(state_dir)
    pending: list[tuple[RepoConfig, RepoStatus]] = []
    for repo in repos:
        status = inspect_repo_status(repo, state.repos.get(repo.name))
        if status.has_unconfirmed:
            pending.append((repo, status))
    if not pending:
        return []

    patrol_cfg = None if dry_run else _require_patrol_config(config)
    results: list[PatrolRunResult] = []
    for repo, status in pending:
        prompt = render_incremental_prompt(
            repo,
            status,
            config_arg=config_arg,
            state_dir_arg=state_dir_arg,
        )
        if dry_run:
            results.append(
                PatrolRunResult(
                    repo=repo.name,
                    mode="incremental",
                    folder=None,
                    prompt=prompt,
                    invoked=False,
                    ok=True,
                )
            )
            continue
        assert patrol_cfg is not None
        results.append(
            _invoke_patrol(
                patrol_cfg,
                repo,
                "incremental",
                prompt,
                folder=None,
                run_fn=run_fn,
            )
        )
    return results


def run_refresh_patrol(
    config: DocConfig,
    state_dir: Path,
    *,
    repo_name: str | None = None,
    folder: str | None = None,
    dry_run: bool = False,
    config_arg: Path | None = None,
    state_dir_arg: Path | None = None,
    run_fn: AgentRunFn | None = None,
) -> PatrolRunResult | None:
    """Run folder-refresh patrol for the selected or single oldest-unvisited folder."""
    state = load_state(state_dir)
    if folder is not None:
        target_repo = resolve_single_repo(
            config, repo_name, context="patrol refresh --folder"
        )
        resolved = ensure_git_repo(target_repo.path)
        target_folder = resolve_repo_folder(resolved, folder)
        repo_state = state.repos.get(target_repo.name)
        last_visited = (
            repo_state.folder_visits.get(target_folder)
            if repo_state is not None
            else None
        )
    else:
        repos = select_repos(config, repo_name)
        picked = select_global_oldest_unvisited(repos, state)
        if picked is None:
            return None
        target_repo, target_folder, last_visited = picked

    prompt = render_refresh_prompt(
        target_repo,
        target_folder,
        last_visited,
        config_arg=config_arg,
        state_dir_arg=state_dir_arg,
    )
    if dry_run:
        return PatrolRunResult(
            repo=target_repo.name,
            mode="refresh",
            folder=target_folder,
            prompt=prompt,
            invoked=False,
            ok=True,
        )
    patrol_cfg = _require_patrol_config(config)
    return _invoke_patrol(
        patrol_cfg,
        target_repo,
        "refresh",
        prompt,
        folder=target_folder,
        run_fn=run_fn,
    )
