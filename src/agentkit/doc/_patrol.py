"""Incremental and folder-refresh patrol orchestration for agentkit doc."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.doc._config import (
    ConfigError,
    DocConfig,
    DocError,
    PatrolConfig,
    RepoConfig,
    resolve_single_repo,
    select_repos,
)
from agentkit.doc._git import (
    RepoStatus,
    collect_unconfirmed_diff,
    ensure_git_repo,
    inspect_repo_status,
    list_folder_markdown_files,
    resolve_repo_folder,
    select_global_oldest_unvisited,
)
from agentkit.doc._state import load_state

if TYPE_CHECKING:
    from agentkit.agent import CallResult

ORGANIZER_ENV_VAR = "AGENTKIT_MEMORY_ORGANIZER"
_TILDE_RUN_RE = re.compile(r"~+")


def _skill_path() -> object:
    from importlib.resources import files

    return files("agentkit").joinpath("assets/doc/skills/agentkit-doc/SKILL.md")


def agent_run(*args: Any, **kwargs: Any) -> CallResult:
    from agentkit.agent import run as _run

    return _run(*args, **kwargs)


@dataclass(frozen=True, slots=True)
class PatrolRunResult:
    """Result of one incremental or folder-refresh patrol execution."""

    mode: str
    repo: str
    path: Path
    prompt: str
    dry_run: bool
    ok: bool
    target_folder: str | None = None
    call_id: str | None = None
    status: str | None = None
    reply: str | None = None
    error: str | None = None
    ledger_error: str | None = None


def _tilde_fence(text: str) -> str:
    longest = max((len(m.group(0)) for m in _TILDE_RUN_RE.finditer(text)), default=0)
    return "~" * max(3, longest + 1)


def _format_paths(paths: tuple[Path, ...]) -> str:
    return ", ".join(str(p) for p in paths) if paths else "(none)"


def _cli_flags(config_path: Path | None, state_dir: Path | None) -> str:
    parts: list[str] = []
    if config_path is not None:
        parts.append(f"--config {shlex.quote(str(config_path))}")
    if state_dir is not None:
        parts.append(f"--state-dir {shlex.quote(str(state_dir))}")
    return (" " + " ".join(parts)) if parts else ""


def build_incremental_prompt(
    repo: RepoConfig,
    status: RepoStatus,
    *,
    config_path: Path | None = None,
    state_dir: Path | None = None,
) -> str:
    """Render the verbatim incremental patrol prompt for one repository."""
    from agentkit._markdown import render

    diff = collect_unconfirmed_diff(repo, status)
    shown = len(status.unconfirmed_commits)
    total = status.unconfirmed_commit_count
    commit_count = f"{shown} of {total}" if total > shown else str(total)
    commits_text = (
        "\n".join(f"{c.sha[:12]} {c.subject}" for c in status.unconfirmed_commits)
        or "(none)"
    )
    context = render(
        "doc/patrol_context#incremental",
        skill_path=_skill_path(),
        repo_name=repo.name,
        repo_path=str(status.path),
        checkpoint=status.checkpoint or "none",
        head=status.head or "unborn",
        code_roots=_format_paths(repo.code_roots),
        transcript_roots=_format_paths(repo.transcript_roots),
        commit_count=commit_count,
        commits=commits_text,
        dirty_files="\n".join(status.dirty_files) or "(none)",
        fence=_tilde_fence(diff),
        diff=diff,
    )
    check_flags = _cli_flags(config_path, None)
    state_flags = _cli_flags(config_path, state_dir)
    repo_flag = f"--repo {shlex.quote(repo.name)}"
    check_cmd = f"agentkit doc check {repo_flag}{check_flags}"
    checkpoint_cmd = (
        f"agentkit doc checkpoint {repo_flag}"
        f" --commit <reviewed-or-committed-sha>{state_flags}"
    )
    return render(
        "doc/patrol_incremental",
        context=context,
        check_cmd=check_cmd,
        checkpoint_cmd=checkpoint_cmd,
    )


def build_refresh_prompt(
    repo: RepoConfig,
    repo_path: Path,
    target_folder: str,
    last_visited: str | None,
    *,
    config_path: Path | None = None,
    state_dir: Path | None = None,
) -> str:
    """Render the verbatim folder-refresh patrol prompt for one repository folder."""
    from agentkit._markdown import render

    folder_files = list_folder_markdown_files(repo, target_folder)
    context = render(
        "doc/patrol_context#refresh",
        skill_path=_skill_path(),
        repo_name=repo.name,
        repo_path=str(repo_path),
        target_folder=target_folder,
        last_visited=last_visited or "never",
        code_roots=_format_paths(repo.code_roots),
        transcript_archives=_format_paths(repo.transcript_archives),
        folder_files="\n".join(folder_files) or "(none)",
    )
    check_flags = _cli_flags(config_path, None)
    state_flags = _cli_flags(config_path, state_dir)
    repo_flag = f"--repo {shlex.quote(repo.name)}"
    check_cmd = f"agentkit doc check {repo_flag}{check_flags}"
    mark_visited_cmd = f"agentkit doc mark-visited {shlex.quote(target_folder)} {repo_flag}{state_flags}"
    return render(
        "doc/patrol_refresh",
        target_folder=target_folder,
        repo_name=repo.name,
        repo_path=str(repo_path),
        context=context,
        check_cmd=check_cmd,
        mark_visited_cmd=mark_visited_cmd,
    )


def _require_patrol_config(config: DocConfig) -> PatrolConfig:
    if config.patrol is None:
        raise ConfigError("[patrol] section is required in config.toml to run patrols")
    return config.patrol


def _invoke_patrol(
    *,
    mode: str,
    repo: RepoConfig,
    repo_path: Path,
    prompt: str,
    patrol_cfg: PatrolConfig,
    target_folder: str | None = None,
) -> PatrolRunResult:
    from agentkit.agent import (
        AgentKitAgentError,
        FullTools,
        HostWorkspace,
        LaunchConfig,
    )

    tags = {"doc_repo": repo.name, "doc_patrol": mode}
    if target_folder is not None:
        tags["doc_folder"] = target_folder
    try:
        call_res = agent_run(
            prompt,
            config=LaunchConfig(
                runner=patrol_cfg.runner,
                model=patrol_cfg.model,
                effort=patrol_cfg.effort,
                timeout_seconds=patrol_cfg.timeout_seconds,
                extra_env={ORGANIZER_ENV_VAR: "1"},
            ),
            workspace=HostWorkspace(cwd=repo_path),
            tools=FullTools(),
            source=f"doc.patrol.{mode}",
            tags=tags,
        )
    except AgentKitAgentError as exc:
        raise DocError(f"patrol run failed for {repo.name}: {exc}") from exc
    rec = call_res.record
    return PatrolRunResult(
        mode=mode,
        repo=repo.name,
        path=repo_path,
        prompt=prompt,
        dry_run=False,
        ok=rec.ok,
        target_folder=target_folder,
        call_id=rec.call_id,
        status=rec.status,
        reply=rec.reply,
        error=rec.error_message or None,
        ledger_error=call_res.ledger_error,
    )


def run_patrol_incremental(
    config: DocConfig,
    state_dir: Path,
    *,
    repo_name: str | None = None,
    dry_run: bool = False,
    explicit_config_path: Path | None = None,
    explicit_state_dir: Path | None = None,
) -> list[PatrolRunResult]:
    """Run incremental patrol for each selected repository with unconfirmed changes."""
    state = load_state(state_dir)
    repos = select_repos(config, repo_name)
    outcomes: dict[str, PatrolRunResult] = {}
    pending: list[tuple[RepoConfig, RepoStatus]] = []
    for repo in repos:
        try:
            st = inspect_repo_status(repo, state.repos.get(repo.name))
        except DocError as exc:
            outcomes[repo.name] = PatrolRunResult(
                mode="incremental",
                repo=repo.name,
                path=repo.path,
                prompt="",
                dry_run=dry_run,
                ok=False,
                status="error",
                error=str(exc),
            )
            continue
        if st.has_unconfirmed:
            pending.append((repo, st))
    if not pending:
        return [outcomes[r.name] for r in repos if r.name in outcomes]
    patrol_cfg = None if dry_run else _require_patrol_config(config)
    for repo, st in pending:
        try:
            prompt = build_incremental_prompt(
                repo,
                st,
                config_path=explicit_config_path,
                state_dir=explicit_state_dir,
            )
            if dry_run:
                outcomes[repo.name] = PatrolRunResult(
                    mode="incremental",
                    repo=repo.name,
                    path=st.path,
                    prompt=prompt,
                    dry_run=True,
                    ok=True,
                )
            else:
                assert patrol_cfg is not None
                outcomes[repo.name] = _invoke_patrol(
                    mode="incremental",
                    repo=repo,
                    repo_path=st.path,
                    prompt=prompt,
                    patrol_cfg=patrol_cfg,
                )
        except DocError as exc:
            outcomes[repo.name] = PatrolRunResult(
                mode="incremental",
                repo=repo.name,
                path=st.path,
                prompt="",
                dry_run=dry_run,
                ok=False,
                status="error",
                error=str(exc),
            )
    return [outcomes[r.name] for r in repos if r.name in outcomes]


def run_patrol_refresh(
    config: DocConfig,
    state_dir: Path,
    *,
    repo_name: str | None = None,
    folder: str | None = None,
    dry_run: bool = False,
    explicit_config_path: Path | None = None,
    explicit_state_dir: Path | None = None,
) -> PatrolRunResult | None:
    """Run folder-refresh patrol for the selected or globally oldest-unvisited folder."""
    state = load_state(state_dir)
    if folder is not None:
        target_repo = resolve_single_repo(
            config, repo_name, context="patrol refresh --folder"
        )
        target_folder = resolve_repo_folder(target_repo, folder)
        if not list_folder_markdown_files(target_repo, target_folder):
            raise DocError(f"folder {target_folder!r} has no in-scope Markdown pages")
        repo_state = state.repos.get(target_repo.name)
        last_visited = (
            repo_state.folder_visits.get(target_folder) if repo_state else None
        )
    else:
        picked = select_global_oldest_unvisited(select_repos(config, repo_name), state)
        if picked is None:
            return None
        target_repo, target_folder, last_visited = picked

    repo_path = ensure_git_repo(target_repo.path)
    prompt = build_refresh_prompt(
        target_repo,
        repo_path,
        target_folder,
        last_visited,
        config_path=explicit_config_path,
        state_dir=explicit_state_dir,
    )
    if dry_run:
        return PatrolRunResult(
            mode="refresh",
            repo=target_repo.name,
            path=repo_path,
            prompt=prompt,
            dry_run=True,
            ok=True,
            target_folder=target_folder,
        )
    patrol_cfg = _require_patrol_config(config)
    return _invoke_patrol(
        mode="refresh",
        repo=target_repo,
        repo_path=repo_path,
        prompt=prompt,
        patrol_cfg=patrol_cfg,
        target_folder=target_folder,
    )
