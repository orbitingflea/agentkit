"""Command-line interface for agentkit doc."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentkit.doc._check import check_repo
from agentkit.doc._config import (
    default_state_dir,
    load_config,
    resolve_single_repo,
    select_repos,
)
from agentkit.doc._git import (
    ensure_git_repo,
    head_sha,
    inspect_repo_status,
    resolve_commit,
    resolve_repo_folder,
)
from agentkit.doc._patrol import run_incremental_patrol, run_refresh_patrol
from agentkit.doc._state import load_state, record_folder_visit, set_checkpoint
from agentkit.doc._types import DocError, RepoCheckResult, RepoStatus


def _add_common_args(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    cfg_kwargs: dict[str, Any] = {
        "help": "Path to config.toml (defaults to ~/.config/agentkit-doc/config.toml)."
    }
    state_kwargs: dict[str, Any] = {
        "help": "State directory (defaults to ~/.local/state/agentkit-doc)."
    }
    if suppress:
        cfg_kwargs["default"] = argparse.SUPPRESS
        state_kwargs["default"] = argparse.SUPPRESS
    parser.add_argument("--config", dest="config_path", **cfg_kwargs)
    parser.add_argument("--state-dir", dest="state_dir", **state_kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit doc",
        description="Manage standalone OKF v0.2 documentation repositories.",
    )
    _add_common_args(parser, suppress=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    check_p = sub.add_parser("check", help="Run deterministic OKF v0.2 checks.")
    _add_common_args(check_p, suppress=True)
    check_p.add_argument("--repo", help="Check only the named repository.")
    check_p.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    status_p = sub.add_parser(
        "status",
        help="Show checkpoint, unconfirmed edits, and oldest-unvisited folder.",
    )
    _add_common_args(status_p, suppress=True)
    status_p.add_argument("--repo", help="Show status only for the named repository.")
    status_p.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    ckpt_p = sub.add_parser(
        "checkpoint", help="Advance recorded checkpoint to HEAD or a commit."
    )
    _add_common_args(ckpt_p, suppress=True)
    ckpt_p.add_argument(
        "--repo", help="Update checkpoint only for the named repository."
    )
    ckpt_p.add_argument("--commit", help="Commit reference to record instead of HEAD.")
    ckpt_p.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    visit_p = sub.add_parser(
        "mark-visited", help="Record current UTC visit timestamp for a folder."
    )
    _add_common_args(visit_p, suppress=True)
    visit_p.add_argument(
        "folder", help="Repository-relative folder path ('.' for root)."
    )
    visit_p.add_argument("--repo", help="Target repository name.")
    visit_p.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    patrol_p = sub.add_parser(
        "patrol", help="Run incremental or folder-refresh patrol."
    )
    _add_common_args(patrol_p, suppress=True)
    patrol_sub = patrol_p.add_subparsers(dest="patrol_cmd", required=True)

    inc_p = patrol_sub.add_parser(
        "incremental", help="Review unconfirmed edits since the recorded checkpoint."
    )
    _add_common_args(inc_p, suppress=True)
    inc_p.add_argument("--repo", help="Patrol only the named repository.")
    inc_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rendered prompt without invoking an agent.",
    )

    ref_p = patrol_sub.add_parser(
        "refresh", help="Refresh the oldest-unvisited folder (or a specified folder)."
    )
    _add_common_args(ref_p, suppress=True)
    ref_p.add_argument(
        "--repo", help="Select a folder only within the named repository."
    )
    ref_p.add_argument(
        "--folder", help="Refresh this specific folder instead of oldest-unvisited."
    )
    ref_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rendered prompt without invoking an agent.",
    )

    return parser


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _resolve_paths(args: argparse.Namespace) -> tuple[Path | None, Path, Path | None]:
    config_arg = (
        Path(args.config_path).expanduser().resolve() if args.config_path else None
    )
    state_dir_arg = (
        Path(args.state_dir).expanduser().resolve() if args.state_dir else None
    )
    state_dir = state_dir_arg if state_dir_arg is not None else default_state_dir()
    return config_arg, state_dir, state_dir_arg


def _check_result_dict(res: RepoCheckResult) -> dict[str, Any]:
    return {
        "repo": res.repo,
        "path": str(res.path),
        "checked_files": res.checked_files,
        "ok": res.ok,
        "issues": [
            {"file": issue.file, "code": issue.code, "message": issue.message}
            for issue in res.issues
        ],
    }


def _status_dict(st: RepoStatus) -> dict[str, Any]:
    return {
        "repo": st.repo,
        "path": str(st.path),
        "head": st.head,
        "checkpoint": st.checkpoint,
        "has_unconfirmed": st.has_unconfirmed,
        "checkpoint_missing": st.checkpoint_missing,
        "checkpoint_diverged": st.checkpoint_diverged,
        "unconfirmed_commits": [
            {"sha": commit.sha, "subject": commit.subject}
            for commit in st.unconfirmed_commits
        ],
        "dirty": bool(st.dirty_files),
        "dirty_files": list(st.dirty_files),
        "folders": list(st.folders),
        "oldest_unvisited_folder": st.oldest_unvisited_folder,
        "oldest_unvisited_at": st.oldest_unvisited_at,
    }


def _cmd_check(args: argparse.Namespace) -> int:
    config_arg, _, _ = _resolve_paths(args)
    config = load_config(config_arg)
    repos = select_repos(config, args.repo)
    results = [check_repo(repo) for repo in repos]
    all_ok = all(res.ok for res in results)
    if args.as_json:
        _print_json({"ok": all_ok, "repos": [_check_result_dict(r) for r in results]})
        return 0 if all_ok else 1
    for res in results:
        if res.ok:
            print(f"{res.repo}: ok ({res.checked_files} files)")
        else:
            for issue in res.issues:
                print(f"{res.repo}:{issue.file}: {issue.message}", file=sys.stderr)
    return 0 if all_ok else 1


def _cmd_status(args: argparse.Namespace) -> int:
    config_arg, state_dir, _ = _resolve_paths(args)
    config = load_config(config_arg)
    state = load_state(state_dir)
    repos = select_repos(config, args.repo)
    statuses = [inspect_repo_status(repo, state.repos.get(repo.name)) for repo in repos]
    if args.as_json:
        _print_json({"repos": [_status_dict(st) for st in statuses]})
        return 0
    if not statuses:
        print("no repositories configured")
        return 0
    for st in statuses:
        ckpt = st.checkpoint[:12] if st.checkpoint else "none"
        head = st.head[:12] if st.head else "none"
        oldest = (
            f"{st.oldest_unvisited_folder} ({st.oldest_unvisited_at or 'never'})"
            if st.oldest_unvisited_folder is not None
            else "none"
        )
        flags: list[str] = []
        if st.unconfirmed_commits:
            flags.append(f"{len(st.unconfirmed_commits)} unconfirmed commits")
        if st.dirty_files:
            flags.append(f"{len(st.dirty_files)} dirty")
        if st.checkpoint_missing:
            flags.append("checkpoint missing")
        elif st.checkpoint_diverged:
            flags.append("checkpoint diverged")
        state_text = ", ".join(flags) if flags else "clean"
        print(
            f"{st.repo}  checkpoint={ckpt}  head={head}  {state_text}  oldest_folder={oldest}"
        )
    return 0


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    config_arg, state_dir, _ = _resolve_paths(args)
    config = load_config(config_arg)
    if args.commit is not None:
        repos = [resolve_single_repo(config, args.repo, context="checkpoint --commit")]
    else:
        repos = select_repos(config, args.repo)
        if not repos:
            raise DocError("no repositories configured")

    updated: list[dict[str, str]] = []
    for repo in repos:
        resolved = ensure_git_repo(repo.path)
        if args.commit is not None:
            sha = resolve_commit(resolved, args.commit)
        else:
            sha = head_sha(resolved)
            if sha is None:
                raise DocError(f"repository {repo.name!r} has no commits yet")
        set_checkpoint(state_dir, repo.name, sha)
        updated.append({"repo": repo.name, "checkpoint": sha})

    if args.as_json:
        _print_json({"updated": updated})
    else:
        for row in updated:
            print(f"{row['repo']}: checkpoint={row['checkpoint']}")
    return 0


def _cmd_mark_visited(args: argparse.Namespace) -> int:
    config_arg, state_dir, _ = _resolve_paths(args)
    config = load_config(config_arg)
    repo = resolve_single_repo(config, args.repo, context="mark-visited")
    resolved = ensure_git_repo(repo.path)
    normalized = resolve_repo_folder(resolved, args.folder)
    folder, stamp = record_folder_visit(state_dir, repo.name, normalized)
    if args.as_json:
        _print_json({"repo": repo.name, "folder": folder, "visited_at": stamp})
    else:
        print(f"{repo.name}: visited {folder} at {stamp}")
    return 0


def _cmd_patrol_incremental(args: argparse.Namespace) -> int:
    config_arg, state_dir, state_dir_arg = _resolve_paths(args)
    config = load_config(config_arg)
    results = run_incremental_patrol(
        config,
        state_dir,
        repo_name=args.repo,
        dry_run=args.dry_run,
        config_arg=config_arg,
        state_dir_arg=state_dir_arg,
    )
    if not results:
        return 0
    if args.dry_run:
        for idx, res in enumerate(results):
            if idx:
                print()
            print(res.prompt)
        return 0
    exit_code = 0
    for res in results:
        if not res.ok:
            print(
                f"agentkit doc patrol incremental ({res.repo}): {res.error_kind}: {res.error_message}",
                file=sys.stderr,
            )
            exit_code = 1
        elif res.reply:
            print(res.reply)
    return exit_code


def _cmd_patrol_refresh(args: argparse.Namespace) -> int:
    config_arg, state_dir, state_dir_arg = _resolve_paths(args)
    config = load_config(config_arg)
    result = run_refresh_patrol(
        config,
        state_dir,
        repo_name=args.repo,
        folder=args.folder,
        dry_run=args.dry_run,
        config_arg=config_arg,
        state_dir_arg=state_dir_arg,
    )
    if result is None:
        return 0
    if args.dry_run:
        print(result.prompt)
        return 0
    if not result.ok:
        print(
            f"agentkit doc patrol refresh ({result.repo} {result.folder}): {result.error_kind}: {result.error_message}",
            file=sys.stderr,
        )
        return 1
    if result.reply:
        print(result.reply)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for agentkit doc."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "check":
            return _cmd_check(args)
        if args.cmd == "status":
            return _cmd_status(args)
        if args.cmd == "checkpoint":
            return _cmd_checkpoint(args)
        if args.cmd == "mark-visited":
            return _cmd_mark_visited(args)
        if args.cmd == "patrol":
            if args.patrol_cmd == "incremental":
                return _cmd_patrol_incremental(args)
            if args.patrol_cmd == "refresh":
                return _cmd_patrol_refresh(args)
    except DocError as exc:
        print(f"agentkit doc: {exc}", file=sys.stderr)
        return 2
    return 2
