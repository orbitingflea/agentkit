"""Command-line interface for agentkit doc."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentkit.doc._git import RepoStatus
    from agentkit.doc._patrol import PatrolRunResult


def _add_common_args(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    cfg: dict[str, Any] = {"help": "Path to config.toml."}
    state: dict[str, Any] = {"help": "State directory for state.json."}
    if suppress:
        cfg["default"] = argparse.SUPPRESS
        state["default"] = argparse.SUPPRESS
    parser.add_argument("--config", dest="config_path", **cfg)
    parser.add_argument("--state-dir", dest="state_dir", **state)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit doc",
        description="Manage standalone OKF v0.2 documentation repositories.",
    )
    _add_common_args(parser, suppress=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    init_p = sub.add_parser(
        "init", help="Create or clone configured repositories and their links."
    )
    _add_common_args(init_p, suppress=True)
    init_p.add_argument("--repo", help="Initialize only the named repository.")
    init_p.add_argument("--json", dest="as_json", action="store_true")

    sync_p = sub.add_parser(
        "sync", help="Commit, merge, and push changes to the private Git remote."
    )
    _add_common_args(sync_p, suppress=True)
    sync_p.add_argument("--repo", help="Sync only the named repository.")
    sync_p.add_argument("--json", dest="as_json", action="store_true")

    check_p = sub.add_parser("check", help="Run deterministic OKF v0.2 lint checks.")
    _add_common_args(check_p, suppress=True)
    check_p.add_argument("--repo", help="Check only the named repository.")
    check_p.add_argument("--json", dest="as_json", action="store_true")

    status_p = sub.add_parser("status", help="Show checkpoint and folder-visit status.")
    _add_common_args(status_p, suppress=True)
    status_p.add_argument("--repo", help="Show status only for the named repository.")
    status_p.add_argument("--json", dest="as_json", action="store_true")

    ckpt_p = sub.add_parser(
        "checkpoint", help="Advance checkpoint to HEAD or a commit."
    )
    _add_common_args(ckpt_p, suppress=True)
    ckpt_p.add_argument(
        "--repo", help="Update checkpoint only for the named repository."
    )
    ckpt_p.add_argument("--commit", help="Commit reference to record instead of HEAD.")
    ckpt_p.add_argument("--json", dest="as_json", action="store_true")

    visit_p = sub.add_parser(
        "mark-visited", help="Record current UTC visit timestamp for a folder."
    )
    _add_common_args(visit_p, suppress=True)
    visit_p.add_argument(
        "folder", help="Repository-relative folder path ('.' for root)."
    )
    visit_p.add_argument("--repo", help="Target repository name.")
    visit_p.add_argument("--json", dest="as_json", action="store_true")

    patrol_p = sub.add_parser("patrol", help="Run incremental or refresh doc patrol.")
    _add_common_args(patrol_p, suppress=True)
    patrol_sub = patrol_p.add_subparsers(dest="patrol_cmd", required=True)

    inc_p = patrol_sub.add_parser(
        "incremental", help="Review unconfirmed edits since the last checkpoint."
    )
    _add_common_args(inc_p, suppress=True)
    inc_p.add_argument("--repo", help="Patrol only the named repository.")
    inc_p.add_argument(
        "--dry-run", action="store_true", help="Render prompt without running an agent."
    )
    inc_p.add_argument("--json", dest="as_json", action="store_true")

    ref_p = patrol_sub.add_parser(
        "refresh", help="Refresh the single oldest-unvisited folder."
    )
    _add_common_args(ref_p, suppress=True)
    ref_p.add_argument("--repo", help="Refresh only within the named repository.")
    ref_p.add_argument(
        "--folder", help="Specific folder to refresh instead of oldest-unvisited."
    )
    ref_p.add_argument(
        "--dry-run", action="store_true", help="Render prompt without running an agent."
    )
    ref_p.add_argument("--json", dest="as_json", action="store_true")
    return parser


def _resolve_paths(args: argparse.Namespace) -> tuple[Path | None, Path]:
    from agentkit.doc._config import default_state_dir

    cfg = Path(args.config_path).expanduser().resolve() if args.config_path else None
    state = (
        Path(args.state_dir).expanduser().resolve()
        if args.state_dir
        else default_state_dir()
    )
    return cfg, state


def _status_dict(st: RepoStatus) -> dict[str, Any]:
    return {
        "repo": st.repo,
        "path": str(st.path),
        "head": st.head,
        "checkpoint": st.checkpoint,
        "has_unconfirmed": st.has_unconfirmed,
        "checkpoint_missing": st.checkpoint_missing,
        "checkpoint_diverged": st.checkpoint_diverged,
        "unconfirmed_commit_count": st.unconfirmed_commit_count,
        "unconfirmed_commits": [
            {"sha": c.sha, "subject": c.subject} for c in st.unconfirmed_commits
        ],
        "dirty": bool(st.dirty_files),
        "dirty_files": list(st.dirty_files),
        "folders": list(st.folders),
        "oldest_unvisited_folder": st.oldest_unvisited_folder,
        "oldest_unvisited_at": st.oldest_unvisited_at,
    }


def _cmd_init(args: argparse.Namespace) -> int:
    from agentkit.doc._config import load_config, select_repos
    from agentkit.doc._init import init_repo

    cfg_path, _ = _resolve_paths(args)
    repos = select_repos(load_config(cfg_path), args.repo)
    rows = [
        {"repo": r.repo, "path": str(r.path), "status": r.status}
        for r in map(init_repo, repos)
    ]
    if args.as_json:
        print(json.dumps({"repos": rows}, indent=2, sort_keys=True))
    else:
        for row in rows:
            print(f"{row['repo']}: {row['status']} {row['path']}")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    from agentkit.doc._config import DocError, load_config, select_repos
    from agentkit.doc._sync import sync_repo

    cfg_path, _ = _resolve_paths(args)
    rows: list[dict[str, Any]] = []
    for repo in select_repos(load_config(cfg_path), args.repo):
        try:
            result = sync_repo(repo)
        except DocError as exc:
            rows.append({"repo": repo.name, "status": "failed", "error": str(exc)})
        else:
            rows.append(
                {"repo": repo.name, "status": result.status, "head": result.head}
            )
    ok = all(row["status"] != "failed" for row in rows)
    if args.as_json:
        print(json.dumps({"ok": ok, "repos": rows}, indent=2, sort_keys=True))
        return 0 if ok else 1
    for row in rows:
        if row["status"] == "failed":
            print(f"agentkit doc: {row['repo']}: {row['error']}", file=sys.stderr)
        else:
            print(f"{row['repo']}: {row['status']}")
    return 0 if ok else 1


def _cmd_check(args: argparse.Namespace) -> int:
    from agentkit.doc._check import check_repo
    from agentkit.doc._config import load_config, select_repos

    cfg_path, _ = _resolve_paths(args)
    config = load_config(cfg_path)
    results = [check_repo(r) for r in select_repos(config, args.repo)]
    all_ok = all(r.ok for r in results)
    if args.as_json:
        payload = {
            "ok": all_ok,
            "repos": [
                {
                    "repo": r.repo,
                    "path": str(r.path),
                    "checked_files": r.checked_files,
                    "ok": r.ok,
                    "issues": [
                        {"file": i.file, "code": i.code, "message": i.message}
                        for i in r.issues
                    ],
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if all_ok else 1
    for r in results:
        if r.ok:
            print(f"{r.repo}: ok ({r.checked_files} files)")
        else:
            for issue in r.issues:
                print(f"{r.repo}:{issue.file}: [{issue.code}] {issue.message}")
    return 0 if all_ok else 1


def _cmd_status(args: argparse.Namespace) -> int:
    from agentkit.doc._config import load_config, select_repos
    from agentkit.doc._git import inspect_repo_status
    from agentkit.doc._state import load_state

    cfg_path, state_dir = _resolve_paths(args)
    config = load_config(cfg_path)
    state = load_state(state_dir)
    statuses = [
        inspect_repo_status(r, state.repos.get(r.name))
        for r in select_repos(config, args.repo)
    ]
    if args.as_json:
        print(
            json.dumps(
                {"repos": [_status_dict(s) for s in statuses]}, indent=2, sort_keys=True
            )
        )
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
        if st.unconfirmed_commit_count:
            noun = "commit" if st.unconfirmed_commit_count == 1 else "commits"
            flags.append(f"{st.unconfirmed_commit_count} unconfirmed {noun}")
        if st.dirty_files:
            flags.append(f"{len(st.dirty_files)} dirty")
        if st.checkpoint_missing:
            flags.append("checkpoint missing")
        elif st.checkpoint_diverged:
            flags.append("checkpoint diverged")
        elif st.has_unconfirmed and not flags:
            flags.append("unconfirmed")
        print(
            f"{st.repo}  checkpoint={ckpt}  head={head}  {', '.join(flags) or 'clean'}  oldest_folder={oldest}"
        )
    return 0


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    from agentkit.doc._config import (
        DocError,
        load_config,
        resolve_single_repo,
        select_repos,
    )
    from agentkit.doc._git import ensure_git_repo, head_sha, resolve_commit
    from agentkit.doc._state import set_checkpoints

    cfg_path, state_dir = _resolve_paths(args)
    config = load_config(cfg_path)
    repos = (
        [resolve_single_repo(config, args.repo, context="checkpoint --commit")]
        if args.commit is not None
        else select_repos(config, args.repo)
    )
    if not repos:
        raise DocError("no repositories configured")
    resolved_updates: dict[str, str] = {}
    for repo in repos:
        resolved = ensure_git_repo(repo.path)
        sha = (
            resolve_commit(resolved, args.commit)
            if args.commit is not None
            else head_sha(resolved)
        )
        if sha is None:
            raise DocError(f"repository {repo.name!r} has no commits yet")
        resolved_updates[repo.name] = sha
    set_checkpoints(state_dir, resolved_updates)
    updated = [
        {"repo": name, "checkpoint": sha} for name, sha in resolved_updates.items()
    ]
    if args.as_json:
        print(json.dumps({"updated": updated}, indent=2, sort_keys=True))
    else:
        for row in updated:
            print(f"{row['repo']}: checkpoint={row['checkpoint']}")
    return 0


def _cmd_mark_visited(args: argparse.Namespace) -> int:
    from agentkit.doc._config import load_config, resolve_single_repo
    from agentkit.doc._git import resolve_repo_folder
    from agentkit.doc._state import record_folder_visit

    cfg_path, state_dir = _resolve_paths(args)
    config = load_config(cfg_path)
    repo = resolve_single_repo(config, args.repo, context="mark-visited")
    normalized = resolve_repo_folder(repo, args.folder)
    folder, stamp = record_folder_visit(state_dir, repo.name, normalized)
    if args.as_json:
        print(
            json.dumps(
                {"repo": repo.name, "folder": folder, "visited_at": stamp},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(f"{repo.name}: visited {folder} at {stamp}")
    return 0


def _patrol_dict(res: PatrolRunResult) -> dict[str, Any]:
    return {
        "mode": res.mode,
        "repo": res.repo,
        "path": str(res.path),
        "target_folder": res.target_folder,
        "dry_run": res.dry_run,
        "ok": res.ok,
        "call_id": res.call_id,
        "status": res.status,
        "reply": res.reply,
        "error": res.error,
        "ledger_error": res.ledger_error,
        "prompt": res.prompt if res.dry_run and res.ok else None,
    }


def _emit_patrol_results(results: list[PatrolRunResult], *, as_json: bool) -> int:
    for res in results:
        if res.ledger_error:
            print(
                f"agentkit doc: warning: call ledger error for {res.repo}: {res.ledger_error}",
                file=sys.stderr,
            )
    if as_json:
        print(
            json.dumps(
                {
                    "ok": all(r.ok for r in results),
                    "runs": [_patrol_dict(r) for r in results],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if all(r.ok for r in results) else 1
    if not results:
        return 0
    for res in results:
        if not res.ok:
            detail = res.error or res.status or "patrol failed"
            print(f"agentkit doc: {res.repo}: {detail}", file=sys.stderr)
        elif res.dry_run:
            print(res.prompt)
        elif res.reply:
            print(res.reply)
    return 0 if all(r.ok for r in results) else 1


def _cmd_patrol(args: argparse.Namespace) -> int:
    from agentkit.doc._config import load_config
    from agentkit.doc._patrol import run_patrol_incremental, run_patrol_refresh

    cfg_path, state_dir = _resolve_paths(args)
    explicit_state = state_dir if args.state_dir else None
    config = load_config(cfg_path)
    if args.patrol_cmd == "incremental":
        results = run_patrol_incremental(
            config,
            state_dir,
            repo_name=args.repo,
            dry_run=args.dry_run,
            explicit_config_path=cfg_path,
            explicit_state_dir=explicit_state,
        )
        return _emit_patrol_results(results, as_json=args.as_json)
    result = run_patrol_refresh(
        config,
        state_dir,
        repo_name=args.repo,
        folder=args.folder,
        dry_run=args.dry_run,
        explicit_config_path=cfg_path,
        explicit_state_dir=explicit_state,
    )
    return _emit_patrol_results(
        [result] if result is not None else [], as_json=args.as_json
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for agentkit doc."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    from agentkit.doc._config import DocError

    try:
        if args.cmd == "init":
            return _cmd_init(args)
        if args.cmd == "sync":
            return _cmd_sync(args)
        if args.cmd == "check":
            return _cmd_check(args)
        if args.cmd == "status":
            return _cmd_status(args)
        if args.cmd == "checkpoint":
            return _cmd_checkpoint(args)
        if args.cmd == "mark-visited":
            return _cmd_mark_visited(args)
        if args.cmd == "patrol":
            return _cmd_patrol(args)
    except DocError as exc:
        print(f"agentkit doc: {exc}", file=sys.stderr)
        return 2
    return 2
