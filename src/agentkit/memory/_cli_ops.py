"""CLI handlers for operational commands (`drain`, `nudge`, `extract`, `compact`, `stats`, `hook`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit._markdown import render
from agentkit.agent import (
    ConfigError as AgentConfigError,
)
from agentkit.agent import (
    FileSessionTarget,
    SessionTarget,
    T3SessionTarget,
    default_transcript_roots,
)
from agentkit.memory import (
    DEFAULT_DRAWER_SOFT_MAX,
    DEFAULT_DRAWER_SOFT_MIN,
    CompactorConfig,
    ConfigError,
    HostPaths,
    Pool,
    StoreLayout,
    ValidationError,
    append_event,
    compute_stats,
    default_host_config_path,
    default_state_dir,
    drain_all,
    extract_session,
    format_stats_text,
    load_host_config,
    load_host_paths,
    load_routing,
    nudge_organizer,
    run_agentkit_hook_stdio,
    run_compactor,
)
from agentkit.memory._bookmarks import resolve_session_targets
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._journal import check_pool_owned, is_pool_copy
from agentkit.memory._pool_core import resolve_synced_url
from agentkit.memory._pool_server import PoolServer
from agentkit.memory._store import pool_store_toml_path, resolve_target_pools

_NO_STORE_MESSAGE = render("memory/cli#paths")


def _cli_targets(args: argparse.Namespace) -> list[SessionTarget]:
    if args.t3_base_dir is not None and not args.t3_threads:
        raise ValidationError("--t3-base-dir requires --t3-thread")
    if not args.t3_threads and not args.transcript:
        return []
    base_str = str(args.t3_base_dir) if args.t3_base_dir is not None else None
    try:
        return [
            *(
                T3SessionTarget(thread_id=tid, base_dir=base_str)
                for tid in args.t3_threads
            ),
            *(FileSessionTarget.from_input(path) for path in args.transcript),
        ]
    except AgentConfigError as exc:
        raise ValidationError(str(exc)) from exc


def _parse_pool_filters(raw_pools: Sequence[str]) -> tuple[Pool, ...]:
    return tuple(dict.fromkeys(Pool(name) for name in raw_pools))


def _print_json(payload: Mapping[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_warnings(warnings: Iterable[str]) -> None:
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


@dataclass(frozen=True, slots=True)
class _ResolvedStore:
    layout: StoreLayout
    state_dir: Path
    transcript_roots: tuple[Path, ...] = ()
    repo_root: Path | None = None
    synced_url: str | None = None


def _resolve_store_args(
    args: argparse.Namespace,
    *,
    host_paths: HostPaths | None = None,
    require_store: bool = True,
) -> _ResolvedStore:
    raw_synced: Path | None = getattr(args, "synced", None)
    raw_local: Path | None = getattr(args, "local", None)
    raw_state: Path | None = getattr(args, "state_dir", None)
    has_pool_flags = hasattr(args, "synced") or hasattr(args, "local")
    cli_layout = StoreLayout(synced=raw_synced, local=raw_local)
    has_cli_pools = cli_layout.is_configured
    if host_paths is None:
        default_path = default_host_config_path()
        default_exists = default_path.is_file()
        need_host = (
            args.host is not None
            or (
                not has_cli_pools
                and (require_store or (has_pool_flags and default_exists))
            )
            or (raw_state is None and default_exists)
            or (raw_synced is not None and default_exists)
        )
        if need_host:
            try:
                host_paths = load_host_paths(
                    args.host if args.host is not None else default_path
                )
            except ConfigError:
                if args.host is not None or (require_store and not has_cli_pools):
                    raise
    layout = (
        cli_layout
        if has_cli_pools
        else (host_paths.layout if host_paths else StoreLayout())
    )
    if require_store and not layout.is_configured:
        raise ConfigError(_NO_STORE_MESSAGE)
    state_dir = (
        raw_state
        if raw_state is not None
        else (host_paths.state_dir if host_paths else default_state_dir())
    )
    sources = host_paths.sources if host_paths else None
    roots = (
        sources.transcript_roots if sources is not None else default_transcript_roots()
    )
    synced_url = resolve_synced_url(
        layout.synced,
        host_paths.layout.synced if host_paths else None,
        host_paths.synced_url if host_paths else None,
    )
    return _ResolvedStore(
        layout=layout,
        state_dir=state_dir,
        transcript_roots=roots,
        repo_root=sources.repo_root if sources is not None else None,
        synced_url=synced_url,
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    PoolServer(
        (args.bind, args.port),
        paths=load_host_paths(args.host),
        tokens_path=args.tokens,
    ).serve_until_stopped()
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    state_dir = _resolve_store_args(args, require_store=False).state_dir
    if args.drain_all:
        summary = drain_all(state_dir, host_config=args.host)
        if args.as_json:
            _print_json(summary)
        else:
            print(
                f"ok: spawned={len(summary['spawned'])} "
                f"cleaned_bookmarks={summary['cleaned_bookmarks']}"
            )
            _print_warnings(summary.get("warnings", ()))
        return 0
    try:
        outcome = _drain_transcript(
            args.key, state_dir=state_dir, host_config=args.host
        )
    except Exception as exc:
        with contextlib.suppress(Exception):
            append_event(state_dir, event="drain", status="error", detail=str(exc))
        raise
    ok = outcome.status in {"applied", "noop", "busy"}
    if args.as_json:
        _print_json(
            {
                "session": outcome.session,
                "status": outcome.status,
                "changed_files": list(outcome.changed_files),
                "error_message": outcome.error_message,
                "duration_ms": outcome.duration_ms,
                "warnings": list(outcome.warnings),
            }
        )
    else:
        print(f"{outcome.status}")
        _print_warnings(outcome.warnings)
    return 0 if ok else 1


def _cmd_nudge(args: argparse.Namespace) -> int:
    store = _resolve_store_args(args)
    outcome = nudge_organizer(
        store.layout.synced,
        store.layout.local,
        session=args.session,
        targets=_cli_targets(args),
        reason=args.reason,
        host_config=args.host,
        state_dir=store.state_dir,
        spawn=not args.no_spawn,
    )
    if args.as_json:
        _print_json(
            {"session": outcome.session, "status": outcome.status, "pid": outcome.pid}
        )
    else:
        label = outcome.session if outcome.session is not None else "audit"
        suffix = f" (pid={outcome.pid})" if outcome.pid is not None else ""
        print(f"{outcome.status}: {label}{suffix}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    cfg = load_host_config(args.host)
    store = _resolve_store_args(args, host_paths=cfg.paths)
    validated = resolve_session_targets(
        _cli_targets(args),
        session=args.session,
        state_dir=store.state_dir,
        command_name="extract",
    )
    outcome = extract_session(
        store.layout.synced,
        store.layout.local,
        targets=validated,
        session=args.session,
        config=cfg,
        state_dir=store.state_dir,
        reason=args.reason,
        auto_commit=not args.no_commit,
        host_config=args.host,
    )
    ok = outcome.status in {"applied", "noop", "busy"}
    if args.as_json:
        _print_json(
            {
                "session": outcome.session,
                "status": outcome.status,
                "created_ids": list(outcome.created_ids),
                "changed_files": list(outcome.changed_files),
                "windows_processed": outcome.windows_processed,
                "review_needed_count": outcome.review_needed_count,
                "error_kind": outcome.error_kind,
                "error_message": outcome.error_message,
                "duration_ms": outcome.duration_ms,
                "warnings": list(outcome.warnings),
            }
        )
    else:
        detail = (
            f" ({len(outcome.created_ids)} created, {outcome.windows_processed} windows)"
            if outcome.status in {"applied", "noop"}
            else (f": {outcome.error_message}" if outcome.error_message else "")
        )
        print(f"{outcome.status}{detail}")
        _print_warnings(outcome.warnings)
    return 0 if ok else 1


def _cmd_compact(args: argparse.Namespace) -> int:
    cfg = load_host_config(args.host)
    store = _resolve_store_args(args, host_paths=cfg.paths)
    layout, state_dir = store.layout, store.state_dir
    requested = _parse_pool_filters(args.pools)
    configured_pools = resolve_target_pools(layout, requested)
    if requested:
        target_pools = configured_pools
    else:
        target_pools = (
            tuple(
                p
                for p in configured_pools
                if (root := layout.pool_root(p)) is not None
                and pool_store_toml_path(root, p).exists()
                and not is_pool_copy(root)
            )
            or configured_pools
        )
    for pool in target_pools:
        root = layout.pool_root(pool)
        assert root is not None
        check_pool_owned(root)

    if args.channel is not None and not requested and len(target_pools) > 1:
        rt = load_routing(
            layout.synced, layout.local, state_dir=state_dir, pools=target_pools
        )
        matching = tuple(
            p
            for p in target_pools
            if p in rt.pools and args.channel in rt.pools[p].channels
        )
        if not matching:
            raise ValidationError(
                f"channel not found in any configured pool: {args.channel!r}"
            )
        target_pools = matching

    outcomes = [
        run_compactor(
            layout.synced,
            layout.local,
            pool=pool,
            config=cfg,
            state_dir=state_dir,
            mode=args.mode,
            channel=args.channel,
            enforce_min_gap=args.enforce_min_gap,
            auto_commit=not args.no_commit,
            auto_push=args.push,
            repo_root=args.repo_root,
        )
        for pool in target_pools
    ]
    all_ok = all(
        o.status in {"applied", "noop", "busy", "disabled", "quota_blocked"}
        for o in outcomes
    )
    if args.as_json:
        _print_json(
            {
                "ok": all_ok,
                "results": [
                    {
                        "pool": o.pool.value,
                        "status": o.status,
                        "mode": o.mode,
                        "unit_kind": o.unit_kind,
                        "channel": o.channel,
                        "changed_files": list(o.changed_files),
                        "deleted_files": list(o.deleted_files),
                        "created_ids": list(o.created_ids),
                        "deleted_ids": list(o.deleted_ids),
                        "filed_ids": list(o.filed_ids),
                        "conflicts_resolved": o.conflicts_resolved,
                        "unverified_conflicts": o.unverified_conflicts,
                        "pages_processed": o.pages_processed,
                        "error_kind": o.error_kind,
                        "error_message": o.error_message,
                        "duration_ms": o.duration_ms,
                        "warnings": list(o.warnings),
                    }
                    for o in outcomes
                ],
            }
        )
    else:
        for o in outcomes:
            target = f"/{o.channel}" if o.channel else ""
            detail = (
                f" ({len(o.changed_files)} changed, {len(o.deleted_files)} deleted, "
                f"{o.pages_processed} pages)"
                if o.status in {"applied", "noop"}
                else (f": {o.error_message}" if o.error_message else "")
            )
            print(f"{o.pool.value}{target}: {o.status}{detail}")
            _print_warnings(o.warnings)
    return 0 if all_ok else 1


def _cmd_stats(args: argparse.Namespace) -> int:
    if args.days < 1:
        raise ValidationError("--days must be a positive integer")
    comp_cfg: CompactorConfig | None = None
    host_paths: HostPaths | None = None
    if args.host is not None or default_host_config_path().is_file():
        with contextlib.suppress(ConfigError):
            cfg = load_host_config(args.host)
            host_paths = cfg.paths
            comp_cfg = cfg.compactor
    store = _resolve_store_args(args, host_paths=host_paths, require_store=False)
    pools = _parse_pool_filters(args.pools)
    stats = compute_stats(
        store.layout.synced,
        store.layout.local,
        state_dir=store.state_dir,
        days=args.days,
        pools=pools,
        drawer_soft_min=(
            comp_cfg.drawer_soft_min
            if comp_cfg is not None
            else DEFAULT_DRAWER_SOFT_MIN
        ),
        drawer_soft_max=(
            comp_cfg.drawer_soft_max
            if comp_cfg is not None
            else DEFAULT_DRAWER_SOFT_MAX
        ),
    )
    if args.as_json:
        _print_json(stats)
    else:
        print(format_stats_text(stats))
    return 0


def _cmd_hook(args: argparse.Namespace) -> int:
    return run_agentkit_hook_stdio(
        host_config=args.host, spawn_on_stop=not args.no_spawn
    )
