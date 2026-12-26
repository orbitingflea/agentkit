"""Command-line interface for agentkit-memory v3."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.memory._cli_parser import _build_parser

if TYPE_CHECKING:
    from agentkit.memory import CatalogEntry, LintIssue
    from agentkit.memory._conflicts import ConflictRecord


def _print_issues(issues: Iterable[LintIssue]) -> None:
    from agentkit._markdown import render

    for issue in issues:
        print(
            render("memory/catalog#issue", file=issue.file, message=issue.message),
            file=sys.stderr,
        )


def _entry_dict(entry: CatalogEntry) -> dict[str, str]:
    return {
        "pool": entry.pool.value,
        "id": entry.id,
        "as_of": entry.as_of,
        "keywords": entry.keywords,
        "summary": entry.summary,
    }


def _print_entries(entries: Iterable[CatalogEntry], *, is_buffer: bool = False) -> None:
    from agentkit.memory._selector_format import format_catalog_line

    for e in entries:
        print(
            format_catalog_line(
                e.id, e.as_of, e.keywords, e.summary, is_buffer=is_buffer
            )
        )


def _issue_dicts(issues: Iterable[LintIssue]) -> list[dict[str, str]]:
    return [{"file": issue.file, "message": issue.message} for issue in issues]


def _conflict_dict(rec: ConflictRecord) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id_a": rec.id_a,
        "id_b": rec.id_b,
        "rev_a": rec.rev_a,
        "rev_b": rec.rev_b,
        "noted_at": rec.noted_at,
        "status": rec.status,
        "needs_recheck": rec.needs_recheck,
    }
    if rec.resolved_partner_ids:
        out["resolved_partner_ids"] = list(rec.resolved_partner_ids)
    if rec.partner_snapshot is not None:
        out["partner_snapshot"] = rec.partner_snapshot.to_dict()
    return out


def _cmd_init(args: argparse.Namespace) -> int:
    from agentkit.memory import (
        AgentKitMemoryError,
        HostPaths,
        Pool,
        commit_v3_snapshot,
        init_v3_pool,
    )
    from agentkit.memory._cli_ops import (
        _parse_pool_filters,
        _print_json,
        _resolve_store_args,
    )
    from agentkit.memory._pool_sync import sync_shared_pool
    from agentkit.memory._store import resolve_target_pools

    store = _resolve_store_args(args)
    pools = _parse_pool_filters(args.pools)
    target_pools = resolve_target_pools(store.layout, pools)
    inited: list[tuple[Pool, Path]] = []
    for pool in target_pools:
        root = store.layout.pool_root(pool)
        assert root is not None
        if pool is Pool.SYNCED and store.synced_url is not None:
            paths = HostPaths(
                store.layout, store.state_dir, synced_url=store.synced_url
            )
            if warnings := sync_shared_pool(paths, store.state_dir).warnings:
                raise AgentKitMemoryError("; ".join(warnings))
        else:
            init_v3_pool(root, pool)
        if pool is Pool.LOCAL:
            committed = commit_v3_snapshot(
                root,
                Pool.LOCAL,
                state_dir=store.state_dir,
                message="agentkit-memory: init local v3 snapshot",
            )
            if committed.warnings:
                raise AgentKitMemoryError("; ".join(committed.warnings))
        inited.append((pool, root))
    if args.as_json:
        _print_json(
            {
                "initialized": [
                    {"pool": p.value, "path": str(root)} for p, root in inited
                ]
            }
        )
    else:
        summary = ", ".join(f"{p.value} ({root})" for p, root in inited)
        print(f"ok: initialized {summary}")
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    from agentkit.memory import lint_store, repair_routing
    from agentkit.memory._cli_ops import (
        _parse_pool_filters,
        _print_json,
        _print_warnings,
        _resolve_store_args,
    )

    store = _resolve_store_args(args)
    pools = _parse_pool_filters(args.pools)
    repaired_files: tuple[str, ...] = ()
    repair_warnings: tuple[str, ...] = ()
    if args.repair_routing:
        outcome = repair_routing(
            store.layout.synced,
            store.layout.local,
            state_dir=store.state_dir,
            pools=pools,
        )
        repaired_files = outcome.repaired_files
        repair_warnings = outcome.warnings

    report = lint_store(
        store.layout.synced,
        store.layout.local,
        pools=pools,
        state_dir=store.state_dir,
    )
    pool_names = [p.value for p in report.pools]
    if args.as_json:
        payload: dict[str, object] = {
            "pools": pool_names,
            "items_checked": report.items_checked,
            "ok": report.ok,
            "issues": _issue_dicts(report.issues),
        }
        if args.repair_routing:
            payload["repaired_files"] = list(repaired_files)
            payload["warnings"] = list(repair_warnings)
        _print_json(payload)
    elif report.ok:
        suffix = f", repaired={len(repaired_files)}" if args.repair_routing else ""
        print(
            f"ok: {', '.join(pool_names)} "
            f"({report.items_checked} items checked, 0 issues{suffix})"
        )
        _print_warnings(repair_warnings)
    else:
        print(
            f"failed: {', '.join(pool_names)} ({report.items_checked} items checked, "
            f"{len(report.issues)} issues)",
            file=sys.stderr,
        )
        _print_issues(report.issues)
        _print_warnings(repair_warnings)
    return 0 if report.ok else 1


def _cmd_list(args: argparse.Namespace) -> int:
    from agentkit._markdown import render
    from agentkit.memory import ValidationError, list_catalog, load_routing
    from agentkit.memory._cli_ops import (
        _parse_pool_filters,
        _print_json,
        _print_warnings,
        _resolve_store_args,
    )

    store = _resolve_store_args(args)
    pools = _parse_pool_filters(args.pools)
    snap = list_catalog(store.layout, pools=pools, state_dir=store.state_dir)
    routing = load_routing(
        store.layout.synced, store.layout.local, state_dir=store.state_dir, pools=pools
    )
    by_id = {e.id: e for e in snap.entries}
    buf_entries = [by_id[mid] for mid in routing.buffer_ids if mid in by_id]

    if args.channel is not None:
        ch = routing.channels.get(args.channel)
        if ch is None:
            raise ValidationError(f"channel not found: {args.channel!r}")
        entries = [by_id[mid] for mid in ch.all_members if mid in by_id]
        if args.as_json:
            _print_json(
                {
                    "channel": ch.slug,
                    "label": ch.label,
                    "scan": ch.scan,
                    "entries": [_entry_dict(e) for e in entries],
                    "warnings": list(snap.warnings),
                }
            )
            return 0
        print(
            render(
                "memory/catalog#channel",
                slug=ch.slug,
                scan=ch.scan,
                count=len(entries),
                label=ch.label,
            )
        )
        _print_entries(entries)
        _print_warnings(snap.warnings)
        return 0

    if args.buffer:
        if args.as_json:
            _print_json(
                {
                    "buffer": [_entry_dict(e) for e in buf_entries],
                    "warnings": list(snap.warnings),
                }
            )
            return 0
        _print_entries(buf_entries, is_buffer=True)
        _print_warnings(snap.warnings)
        return 0

    if args.as_json:
        ch_rows = [
            {
                "slug": ch.slug,
                "label": ch.label,
                "scan": ch.scan,
                "count": len(ch.all_members),
                **(
                    {
                        "entries": [
                            _entry_dict(by_id[m]) for m in ch.all_members if m in by_id
                        ]
                    }
                    if args.tree
                    else {
                        "checked_synced": ch.checked_synced,
                        "checked_local": ch.checked_local,
                    }
                ),
            }
            for ch in routing.channels.values()
        ]
        _print_json(
            {
                "buffer": [_entry_dict(e) for e in buf_entries],
                "channels": ch_rows,
                "warnings": list(snap.warnings),
            }
        )
        return 0

    print(f"L0 buffer ({len(buf_entries)}):")
    _print_entries(buf_entries, is_buffer=True)
    if args.tree:
        for ch in routing.channels.values():
            print(f"\n[{ch.slug}] ({ch.scan}, {len(ch.all_members)}): {ch.label}")
            _print_entries([by_id[m] for m in ch.all_members if m in by_id])
    else:
        print(f"Channels ({len(routing.channels)}):")
        for ch in routing.channels.values():
            print(
                render(
                    "memory/catalog#channel_listing",
                    slug=ch.slug,
                    scan=ch.scan,
                    count=len(ch.all_members),
                    label=ch.label,
                )
            )
    _print_warnings(snap.warnings)
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    from agentkit.memory import read_item_detail
    from agentkit.memory._cli_ops import _print_json, _resolve_store_args

    store = _resolve_store_args(args)
    detail = read_item_detail(
        store.layout.synced,
        store.layout.local,
        args.item_id,
        session=args.session,
        state_dir=store.state_dir,
        log_telemetry=not args.no_log,
    )
    if detail.item is None:
        if args.as_json:
            _print_json(
                {
                    "id": detail.id,
                    "pool": detail.pool.value,
                    "state": "redirected",
                    "redirected_to": list(detail.redirected_to),
                }
            )
        else:
            print(f"redirected: {detail.id} -> {', '.join(detail.redirected_to)}")
        return 0

    item = detail.item
    if args.as_json:
        _print_json(
            {
                "pool": item.pool.value,
                "id": item.id,
                "keywords": item.keywords,
                "summary": item.summary,
                "as_of": item.as_of,
                "recorded_at": item.recorded_at,
                "state": detail.state,
                "channels": list(detail.channels),
                "sources": list(item.sources),
                "conflicts": [_conflict_dict(c) for c in detail.conflicts],
                "body": item.body,
            }
        )
        return 0

    print(f"id: {item.id} ({item.pool.value})")
    print(
        f"as_of: {item.as_of} | recorded_at: {item.recorded_at} | state: {detail.state}"
    )
    print(f"sources: {', '.join(item.sources)}")
    from agentkit._markdown import render

    for c in detail.conflicts:
        if c.id_a == item.id:
            partner = c.id_b
            extra = (
                f" (redirected -> {', '.join(c.resolved_partner_ids)})"
                if c.resolved_partner_ids and c.id_b not in c.resolved_partner_ids
                else ""
            )
        elif c.id_b == item.id:
            partner = c.id_a
            extra = ""
        else:
            partner = c.id_a
            extra = f" (via redirect from {c.id_b})"
        print(
            render(
                "memory/catalog#verification",
                partner=partner,
                extra=extra,
                status=c.status,
            )
        )
        if c.partner_snapshot is not None and c.status != "open":
            snap = c.partner_snapshot
            print(
                f"  partner_snapshot: {snap.id} [{snap.as_of}] {snap.summary} "
                f"(sources: {', '.join(snap.sources)})"
            )
    print()
    print(item.body)
    return 0


def _cmd_write(args: argparse.Namespace) -> int:
    from agentkit.memory import Pool, load_host_config
    from agentkit.memory._cli_ops import (
        _print_json,
        _print_warnings,
        _resolve_store_args,
    )
    from agentkit.memory._write import NewItem, write_item

    config = load_host_config(args.host)
    store = _resolve_store_args(args, host_paths=config.paths)
    item_id, warnings = write_item(
        store.layout,
        NewItem(
            pool=Pool(args.pool),
            keywords=args.keywords,
            summary=args.summary,
            body=args.body,
            quotes=tuple(args.quotes),
            revises=tuple(args.revises),
            force_reason=args.force_reason,
        ),
        session=args.session,
        config=config,
        state_dir=store.state_dir,
    )
    if args.as_json:
        _print_json({"id": item_id, "warnings": warnings})
    else:
        print(f"ok: added {item_id}")
        _print_warnings(warnings)
    return 0


def _cmd_move(args: argparse.Namespace) -> int:
    from agentkit.memory import ValidationError
    from agentkit.memory._cli_ops import (
        _print_json,
        _print_warnings,
        _resolve_store_args,
    )
    from agentkit.memory._move import KeptText, move_item_to_page

    store = _resolve_store_args(args)
    kept = (args.keep_body, args.keep_summary, args.keep_keywords)
    keep = None
    if any(text is not None for text in kept):
        if not all(text and text.strip() for text in kept):
            raise ValidationError(
                "--keep-body, --keep-summary, and --keep-keywords need text together"
            )
        keep = KeptText(*kept)
    result = move_item_to_page(
        store.layout, args.item_id, args.page, keep=keep, state_dir=store.state_dir
    )
    action = "deleted" if keep is None else "updated"
    if args.as_json:
        _print_json(
            {"id": args.item_id, "action": action, "warnings": list(result.warnings)}
        )
    else:
        print(f"ok: {action} {args.item_id}")
        _print_warnings(result.warnings)
    return 0


def _cmd_source(args: argparse.Namespace) -> int:
    from agentkit.memory import show_source
    from agentkit.memory._cli_ops import _print_json, _resolve_store_args

    store = _resolve_store_args(args, require_store=False)
    roots = (*store.transcript_roots, *args.transcript_roots)
    repo_root = args.repo_root if args.repo_root is not None else store.repo_root
    results = show_source(
        store.layout.synced,
        store.layout.local,
        args.target,
        transcript_roots=roots,
        repo_root=repo_root,
        t3_base_dir=args.t3_base_dir,
        receipt_log=args.receipt_log,
        state_dir=store.state_dir,
    )
    ok = any(r.verified for r in results)
    if args.as_json:
        _print_json(
            {
                "target": args.target,
                "ok": ok,
                "sources": [
                    {
                        "ref": r.ref,
                        "verified": r.verified,
                        "excerpt": r.excerpt,
                        "excerpt_sha256": r.excerpt_sha256,
                        "resolved_path": r.resolved_path,
                        "reason": r.reason,
                    }
                    for r in results
                ],
            }
        )
        return 0 if ok else 1
    for r in results:
        if r.verified:
            print(f"[verified] {r.ref}")
            print(r.excerpt)
        else:
            print(f"[unverified: {r.reason}] {r.ref}", file=sys.stderr)
    return 0 if ok else 1


_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "init": _cmd_init,
    "lint": _cmd_lint,
    "list": _cmd_list,
    "read": _cmd_read,
    "write": _cmd_write,
    "move": _cmd_move,
    "source": _cmd_source,
}


def _dispatch_ops(args: argparse.Namespace) -> int:
    from agentkit.memory import _cli_ops

    ops: dict[str, Callable[[argparse.Namespace], int]] = {
        "compact": _cli_ops._cmd_compact,
        "drain": _cli_ops._cmd_drain,
        "extract": _cli_ops._cmd_extract,
        "nudge": _cli_ops._cmd_nudge,
        "stats": _cli_ops._cmd_stats,
        "serve": _cli_ops._cmd_serve,
        "hook": _cli_ops._cmd_hook,
    }
    return ops[args.command](args)


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI command and return exit code (0 ok, 1 failure, 2 input/config error)."""
    args = _build_parser().parse_args(argv)
    from agentkit.memory import AgentKitMemoryError

    handler = _COMMANDS.get(args.command, _dispatch_ops)
    try:
        return handler(args)
    except AgentKitMemoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
