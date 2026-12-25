"""Command-line argument parser for agentkit-memory v3."""

from __future__ import annotations

import argparse
from pathlib import Path

from agentkit._markdown import render

_STATE_HELP = render("memory/cli#state")
_HOST_HELP = render("memory/cli#host")


def _flag(cmd: argparse.ArgumentParser, name: str, help: str) -> None:
    cmd.add_argument(name, action="store_true", help=help)


def _add_state_dir(cmd: argparse.ArgumentParser, help: str = _STATE_HELP) -> None:
    cmd.add_argument("--state-dir", type=Path, help=help)


def _add_host_arg(cmd: argparse.ArgumentParser, help: str = _HOST_HELP) -> None:
    cmd.add_argument("--host", type=Path, help=help)


def _add_pool_store_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--synced",
        type=Path,
        help=render("memory/cli#synced"),
    )
    cmd.add_argument(
        "--local",
        type=Path,
        help=render("memory/cli#local"),
    )
    _add_host_arg(cmd)


def _add_pool_filter(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--pool",
        action="append",
        choices=("synced", "local"),
        default=[],
        dest="pools",
        help=render("memory/cli#pool"),
    )


def _add_wake_args(cmd: argparse.ArgumentParser, *, reason_help: str) -> None:
    _add_state_dir(cmd, "Override host-local state directory.")
    cmd.add_argument(
        "--transcript",
        type=Path,
        action="append",
        default=[],
        help="Read-only transcript file path (repeatable).",
    )
    cmd.add_argument(
        "--t3-thread",
        action="append",
        default=[],
        dest="t3_threads",
        help="Live T3 thread ID to extract from (repeatable).",
    )
    cmd.add_argument(
        "--t3-base-dir",
        type=Path,
        default=None,
        help="T3 Code base directory override for T3 thread reads.",
    )
    cmd.add_argument("--reason", default="", help=reason_help)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit memory",
        description="Two-object v3 Markdown memory system for coding agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_cmd = sub.add_parser(
        "init",
        help=render("memory/cli#init"),
    )
    _add_pool_store_args(init_cmd)
    _add_pool_filter(init_cmd)

    lint_cmd = sub.add_parser(
        "lint",
        help="Validate v3 H1–H5 invariants across configured pools.",
    )
    _add_pool_store_args(lint_cmd)
    _add_pool_filter(lint_cmd)
    _add_state_dir(lint_cmd)
    _flag(
        lint_cmd,
        "--repair-routing",
        "Repair dangling/duplicate/excess channel member lines via transactional publish().",
    )

    list_cmd = sub.add_parser(
        "list",
        help="List v3 L0 desktop (buffer + channels), one channel, buffer only, or full tree.",
    )
    _add_pool_store_args(list_cmd)
    _add_pool_filter(list_cmd)
    _add_state_dir(list_cmd)
    view_group = list_cmd.add_mutually_exclusive_group()
    view_group.add_argument("--channel", help="Show items filed in one channel slug.")
    view_group.add_argument(
        "--buffer",
        action="store_true",
        help="Show only unfiled items in the derived L0 buffer.",
    )
    view_group.add_argument(
        "--tree",
        action="store_true",
        help="Show all channels and their member items plus the L0 buffer.",
    )

    read_cmd = sub.add_parser(
        "read",
        help="Read one atomic v3 item with dates, state, sources, conflicts, or redirect.",
    )
    read_cmd.add_argument(
        "item_id",
        help=render("memory/cli#identifier"),
    )
    _add_pool_store_args(read_cmd)
    read_cmd.add_argument(
        "--session",
        help="Session identifier used to track read freshness.",
    )
    _add_state_dir(read_cmd)
    _flag(read_cmd, "--no-log", render("memory/cli#telemetry"))

    write_cmd = sub.add_parser("write", help=render("memory/cli#write"))
    write_cmd.add_argument(
        "--session", required=True, help=render("memory/cli#conversation")
    )
    write_cmd.add_argument(
        "--pool",
        required=True,
        choices=("synced", "local"),
        help=render("memory/cli#destination"),
    )
    write_cmd.add_argument(
        "--keywords", required=True, help="Cues for when the item applies, on one line."
    )
    write_cmd.add_argument("--summary", required=True, help="The fact in one line.")
    write_cmd.add_argument("--body", required=True, help="One atomic fact.")
    write_cmd.add_argument(
        "--quote",
        required=True,
        action="append",
        dest="quotes",
        help=render("memory/cli#quote"),
    )
    write_cmd.add_argument(
        "--revises",
        action="append",
        default=[],
        metavar="ID",
        help=render("memory/cli#revises"),
    )
    write_cmd.add_argument(
        "--force-reason", default="", help=render("memory/cli#force")
    )
    _add_pool_store_args(write_cmd)
    _add_state_dir(write_cmd)

    move_cmd = sub.add_parser("move", help=render("memory/cli#move"))
    move_cmd.add_argument("item_id", help=render("memory/cli#identifier"))
    move_cmd.add_argument(
        "--to",
        type=Path,
        required=True,
        dest="page",
        help="Existing doc page that states the fact.",
    )
    for part in ("body", "summary", "keywords"):
        move_cmd.add_argument(f"--keep-{part}", help=render("memory/cli#keep"))
    _add_pool_store_args(move_cmd)
    _add_state_dir(move_cmd)

    source_cmd = sub.add_parser(
        "source",
        help="Resolve and verify anchored source excerpts (issuing receipts in Compactor runs).",
    )
    source_sub = source_cmd.add_subparsers(dest="source_command", required=True)
    source_show = source_sub.add_parser(
        "show",
        help="Resolve one v3 item's sources or a single anchored source locator.",
    )
    source_show.add_argument("target", help="Item ID or anchored source locator.")
    _add_pool_store_args(source_show)
    _add_state_dir(source_show)
    source_show.add_argument(
        "--repo-root",
        type=Path,
        help="Repository root for resolving repo-relative source locators.",
    )
    source_show.add_argument(
        "--transcript-root",
        type=Path,
        action="append",
        default=[],
        dest="transcript_roots",
        help="Additional transcript root directory (repeatable).",
    )
    source_show.add_argument(
        "--t3-base-dir",
        type=Path,
        default=None,
        help="T3 Code base directory override for resolving t3: source locators.",
    )
    source_show.add_argument(
        "--receipt-log",
        type=Path,
        help="Private JSONL receipt log path for Compactor verification receipts.",
    )

    drain_cmd = sub.add_parser(
        "drain",
        help="Drain coalesced extraction nudges or reconcile pending snapshots.",
    )
    drain_target = drain_cmd.add_mutually_exclusive_group(required=True)
    drain_target.add_argument("--key", help="Transcript bookmark key to drain.")
    drain_target.add_argument(
        "--all",
        action="store_true",
        dest="drain_all",
        help="Prune missing-transcript bookmarks and spawn drainers for due transcripts.",
    )
    _add_state_dir(drain_cmd, "Override host-local state directory.")
    _add_host_arg(
        drain_cmd,
        render("memory/cli#fallback"),
    )

    nudge_cmd = sub.add_parser(
        "nudge",
        help="Queue a per-session wake-up signal and spawn a detached worker if idle.",
    )
    _add_pool_store_args(nudge_cmd)
    nudge_cmd.add_argument(
        "--session",
        help="Session identifier used to coalesce nudges and look up saved transcript.",
    )
    _add_wake_args(
        nudge_cmd,
        reason_help="Short wake-up reason recorded for extraction.",
    )
    _flag(
        nudge_cmd,
        "--no-spawn",
        "Record the coalesced pending nudge without spawning a background process.",
    )

    extract_cmd = sub.add_parser(
        "extract",
        help="Run foreground sliding-window extraction for one session.",
    )
    _add_pool_store_args(extract_cmd)
    extract_cmd.add_argument(
        "--session",
        help="Session identifier used for delivered catalog context and bookmarks.",
    )
    _add_wake_args(
        extract_cmd,
        reason_help="Short extraction reason recorded in prompt context.",
    )
    _flag(
        extract_cmd,
        "--no-commit",
        "Publish extracted items without triggering a git snapshot commit.",
    )

    compact_cmd = sub.add_parser(
        "compact",
        help="Run one starvation-free offline Compactor unit via transactional publish().",
    )
    _add_pool_store_args(compact_cmd)
    _add_pool_filter(compact_cmd)
    _add_state_dir(compact_cmd)
    compact_cmd.add_argument(
        "--mode",
        choices=("auto", "flush", "patrol"),
        default="auto",
        help=render("memory/cli#mode"),
    )
    compact_cmd.add_argument(
        "--channel",
        help="Target one specific channel slug for compaction.",
    )
    compact_cmd.add_argument(
        "--repo-root",
        type=Path,
        help=render("memory/cli#repo"),
    )
    _flag(
        compact_cmd,
        "--enforce-min-gap",
        render("memory/cli#interval"),
    )
    _flag(
        compact_cmd,
        "--no-commit",
        "Apply Compactor edits via publish() without creating a git snapshot commit.",
    )
    _flag(
        compact_cmd,
        "--push",
        "After synced compaction, merge/sync with upstream and push if configured.",
    )

    serve_cmd = sub.add_parser("serve", help=render("memory/cli#serve"))
    serve_cmd.add_argument(
        "--tokens", type=Path, required=True, help=render("memory/cli#tokens")
    )
    serve_cmd.add_argument("--bind", default="127.0.0.1", help="Address to listen on.")
    serve_cmd.add_argument("--port", type=int, default=8766, help="Port to listen on.")
    _add_host_arg(serve_cmd)

    stats_cmd = sub.add_parser(
        "stats",
        help="Show recall, write-fidelity, and maintenance health signals.",
    )
    _add_pool_store_args(stats_cmd)
    _add_pool_filter(stats_cmd)
    _add_state_dir(stats_cmd)
    stats_cmd.add_argument(
        "--days",
        type=int,
        default=7,
        help="Lookback window in days (default: 7).",
    )

    hook_cmd = sub.add_parser(
        "hook",
        help="Run a fail-safe stdin/stdout lifecycle hook adapter for a supported harness.",
    )
    hook_cmd.add_argument(
        "harness",
        choices=("agentkit",),
        help=render("memory/cli#protocol"),
    )
    _add_host_arg(hook_cmd)
    _flag(
        hook_cmd,
        "--no-spawn",
        "Queue pending nudges on Stop without spawning a detached process.",
    )

    no_json = {"hook", "serve", "source"}
    top = [cmd for name, cmd in sub.choices.items() if name not in no_json]
    for cmd in (*top, source_show):
        cmd.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Emit machine-readable JSON output.",
        )
    return parser
