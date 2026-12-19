"""Command-line argument parser for agentkit-memory v3."""

from __future__ import annotations

import argparse
from pathlib import Path

_STATE_HELP = (
    "Host-local state directory (defaults to `~/.local/state/agentkit-memory`)."
)
_HOST_HELP = "Path to `host.toml` (defaults to `~/.config/agentkit-memory/host.toml`)."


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
        help="Synced memory pool directory containing `v3/` (defaults from `host.toml`).",
    )
    cmd.add_argument(
        "--local",
        type=Path,
        help="Local-only memory pool directory containing `v3/` (defaults from `host.toml`).",
    )
    _add_host_arg(cmd)


def _add_pool_filter(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--pool",
        action="append",
        choices=("synced", "local"),
        default=[],
        dest="pools",
        help="Restrict to specific pool(s): `synced` or `local` (repeatable).",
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
    cmd.add_argument("--reason", default="", help=reason_help)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit memory",
        description="Two-object v3 Markdown memory system for coding agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_cmd = sub.add_parser(
        "init",
        help="Initialize empty v3 pool layout(s) (`v3/store.toml`, `items/`, `channels/global.md`).",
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
        help="Host-namespaced v3 item identifier (`s-<11b32>` or `l-<11b32>`).",
    )
    _add_pool_store_args(read_cmd)
    read_cmd.add_argument(
        "--session",
        help="Session identifier used to track read freshness.",
    )
    _add_state_dir(read_cmd)
    _flag(read_cmd, "--no-log", "Skip appending to `telemetry.jsonl`.")

    overflow_cmd = sub.add_parser(
        "overflow",
        help="Show overflow conflict groups and items for an `<8hex>` overflow batch token.",
    )
    overflow_cmd.add_argument(
        "batch_token",
        help="8-char lowercase hex overflow batch token from the delivery footer.",
    )
    _add_host_arg(overflow_cmd)
    _add_state_dir(overflow_cmd)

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
        "--receipt-log",
        type=Path,
        help="Private JSONL receipt log path for Compactor verification receipts.",
    )
    source_show.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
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
        "Fallback path to `host.toml` when a queued key does not specify one.",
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
        help="Scheduling mode: heuristic `auto`, forced L0 `flush`, or channel `patrol`.",
    )
    compact_cmd.add_argument(
        "--channel",
        help="Target one specific channel slug for compaction.",
    )
    compact_cmd.add_argument(
        "--repo-root",
        type=Path,
        help="Repository root for verifying `repo:` source citations during conflict checks.",
    )
    _flag(
        compact_cmd,
        "--enforce-min-gap",
        "Honor `compactor.min_gap_minutes` scheduling gap (used by scheduled background runs).",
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
        help="Target hook protocol (`agentkit` for Claude Code, Codex, and `agy`).",
    )
    _add_host_arg(hook_cmd)
    _flag(
        hook_cmd,
        "--no-spawn",
        "Queue pending nudges on Stop without spawning a detached process.",
    )

    for name, cmd in sub.choices.items():
        if name not in {"hook", "source"}:
            cmd.add_argument(
                "--json",
                action="store_true",
                dest="as_json",
                help="Emit machine-readable JSON output.",
            )
    return parser
