"""CLI entrypoint for the v2-to-v3 rebuild and dry-run reporting toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import AgentKitMemoryError, load_host_config
from tools.rebuild_v3 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_ITEMS_PER_PAGE,
    DEFAULT_REPORT_SEED,
    DEFAULT_SAMPLE_SIZE,
)
from tools.rebuild_v3.consolidate import run_channel_consolidation
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.report import (
    format_report_markdown,
    generate_dry_run_report,
    save_report,
)
from tools.rebuild_v3.taxonomy import (
    cluster_legacy_taxonomy,
    format_taxonomy_markdown,
    load_taxonomy,
)
from tools.rebuild_v3.v2_reader import load_all_v2_items


def _opt_path(raw: str | None) -> Path | None:
    return Path(raw).expanduser() if raw else None


def _emit(payload: dict[str, Any], *, as_json: bool, text: str = "") -> None:
    if as_json or not text:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.rebuild_v3",
        description="v2-to-v3 rebuild and dry-run report toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cl = sub.add_parser(
        "cluster",
        help="Cluster legacy catalog into natural v3 channels (Checkpoint 1).",
    )
    p_cl.add_argument("--synced", type=str)
    p_cl.add_argument("--local", type=str)
    p_cl.add_argument("--host", type=str, required=True)
    p_cl.add_argument("--out", type=str, required=True)
    p_cl.add_argument(
        "--max-items-per-page", type=int, default=DEFAULT_MAX_ITEMS_PER_PAGE
    )
    p_cl.add_argument("--json", action="store_true")

    p_vt = sub.add_parser(
        "validate-taxonomy", help="Validate human-edited taxonomy.json."
    )
    p_vt.add_argument("--taxonomy", type=str, required=True)
    p_vt.add_argument("--json", action="store_true")

    p_dec = sub.add_parser(
        "decompose", help="Checkpointed batch decomposition into staged v3 pools."
    )
    p_dec.add_argument("--synced", type=str)
    p_dec.add_argument("--local", type=str)
    p_dec.add_argument("--staging-synced", type=str)
    p_dec.add_argument("--staging-local", type=str)
    p_dec.add_argument("--taxonomy", type=str, required=True)
    p_dec.add_argument("--work-dir", type=str, required=True)
    p_dec.add_argument("--host", type=str, required=True)
    p_dec.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_dec.add_argument("--workers", type=int, default=1)
    p_dec.add_argument("--repo-root", type=str)
    p_dec.add_argument("--json", action="store_true")

    p_con = sub.add_parser(
        "consolidate", help="Run per-channel Compactor patrol consolidation + lint."
    )
    p_con.add_argument("--staging-synced", type=str)
    p_con.add_argument("--staging-local", type=str)
    p_con.add_argument("--work-dir", type=str, required=True)
    p_con.add_argument("--host", type=str, required=True)
    p_con.add_argument("--repo-root", type=str)
    p_con.add_argument("--json", action="store_true")

    p_rep = sub.add_parser(
        "report",
        help="Generate dry-run metrics + 30-item random sample (Checkpoint 2).",
    )
    p_rep.add_argument("--synced", type=str)
    p_rep.add_argument("--local", type=str)
    p_rep.add_argument("--staging-synced", type=str)
    p_rep.add_argument("--staging-local", type=str)
    p_rep.add_argument("--work-dir", type=str, required=True)
    p_rep.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    p_rep.add_argument("--seed", type=int, default=DEFAULT_REPORT_SEED)
    p_rep.add_argument("--out-json", type=str)
    p_rep.add_argument("--out-md", type=str)
    p_rep.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.command
    try:
        if cmd == "cluster":
            cfg = load_host_config(Path(args.host).expanduser())
            items = load_all_v2_items(_opt_path(args.synced), _opt_path(args.local))
            tax = cluster_legacy_taxonomy(
                items=items,
                config=cfg,
                output_path=Path(args.out).expanduser(),
                max_items_per_page=args.max_items_per_page,
            )
            _emit(
                {"channels": len(tax.channels), "out": args.out},
                as_json=args.json,
                text=format_taxonomy_markdown(tax),
            )
            return 0

        if cmd == "validate-taxonomy":
            tax = load_taxonomy(Path(args.taxonomy).expanduser())
            _emit(
                {"ok": True, "channels": len(tax.channels)},
                as_json=args.json,
                text=format_taxonomy_markdown(tax),
            )
            return 0

        if cmd == "decompose":
            cfg = load_host_config(Path(args.host).expanduser())
            items = load_all_v2_items(_opt_path(args.synced), _opt_path(args.local))
            tax = load_taxonomy(Path(args.taxonomy).expanduser())
            dres = run_checkpointed_decomposition(
                items=items,
                taxonomy=tax,
                staging_synced=_opt_path(args.staging_synced),
                staging_local=_opt_path(args.staging_local),
                work_dir=Path(args.work_dir).expanduser(),
                config=cfg,
                batch_size=args.batch_size,
                workers=args.workers,
                transcript_roots=cfg.paths.sources.transcript_roots,
                repo_root=_opt_path(args.repo_root) or cfg.paths.sources.repo_root,
            )
            _emit(
                {
                    "total_legacy": dres.total_legacy,
                    "processed_legacy": dres.processed_legacy,
                    "migrated_legacy": dres.migrated_legacy,
                    "split_legacy": dres.split_legacy,
                    "dropped_legacy": dres.dropped_legacy,
                    "emitted_items": dres.emitted_items,
                    "refs_rewritten": dres.refs_rewritten,
                    "dangling_refs": list(dres.dangling_refs),
                    "ref_overflow_items": list(dres.ref_overflow_items),
                    "lint_ok": dres.lint_report.ok,
                    "lint_issues": len(dres.lint_report.issues),
                },
                as_json=args.json,
            )
            return 0 if (dres.lint_report.ok and not dres.ref_overflow_items) else 1

        if cmd == "consolidate":
            cfg = load_host_config(Path(args.host).expanduser())
            cres = run_channel_consolidation(
                staging_synced=_opt_path(args.staging_synced),
                staging_local=_opt_path(args.staging_local),
                work_dir=Path(args.work_dir).expanduser(),
                config=cfg,
                repo_root=_opt_path(args.repo_root) or cfg.paths.sources.repo_root,
            )
            _emit(
                {
                    "ok": cres.ok,
                    "completed_channels": list(cres.completed_channels),
                    "failed_channel": cres.failed_channel,
                    "error_message": cres.error_message,
                    "lint_ok": cres.lint_report.ok,
                    "lint_issues": len(cres.lint_report.issues),
                },
                as_json=args.json,
            )
            return 0 if cres.ok else 1

        if cmd == "report":
            items = load_all_v2_items(
                _opt_path(args.synced),
                _opt_path(args.local),
                include_git_dates=False,
            )
            rep = generate_dry_run_report(
                legacy_items=items,
                staging_synced=_opt_path(args.staging_synced),
                staging_local=_opt_path(args.staging_local),
                work_dir=Path(args.work_dir).expanduser(),
                sample_size=args.sample_size,
                seed=args.seed,
            )
            save_report(
                rep,
                json_path=_opt_path(args.out_json),
                md_path=_opt_path(args.out_md),
            )
            _emit(
                rep.to_dict(),
                as_json=args.json,
                text=format_report_markdown(rep),
            )
            return 0 if rep.ready_for_cutover else 1
    except (AgentKitMemoryError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


__all__ = ["build_parser", "main"]
