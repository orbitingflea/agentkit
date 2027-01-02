"""CLI entrypoint and formatting for agentkit doctor."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit._doctor import DoctorReport, run_doctor


def _nonempty_path(text: str) -> Path:
    if not text or "\0" in text:
        raise argparse.ArgumentTypeError("path must be non-empty and contain no NUL")
    return Path(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit doctor",
        description="Check installation, config, binaries, agent homes, sync, hooks, and subscriptions.",
    )
    parser.add_argument(
        "--home",
        type=_nonempty_path,
        default=None,
        help="Override home directory to inspect.",
    )
    parser.add_argument(
        "--project",
        type=_nonempty_path,
        default=None,
        help="Also inspect a project folder's sync and hook rules.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a structured JSON report.",
    )
    return parser


def format_report(report: DoctorReport) -> str:
    lines = [
        f"agentkit doctor {report.version} ({report.platform})",
        f"home: {report.home}",
    ]
    if report.project is not None:
        lines.append(f"project: {report.project}")

    current_section: str | None = None
    for check in report.checks:
        if check.section != current_section:
            lines.append("")
            lines.append(f"[{check.section}]")
            current_section = check.section
        lines.append(f"  {check.status:<5} {check.name:<24} {check.summary}")
        for item in check.detail:
            lines.append(f"        {item}")
        if check.hint is not None:
            lines.append(f"        hint: {check.hint}")

    lines.append("")
    lines.append(
        f"Summary: {report.ok_count} ok, {report.warn_count} warning(s), {report.error_count} error(s)"
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_doctor(home=args.home, project=args.project)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(format_report(report))
    return 0 if report.ok else 1
