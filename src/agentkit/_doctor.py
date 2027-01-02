"""Read-only diagnostics for agentkit config, runtimes, and global sync."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit import __version__
from agentkit.agent._platform import IS_WINDOWS
from agentkit.modules import MODULES, WINDOWS_MODULES, enabled

Status = Literal["ok", "warn", "error"]

_MIN_NODE = (22, 18, 0)
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_MAX_DETAIL_LINES = 20
_SUBPROC_TIMEOUT_S = 15.0


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Result of one read-only diagnostic check."""

    section: str
    name: str
    status: Status
    summary: str
    detail: tuple[str, ...] = ()
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "section": self.section,
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
        }
        if self.detail:
            payload["detail"] = list(self.detail)
        if self.hint is not None:
            payload["hint"] = self.hint
        return payload


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Aggregated read-only diagnostic report for one agentkit home."""

    version: str
    platform: str
    home: str
    checks: tuple[DoctorCheck, ...]

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    @property
    def error_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "error")

    @property
    def warn_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "warn")

    @property
    def ok_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "ok")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "platform": self.platform,
            "home": self.home,
            "ok": self.ok,
            "counts": {
                "ok": self.ok_count,
                "warn": self.warn_count,
                "error": self.error_count,
            },
            "checks": [check.to_dict() for check in self.checks],
        }


def _bounded(lines: list[str]) -> tuple[str, ...]:
    if len(lines) <= _MAX_DETAIL_LINES:
        return tuple(lines)
    extra = len(lines) - _MAX_DETAIL_LINES
    return (*lines[:_MAX_DETAIL_LINES], f"... and {extra} more")


def _sync_hint(home: Path, default_home: Path, *, is_windows: bool) -> str:
    if home == default_home:
        return "run: agentkit sync global"
    raw = str(home)
    quoted = (f'"{raw}"' if " " in raw else raw) if is_windows else shlex.quote(raw)
    return f"run: agentkit sync --home {quoted} global"


def _module_summary(active: frozenset[str], *, is_windows: bool) -> DoctorCheck:
    if is_windows:
        usable = sorted(active & WINDOWS_MODULES)
        text = f"{len(usable)}/{len(WINDOWS_MODULES)} Windows-supported enabled ({', '.join(usable) or 'none'})"
    else:
        disabled = sorted(set(MODULES) - active)
        text = (
            f"all {len(MODULES)} enabled"
            if not disabled
            else f"{len(active)}/{len(MODULES)} enabled (disabled: {', '.join(disabled)})"
        )
    return DoctorCheck("config", "modules", "ok", text)


def check_config(home: Path, *, is_windows: bool) -> list[DoctorCheck]:
    """Validate host config.json via agentkit.modules.enabled and summarize modules."""
    all_modules = frozenset(MODULES)
    if not home.is_dir():
        return [
            DoctorCheck(
                "config", "home", "error", f"home directory does not exist: {home}"
            ),
            _module_summary(all_modules, is_windows=is_windows),
        ]
    config_file = home / ".agentkit" / "config.json"
    try:
        active = enabled(home)
    except (ValueError, TypeError) as exc:
        return [
            DoctorCheck("config", "config.json", "error", str(exc)),
            _module_summary(all_modules, is_windows=is_windows),
        ]
    summary = "valid" if config_file.exists() else "absent (using defaults)"
    return [
        DoctorCheck("config", "config.json", "ok", summary),
        _module_summary(active, is_windows=is_windows),
    ]


def check_runtimes() -> tuple[list[DoctorCheck], str | None]:
    """Check Python, Node.js (>= 22.18), and git availability."""
    py_ver = f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks: list[DoctorCheck] = [DoctorCheck("runtimes", "python", "ok", py_ver)]

    node_path = shutil.which("node")
    usable_node: str | None = None
    if not node_path:
        checks.append(
            DoctorCheck(
                "runtimes",
                "node",
                "error",
                "not found on PATH",
                hint="install Node.js 22.18 or newer",
            )
        )
    else:
        try:
            proc = subprocess.run(
                [node_path, "--version"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(
                DoctorCheck(
                    "runtimes", "node", "error", f"could not run {node_path}: {exc}"
                )
            )
        else:
            raw = proc.stdout.strip() or proc.stderr.strip()
            match = _NODE_VERSION_RE.search(raw)
            if proc.returncode != 0 or match is None:
                checks.append(
                    DoctorCheck(
                        "runtimes",
                        "node",
                        "error",
                        f"unexpected version output: {raw or f'exit {proc.returncode}'}",
                    )
                )
            elif tuple(int(part) for part in match.groups()) < _MIN_NODE:
                checks.append(
                    DoctorCheck(
                        "runtimes",
                        "node",
                        "error",
                        f"{raw} ({node_path}) is below minimum 22.18.0",
                        hint="upgrade Node.js to 22.18 or newer",
                    )
                )
            else:
                usable_node = node_path
                checks.append(
                    DoctorCheck("runtimes", "node", "ok", f"{raw} ({node_path})")
                )

    git_path = shutil.which("git")
    checks.append(
        DoctorCheck("runtimes", "git", "ok", git_path)
        if git_path
        else DoctorCheck("runtimes", "git", "error", "not found on PATH")
    )
    return checks, usable_node


def check_sync(
    home: Path,
    *,
    default_home: Path,
    node_path: str | None,
    is_windows: bool,
) -> list[DoctorCheck]:
    """Delegate global settings and hook verification to sync/cli.ts check global."""
    if node_path is None:
        return [
            DoctorCheck("sync", "global", "warn", "skipped (requires Node.js 22.18+)")
        ]
    root = Path(__file__).resolve().parent
    script = root / "_sync" / "sync" / "cli.ts"
    env = os.environ.copy()
    env["AGENTKIT_ASSETS_DIR"] = str(root / "assets")
    if not env.get("AGENTKIT_HOOKS_RUNNER_BIN", "").strip():
        runner = shutil.which("agentkit-hooks-runner")
        if runner:
            env["AGENTKIT_HOOKS_RUNNER_BIN"] = runner
    try:
        proc = subprocess.run(
            [node_path, str(script), "check", "--home", str(home), "global"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SUBPROC_TIMEOUT_S,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [
            DoctorCheck("sync", "global", "error", f"could not run sync check: {exc}")
        ]

    lines = [
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip() and line.strip() != "In sync."
    ]
    if proc.returncode == 0:
        return [DoctorCheck("sync", "global", "ok", "in sync", detail=_bounded(lines))]
    if not lines and proc.stderr.strip():
        lines.append(proc.stderr.strip())
    return [
        DoctorCheck(
            "sync",
            "global",
            "error",
            f"{len(lines)} issue(s) reported by check global"
            if lines
            else f"check exited {proc.returncode}",
            detail=_bounded(lines),
            hint=_sync_hint(home, default_home, is_windows=is_windows),
        )
    ]


def run_doctor(*, home: Path | None = None) -> DoctorReport:
    """Run all read-only host diagnostic checks for home."""
    default_home = Path.home().resolve()
    resolved_home = (
        Path(os.path.expanduser(os.fspath(home))).resolve()
        if home is not None
        else default_home
    )
    config_checks = check_config(resolved_home, is_windows=IS_WINDOWS)
    runtime_checks, node_path = check_runtimes()
    sync_checks = check_sync(
        resolved_home,
        default_home=default_home,
        node_path=node_path,
        is_windows=IS_WINDOWS,
    )
    return DoctorReport(
        version=__version__,
        platform=sys.platform,
        home=str(resolved_home),
        checks=(*config_checks, *runtime_checks, *sync_checks),
    )


def format_report(report: DoctorReport) -> str:
    """Render a DoctorReport as grouped human-readable text."""
    lines = [
        f"agentkit doctor {report.version} ({report.platform})",
        f"home: {report.home}",
    ]
    current_section: str | None = None
    for check in report.checks:
        if check.section != current_section:
            lines.extend(["", f"[{check.section}]"])
            current_section = check.section
        lines.append(f"  {check.status:<5} {check.name:<16} {check.summary}")
        for item in check.detail:
            lines.append(f"        {item}")
        if check.hint is not None:
            lines.append(f"        hint: {check.hint}")
    lines.extend(
        [
            "",
            f"Summary: {report.ok_count} ok, {report.warn_count} warning(s), {report.error_count} error(s)",
        ]
    )
    return "\n".join(lines) + "\n"


def _nonempty_path(raw: str) -> Path:
    if not raw.strip():
        raise argparse.ArgumentTypeError("path must not be empty")
    return Path(raw)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit doctor` CLI and return exit code 0 if clean, 1 on errors."""
    parser = argparse.ArgumentParser(
        prog="agentkit doctor",
        description="Read-only diagnostics for agentkit config, runtimes, and global sync.",
    )
    parser.add_argument(
        "--home", type=_nonempty_path, default=None, help="Override home directory."
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON output."
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_doctor(home=args.home)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        sys.stdout.write(format_report(report))
    return 0 if report.ok else 1
