"""Read-only diagnostics for agentkit config, runtimes, helpers, agents, subscriptions, and sync."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit import __version__
from agentkit.agent._errors import SubscriptionError
from agentkit.agent._platform import IS_WINDOWS, clean_windows_path, find_command
from agentkit.agent._sub_scope import dir_chain
from agentkit.agent._sub_state import parse_state
from agentkit.modules import MODULES, WINDOWS_MODULES, enabled

Status = Literal["ok", "warn", "error"]

_MIN_NODE = (22, 18, 0)
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_MAX_DETAIL_LINES = 20
_SUBPROC_TIMEOUT_S = 15.0
_AGENT_CLIS: tuple[str, ...] = ("claude", "codex", "agy")
_RUST_HELPERS: tuple[tuple[str, str | None, bool], ...] = (
    ("agentkit-hooks-runner", "AGENTKIT_HOOKS_RUNNER_BIN", True),
    ("agentkit-t3-command-check", None, False),
)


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
    project: str | None = None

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
        payload: dict[str, Any] = {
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
        if self.project is not None:
            payload["project"] = self.project
        return payload


def _bounded(lines: list[str]) -> tuple[str, ...]:
    if len(lines) <= _MAX_DETAIL_LINES:
        return tuple(lines)
    extra = len(lines) - _MAX_DETAIL_LINES
    return (*lines[:_MAX_DETAIL_LINES], f"... and {extra} more")


def _is_executable_file(path: Path, *, is_windows: bool) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    return is_windows or os.access(path, os.X_OK)


def _find_windows_exe(name: str, *, path: str | None = None) -> str | None:
    return find_command(name, path=path, is_windows=True, pathext=".EXE")


def _kernel_path(path: Path, *, expand_user: bool = True) -> Path:
    expanded = Path(os.path.expanduser(os.fspath(path))) if expand_user else path
    absolute = expanded if expanded.is_absolute() else Path.cwd() / expanded
    try:
        return absolute.resolve(strict=True)
    except OSError:
        return absolute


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
    """Validate module switches in config.json via agentkit.modules.enabled."""
    if not home.is_dir():
        return [
            DoctorCheck(
                "config", "home", "error", f"home directory does not exist: {home}"
            )
        ]
    try:
        active = enabled(home)
    except (ValueError, TypeError) as exc:
        return [DoctorCheck("config", "modules", "error", str(exc))]
    return [_module_summary(active, is_windows=is_windows)]


def check_runtimes(
    *, is_windows: bool = IS_WINDOWS, path: str | None = None
) -> tuple[list[DoctorCheck], str | None]:
    """Check Python, Node.js (>= 22.18), and git availability."""
    py_ver = f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks: list[DoctorCheck] = [DoctorCheck("runtimes", "python", "ok", py_ver)]

    node_path = find_command("node", path=path, is_windows=is_windows)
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
        node_env = os.environ.copy()
        if is_windows:
            node_env["PATH"] = clean_windows_path(
                node_env.get("PATH", "") if path is None else path,
                prepend_dir=os.path.dirname(node_path),
            )
            node_env["NoDefaultCurrentDirectoryInExePath"] = "1"
        try:
            proc = subprocess.run(
                [node_path, "--version"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                env=node_env,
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

    if is_windows:
        git_path = _find_windows_exe("git", path=path)
        if git_path:
            checks.append(DoctorCheck("runtimes", "git", "ok", git_path))
        elif git_wrapper := find_command("git", path=path, is_windows=True):
            checks.append(
                DoctorCheck(
                    "runtimes",
                    "git",
                    "error",
                    f"{git_wrapper} (wrapper; project sync requires git.exe)",
                    hint="put git.exe on PATH",
                )
            )
        else:
            checks.append(DoctorCheck("runtimes", "git", "error", "not found on PATH"))
    else:
        git_path = find_command("git", path=path, is_windows=False)
        checks.append(
            DoctorCheck("runtimes", "git", "ok", git_path)
            if git_path
            else DoctorCheck("runtimes", "git", "error", "not found on PATH")
        )
    return checks, usable_node


def check_helpers(
    home: Path,
    *,
    is_windows: bool = IS_WINDOWS,
    path: str | None = None,
    repo_root: Path | None = None,
) -> list[DoctorCheck]:
    """Check native Rust helper binaries via env overrides, PATH, checkout, and install dir."""
    if is_windows:
        return [
            DoctorCheck("helpers", "hooks-rs", "ok", "skipped (not used on Windows)")
        ]
    checkout_release = (
        (repo_root if repo_root is not None else Path(__file__).resolve().parents[2])
        / "hooks-rs"
        / "target"
        / "release"
    )
    checks: list[DoctorCheck] = []
    for binary, env_var, check_installed in _RUST_HELPERS:
        if env_var is not None:
            override = os.environ.get(env_var, "").strip()
            if override:
                if _is_executable_file(Path(override), is_windows=is_windows):
                    checks.append(
                        DoctorCheck(
                            "helpers", binary, "ok", f"{override} (via {env_var})"
                        )
                    )
                else:
                    checks.append(
                        DoctorCheck(
                            "helpers",
                            binary,
                            "error",
                            f"{env_var} is not an executable file: {override}",
                        )
                    )
                continue
        on_path = find_command(binary, path=path, is_windows=is_windows)
        if on_path:
            checks.append(DoctorCheck("helpers", binary, "ok", on_path))
            continue
        checkout_bin = checkout_release / binary
        if _is_executable_file(checkout_bin, is_windows=is_windows):
            checks.append(
                DoctorCheck("helpers", binary, "ok", f"{checkout_bin} (checkout)")
            )
            continue
        if check_installed:
            installed_bin = home / ".agentkit" / "hooks-runner" / binary
            if _is_executable_file(installed_bin, is_windows=is_windows):
                checks.append(
                    DoctorCheck(
                        "helpers",
                        binary,
                        "warn",
                        f"not found on PATH or checkout (only installed copy at {installed_bin})",
                        hint=f"put {binary} on PATH, build hooks-rs, or set {env_var}",
                    )
                )
                continue
        checks.append(
            DoctorCheck(
                "helpers",
                binary,
                "warn",
                "not found on PATH",
                hint=f"build hooks-rs or install {binary}",
            )
        )
    return checks


def check_agents(
    *, is_windows: bool = IS_WINDOWS, path: str | None = None
) -> list[DoctorCheck]:
    """Check installed built-in agent CLIs via env overrides and PATH."""
    checks: list[DoctorCheck] = []
    for runner in _AGENT_CLIS:
        env_var = f"AGENTKIT_{runner.upper()}_BIN"
        override = os.environ.get(env_var, "")
        if is_windows:
            if override:
                if not _is_executable_file(Path(override), is_windows=True):
                    checks.append(
                        DoctorCheck(
                            "agents",
                            runner,
                            "error",
                            f"{env_var} is not an executable file: {override}",
                        )
                    )
                elif not override.lower().endswith(".exe"):
                    checks.append(
                        DoctorCheck(
                            "agents",
                            runner,
                            "error",
                            f"{override} (via {env_var}; Windows launcher requires .exe)",
                        )
                    )
                else:
                    checks.append(
                        DoctorCheck(
                            "agents", runner, "ok", f"{override} (via {env_var})"
                        )
                    )
                continue
            exe_found = _find_windows_exe(runner, path=path)
            if exe_found:
                checks.append(DoctorCheck("agents", runner, "ok", exe_found))
                continue
            wrapper = find_command(runner, path=path, is_windows=True)
            if wrapper:
                checks.append(
                    DoctorCheck(
                        "agents",
                        runner,
                        "warn",
                        f"{wrapper} (wrapper; set {env_var} to {runner}.exe for headless runs)",
                    )
                )
            else:
                checks.append(
                    DoctorCheck("agents", runner, "warn", "not found on PATH")
                )
            continue

        on_path = find_command(runner, path=path, is_windows=False)
        if override:
            if not _is_executable_file(Path(override), is_windows=False):
                checks.append(
                    DoctorCheck(
                        "agents",
                        runner,
                        "error",
                        f"{env_var} is not an executable file: {override}",
                    )
                )
            elif on_path:
                checks.append(
                    DoctorCheck(
                        "agents",
                        runner,
                        "ok",
                        f"{on_path} (sandbox override: {override} via {env_var})",
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        "agents",
                        runner,
                        "warn",
                        f"{override} (via {env_var}; not found on PATH for host runs)",
                    )
                )
            continue
        if not on_path:
            checks.append(DoctorCheck("agents", runner, "warn", "not found on PATH"))
        else:
            checks.append(DoctorCheck("agents", runner, "ok", on_path))
    return checks


def _read_subscription_file(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SubscriptionError("not a regular file")
        with open(fd, "rb", closefd=False) as fh:
            return fh.read()
    finally:
        os.close(fd)


def check_subscriptions(
    home: Path, *, is_windows: bool = IS_WINDOWS
) -> list[DoctorCheck]:
    """Validate saved session subscription state read-only without creating files or calling os.utime."""
    if is_windows:
        return [
            DoctorCheck("subscriptions", "state", "ok", "skipped (not used on Windows)")
        ]
    if not home.is_dir():
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "warn",
                "skipped (home directory does not exist)",
            )
        ]
    agentkit_dir = home / ".agentkit"
    try:
        base_stat = os.stat(agentkit_dir)
    except FileNotFoundError:
        return [DoctorCheck("subscriptions", "state", "ok", "no saved scopes")]
    except OSError as exc:
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "error",
                f"cannot inspect {agentkit_dir}: {exc}",
            )
        ]
    if not stat.S_ISDIR(base_stat.st_mode):
        return [
            DoctorCheck(
                "subscriptions", "state", "error", f"{agentkit_dir} is not a directory"
            )
        ]

    try:
        cur = dir_chain(agentkit_dir, ("state", "subscriptions"), create=False)
    except SubscriptionError as exc:
        return [DoctorCheck("subscriptions", "state", "error", str(exc))]
    if cur is None:
        return [DoctorCheck("subscriptions", "state", "ok", "no saved scopes")]

    try:
        with os.scandir(cur) as it:
            entries = sorted(it, key=lambda item: item.name)
    except OSError as exc:
        return [
            DoctorCheck("subscriptions", "state", "error", f"cannot read {cur}: {exc}")
        ]

    valid_scopes = 0
    total_entries = 0
    errors: list[str] = []
    missing_entries: list[str] = []
    seen_missing: set[str] = set()
    for entry in entries:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        file_path = cur / entry.name
        try:
            raw = _read_subscription_file(file_path)
            state = parse_state(file_path, raw)
        except FileNotFoundError:
            continue
        except (OSError, SubscriptionError) as exc:
            errors.append(f"{entry.name}: {exc}")
            continue
        valid_scopes += 1
        total_entries += len(state.entries)
        for subscribed in state.entries:
            if subscribed not in seen_missing and not os.path.isfile(subscribed):
                seen_missing.add(subscribed)
                missing_entries.append(subscribed)

    if errors:
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "error",
                f"{len(errors)} corrupt scope file(s) ({valid_scopes} valid)",
                detail=_bounded(errors),
            )
        ]
    if valid_scopes == 0:
        return [DoctorCheck("subscriptions", "state", "ok", "no saved scopes")]
    if missing_entries:
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "warn",
                f"{valid_scopes} scope(s), {len(missing_entries)} missing subscribed file(s)",
                detail=_bounded(missing_entries),
            )
        ]
    return [
        DoctorCheck(
            "subscriptions",
            "state",
            "ok",
            f"{valid_scopes} scope(s), {total_entries} subscribed file(s)",
        )
    ]


def _run_sync_check(
    name: str,
    home: Path,
    *,
    node_path: str | None,
    extra_args: Sequence[str],
    target_dir: Path | None = None,
    is_windows: bool = IS_WINDOWS,
) -> DoctorCheck:
    if not home.is_dir():
        return DoctorCheck(
            "sync", name, "warn", "skipped (home directory does not exist)"
        )
    if target_dir is not None and not target_dir.is_dir():
        msg = (
            f"project path is not a directory: {target_dir}"
            if target_dir.exists()
            else f"project directory does not exist: {target_dir}"
        )
        return DoctorCheck("sync", name, "error", msg)
    if node_path is None:
        return DoctorCheck("sync", name, "warn", "skipped (requires Node.js 22.18+)")
    root = Path(__file__).resolve().parent
    script = root / "_sync" / "sync" / "cli.ts"
    env = os.environ.copy()
    env["AGENTKIT_ASSETS_DIR"] = str(root / "assets")
    runner = find_command("agentkit-hooks-runner", is_windows=is_windows)
    if runner:
        env.setdefault("AGENTKIT_HOOKS_RUNNER_BIN", runner)
    if is_windows:
        git_path = _find_windows_exe("git")
        env["PATH"] = clean_windows_path(
            env.get("PATH", ""),
            prepend_dir=os.path.dirname(git_path) if git_path else None,
        )
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    try:
        proc = subprocess.run(
            [node_path, str(script), "check", "--home", str(home), *extra_args],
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
        return DoctorCheck("sync", name, "error", f"could not run sync check: {exc}")

    stdout_lines = [
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip() and line.strip() != "In sync."
    ]
    if proc.returncode == 0:
        return DoctorCheck("sync", name, "ok", "in sync", detail=_bounded(stdout_lines))
    if stdout_lines:
        ordered = [
            *(
                line
                for line in stdout_lines
                if not line.startswith(("note:", "recent failure:"))
            ),
            *(
                line
                for line in stdout_lines
                if line.startswith(("note:", "recent failure:"))
            ),
        ]
        summary = "out of sync"
    else:
        ordered = [line.strip() for line in proc.stderr.splitlines() if line.strip()]
        summary = f"check exited {proc.returncode}"
    return DoctorCheck("sync", name, "error", summary, detail=_bounded(ordered))


def check_sync(
    home: Path,
    *,
    node_path: str | None,
    project: Path | None = None,
    is_windows: bool = IS_WINDOWS,
) -> list[DoctorCheck]:
    """Delegate global and optional project verification to sync/cli.ts check."""
    checks = [
        _run_sync_check(
            "global",
            home,
            node_path=node_path,
            extra_args=("global",),
            is_windows=is_windows,
        )
    ]
    if project is not None:
        resolved_project = _kernel_path(project)
        checks.append(
            _run_sync_check(
                "project",
                home,
                node_path=node_path,
                extra_args=("project", str(resolved_project)),
                target_dir=resolved_project,
                is_windows=is_windows,
            )
        )
    return checks


def run_doctor(
    *, home: Path | None = None, project: Path | None = None
) -> DoctorReport:
    """Run all read-only host diagnostic checks for home and optional project."""
    resolved_home = (
        _kernel_path(home)
        if home is not None
        else _kernel_path(Path.home(), expand_user=False)
    )
    resolved_project = _kernel_path(project) if project is not None else None
    config_checks = check_config(resolved_home, is_windows=IS_WINDOWS)
    runtime_checks, node_path = check_runtimes()
    helper_checks = check_helpers(resolved_home, is_windows=IS_WINDOWS)
    agent_checks = check_agents(is_windows=IS_WINDOWS)
    subscription_checks = check_subscriptions(resolved_home, is_windows=IS_WINDOWS)
    sync_checks = check_sync(
        resolved_home, node_path=node_path, project=resolved_project
    )
    return DoctorReport(
        version=__version__,
        platform=sys.platform,
        home=str(resolved_home),
        project=str(resolved_project) if resolved_project is not None else None,
        checks=(
            *config_checks,
            *runtime_checks,
            *helper_checks,
            *agent_checks,
            *subscription_checks,
            *sync_checks,
        ),
    )


def format_report(report: DoctorReport) -> str:
    """Render a DoctorReport as grouped human-readable text."""
    lines = [
        f"agentkit doctor {report.version} ({report.platform})",
        f"home: {report.home}",
    ]
    if report.project is not None:
        lines.append(f"project: {report.project}")
    section_widths: dict[str, int] = {}
    for check in report.checks:
        section_widths[check.section] = max(
            section_widths.get(check.section, 16), len(check.name)
        )
    current_section: str | None = None
    for check in report.checks:
        if check.section != current_section:
            lines.extend(["", f"[{check.section}]"])
            current_section = check.section
        width = section_widths[check.section]
        lines.append(f"  {check.status:<5} {check.name:<{width}} {check.summary}")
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
        description="Read-only diagnostics for agentkit config, runtimes, helpers, agents, subscriptions, and sync.",
    )
    parser.add_argument(
        "--home", type=_nonempty_path, default=None, help="Override home directory."
    )
    parser.add_argument(
        "--project",
        type=_nonempty_path,
        default=None,
        help="Also check project-level sync for this folder.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON output."
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_doctor(home=args.home, project=args.project)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        sys.stdout.write(format_report(report))
    return 0 if report.ok else 1
