"""Binary, runtime, and agent CLI/home diagnostics for agentkit doctor."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from agentkit._doctor._types import DoctorCheck

_MIN_NODE = (22, 18, 0)
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_AGENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("claude", ".claude", "AGENTKIT_CLAUDE_BIN"),
    ("codex", ".codex", "AGENTKIT_CODEX_BIN"),
    ("agy", ".gemini", "AGENTKIT_AGY_BIN"),
)


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _resolve_binary(
    program: str, env_var: str | None = None
) -> tuple[str | None, str | None]:
    if env_var is not None:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            candidate = Path(raw)
            if _is_executable_file(candidate):
                return str(candidate), None
            return None, f"{env_var} points to missing or non-executable file: {raw}"
    return shutil.which(program), None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65_536):
            digest.update(chunk)
    return digest.hexdigest()


def _check_node() -> tuple[DoctorCheck, str | None]:
    node = shutil.which("node")
    if not node:
        return (
            DoctorCheck(
                "binaries",
                "node",
                "error",
                "not found on PATH",
                hint="install Node.js 22.18 or newer (needed for sync, check, and hooks)",
            ),
            None,
        )
    try:
        proc = subprocess.run(
            [node, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            DoctorCheck("binaries", "node", "error", f"could not run {node}: {exc}"),
            None,
        )
    raw = proc.stdout.strip() or proc.stderr.strip()
    match = _NODE_VERSION_RE.search(raw)
    if proc.returncode != 0 or match is None:
        return (
            DoctorCheck(
                "binaries",
                "node",
                "error",
                f"unexpected version output from {node}: {raw or f'exit {proc.returncode}'}",
            ),
            None,
        )
    parsed = tuple(int(part) for part in match.groups())
    if parsed < _MIN_NODE:
        return (
            DoctorCheck(
                "binaries",
                "node",
                "error",
                f"{raw} at {node} is below minimum 22.18.0",
                hint="upgrade Node.js to 22.18 or newer",
            ),
            None,
        )
    return DoctorCheck("binaries", "node", "ok", f"{raw} ({node})"), node


def _check_hooks_runner(home: Path) -> tuple[DoctorCheck, str | None]:
    source, env_err = _resolve_binary(
        "agentkit-hooks-runner", "AGENTKIT_HOOKS_RUNNER_BIN"
    )
    if env_err is not None:
        return DoctorCheck("binaries", "agentkit-hooks-runner", "error", env_err), None
    if source is None:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                "not found on PATH or AGENTKIT_HOOKS_RUNNER_BIN",
                hint="cargo install --locked --path hooks-rs/program",
            ),
            None,
        )
    installed = home / ".agentkit" / "hooks-runner" / "agentkit-hooks-runner"
    try:
        inst_stat = os.lstat(installed)
    except FileNotFoundError:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "warn",
                f"source at {source}, not installed in {installed.parent}",
                hint="run: agentkit sync global (or agentkit hooks setup)",
            ),
            source,
        )
    except OSError as exc:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                f"cannot inspect {installed}: {exc}",
            ),
            source,
        )
    if not stat.S_ISREG(inst_stat.st_mode):
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                f"{installed} is not a regular file",
                hint="remove it and run: agentkit sync global",
            ),
            source,
        )
    try:
        same = _file_sha256(Path(source)) == _file_sha256(installed)
    except OSError as exc:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                f"cannot compare runner binaries: {exc}",
            ),
            source,
        )
    if not same:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "warn",
                f"installed copy differs from {source}",
                hint="run: agentkit sync global (or agentkit hooks setup)",
            ),
            source,
        )
    return (
        DoctorCheck(
            "binaries", "agentkit-hooks-runner", "ok", f"up to date ({source})"
        ),
        source,
    )


def _check_optional_binary(
    program: str,
    env_var: str | None,
    *,
    missing_hint: str,
) -> DoctorCheck:
    found, env_err = _resolve_binary(program, env_var)
    if env_err is not None:
        return DoctorCheck("binaries", program, "error", env_err)
    if found is None:
        return DoctorCheck(
            "binaries", program, "warn", "not found on PATH", hint=missing_hint
        )
    return DoctorCheck("binaries", program, "ok", found)


def check_binaries(
    home: Path,
    active_modules: frozenset[str],
    *,
    is_windows: bool,
    platform_name: str,
) -> tuple[list[DoctorCheck], str | None, str | None]:
    """Check Python, Node.js, git, native binaries, and sandbox/helper tools."""
    checks: list[DoctorCheck] = [
        DoctorCheck(
            "binaries",
            "python",
            "ok",
            f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        )
    ]
    node_check, node_path = _check_node()
    checks.append(node_check)

    git_path = shutil.which("git")
    checks.append(
        DoctorCheck("binaries", "git", "ok", git_path)
        if git_path
        else DoctorCheck(
            "binaries",
            "git",
            "error",
            "not found on PATH",
            hint="install git (needed for project sync, review, doc, and memory)",
        )
    )

    runner_path: str | None = None
    if is_windows:
        mxc_dir = os.environ.get("MXC_BIN_DIR", "").strip()
        if not mxc_dir:
            checks.append(
                DoctorCheck(
                    "binaries",
                    "mxc",
                    "warn",
                    "MXC_BIN_DIR is unset",
                    hint="set MXC_BIN_DIR to use SandboxWorkspace on Windows",
                )
            )
        elif Path(mxc_dir).is_dir():
            checks.append(DoctorCheck("binaries", "mxc", "ok", mxc_dir))
        else:
            checks.append(
                DoctorCheck(
                    "binaries",
                    "mxc",
                    "error",
                    f"MXC_BIN_DIR does not exist: {mxc_dir}",
                )
            )
    else:
        runner_check, runner_path = _check_hooks_runner(home)
        checks.append(runner_check)
        checks.append(
            _check_optional_binary(
                "agentkit-session-reader",
                "AGENTKIT_SESSION_READER_BIN",
                missing_hint="needed for agentkit view and PostCompact restoration",
            )
        )
        if "store" in active_modules:
            checks.append(
                _check_optional_binary(
                    "agentkit-store-core",
                    "AGENTKIT_STORE_CORE_BIN",
                    missing_hint="needed for agentkit store",
                )
            )
        if "chat" in active_modules:
            checks.append(
                _check_optional_binary(
                    "agentkit-delivery-core",
                    "AGENTKIT_DELIVERY_CORE_BIN",
                    missing_hint="needed for agentkit chat",
                )
            )
        if platform_name == "linux":
            checks.append(
                _check_optional_binary(
                    "bwrap",
                    None,
                    missing_hint="needed for Linux SandboxWorkspace; HostWorkspace still works",
                )
            )
            checks.append(
                _check_optional_binary(
                    "memrun",
                    None,
                    missing_hint="optional; needed when memory_limit_mb > 0",
                )
            )
    checks.append(
        _check_optional_binary(
            "rg",
            None,
            missing_hint="optional; recommended for fast code search",
        )
    )
    return checks, node_path, runner_path


def check_agents(home: Path) -> list[DoctorCheck]:
    """Check Claude Code, Codex, and agy binaries and config directories."""
    checks: list[DoctorCheck] = []
    any_present = False
    for name, folder_name, env_var in _AGENT_SPECS:
        cli_path, env_err = _resolve_binary(name, env_var)
        home_dir = home / folder_name
        home_exists = home_dir.is_dir()
        home_bad = os.path.lexists(home_dir) and not home_exists
        if cli_path is not None or home_exists or home_bad:
            any_present = True
        if env_err is not None:
            checks.append(DoctorCheck("agents", name, "error", env_err))
        elif home_bad:
            checks.append(
                DoctorCheck(
                    "agents",
                    name,
                    "error",
                    f"config path {home_dir} exists but is not a directory",
                )
            )
        elif cli_path is not None and home_exists:
            checks.append(
                DoctorCheck("agents", name, "ok", f"CLI {cli_path}, home {home_dir}")
            )
        elif cli_path is not None:
            checks.append(
                DoctorCheck(
                    "agents",
                    name,
                    "warn",
                    f"CLI {cli_path}, config folder {home_dir} missing",
                    hint="create or initialize the agent before running agentkit sync global",
                )
            )
        elif home_exists:
            checks.append(
                DoctorCheck(
                    "agents",
                    name,
                    "warn",
                    f"config folder {home_dir} exists, CLI not found on PATH",
                )
            )
        else:
            checks.append(DoctorCheck("agents", name, "ok", "not installed"))
    if not any_present:
        checks.append(
            DoctorCheck(
                "agents",
                "summary",
                "warn",
                f"no agent CLI or config folder found under {home}",
            )
        )
    return checks
