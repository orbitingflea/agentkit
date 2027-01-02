"""Binary, runtime, and agent CLI/home diagnostics for agentkit doctor."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from agentkit._doctor._types import DoctorCheck, format_cli_hint

_MIN_NODE = (22, 18, 0)
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_AGENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("claude", ".claude", "AGENTKIT_CLAUDE_BIN"),
    ("codex", ".codex", "AGENTKIT_CODEX_BIN"),
    ("agy", ".gemini", "AGENTKIT_AGY_BIN"),
)


def _is_executable_file(path: Path) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(st.st_mode)
        and (sys.platform == "win32" or bool(st.st_mode & 0o111))
        and os.access(path, os.X_OK)
    )


def _find_windows_exe(program: str) -> str | None:
    filename = program if program.lower().endswith(".exe") else f"{program}.exe"
    if os.path.dirname(filename):
        resolved = os.path.abspath(filename)
        return resolved if os.path.isfile(resolved) else None
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        cleaned = entry.strip('"')
        if not cleaned:
            continue
        candidate = os.path.join(cleaned, filename)
        if os.path.isabs(candidate) and os.path.isfile(candidate):
            return candidate
    return None


def _resolve_binary(
    program: str,
    env_var: str | None = None,
    *,
    is_windows: bool = False,
    require_exe_on_windows: bool = False,
) -> tuple[str | None, str | None]:
    if env_var is not None:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            if not os.path.dirname(raw):
                if is_windows and require_exe_on_windows:
                    if not raw.lower().endswith(".exe"):
                        return (
                            None,
                            f"{env_var} must point to an existing {program}.exe file: {raw}",
                        )
                    found_bare = _find_windows_exe(raw)
                    if found_bare is not None:
                        return found_bare, None
                    return (
                        None,
                        f"{env_var} must point to an existing {program}.exe file: {raw}",
                    )
                found_bare = shutil.which(raw)
                if found_bare is not None:
                    return found_bare, None
                return (
                    None,
                    f"{env_var} points to missing or non-executable file: {raw}",
                )
            candidate = Path(os.path.abspath(raw))
            if is_windows and require_exe_on_windows:
                if candidate.name.lower().endswith(".exe") and candidate.is_file():
                    return str(candidate), None
                return (
                    None,
                    f"{env_var} must point to an existing {program}.exe file: {raw}",
                )
            if _is_executable_file(candidate):
                return str(candidate), None
            return None, f"{env_var} points to missing or non-executable file: {raw}"
    if is_windows and require_exe_on_windows:
        exe = _find_windows_exe(program)
        if exe is not None:
            return exe, None
        fallback = shutil.which(program)
        if fallback is not None and not fallback.lower().endswith(".exe"):
            suffix = f"; set {env_var} to the {program}.exe file" if env_var else ""
            return (
                None,
                f"{program}.exe not found: script launcher ({fallback}) cannot be used{suffix}",
            )
        return None, None
    return shutil.which(program), None


def _checkout_hooks_runner() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "hooks-rs"
        / "target"
        / "release"
        / "agentkit-hooks-runner"
    )


def resolve_hooks_runner_source() -> tuple[str | None, str | None]:
    """Resolve agentkit-hooks-runner via env override, PATH, or checkout release build."""
    source, env_err = _resolve_binary(
        "agentkit-hooks-runner", "AGENTKIT_HOOKS_RUNNER_BIN"
    )
    if env_err is not None or source is not None:
        return source, env_err
    checkout = _checkout_hooks_runner()
    if _is_executable_file(checkout):
        return str(checkout), None
    return None, None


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
            encoding="utf-8",
            errors="replace",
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


def _check_hooks_runner(
    home: Path, *, default_home: Path
) -> tuple[DoctorCheck, str | None]:
    source, env_err = resolve_hooks_runner_source()
    if env_err is not None:
        return DoctorCheck("binaries", "agentkit-hooks-runner", "error", env_err), None
    if source is None:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                "not found on PATH, AGENTKIT_HOOKS_RUNNER_BIN, or checkout release build",
                hint="cargo install --locked --path hooks-rs/program",
            ),
            None,
        )
    sync_cmd = format_cli_hint(
        "sync", ["global"], home=home, default_home=default_home, is_windows=False
    )
    hooks_cmd = format_cli_hint(
        "hooks", ["setup"], home=home, default_home=default_home, is_windows=False
    )
    install_hint = f"run: {sync_cmd} (or {hooks_cmd})"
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
                hint=install_hint,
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
                hint=f"remove it and run: {sync_cmd}",
            ),
            source,
        )
    if not os.access(installed, os.X_OK) or (inst_stat.st_mode & 0o111) == 0:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "error",
                f"installed copy is not executable: {installed}",
                hint=install_hint,
            ),
            source,
        )
    if (inst_stat.st_mode & 0o7777) != 0o755:
        return (
            DoctorCheck(
                "binaries",
                "agentkit-hooks-runner",
                "warn",
                f"installed copy mode is {oct(inst_stat.st_mode & 0o7777)}, expected 0o755",
                hint=install_hint,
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
                hint=install_hint,
            ),
            source,
        )
    return (
        DoctorCheck(
            "binaries", "agentkit-hooks-runner", "ok", f"up to date ({source})"
        ),
        source,
    )


def _check_mxc() -> DoctorCheck:
    arch = "arm64" if platform.machine().upper() == "ARM64" else "x64"
    mxc_dir = os.environ.get("MXC_BIN_DIR", "").strip()
    if mxc_dir and os.path.isabs(mxc_dir):
        candidate = Path(mxc_dir) / arch / "wxc-exec.exe"
        if candidate.is_file():
            return DoctorCheck("binaries", "mxc", "ok", str(candidate))
    path_wxc = _find_windows_exe("wxc-exec")
    if mxc_dir:
        if path_wxc is not None:
            return DoctorCheck(
                "binaries",
                "mxc",
                "warn",
                f"MXC_BIN_DIR missing {arch}/wxc-exec.exe; using {path_wxc} from PATH",
            )
        return DoctorCheck(
            "binaries",
            "mxc",
            "error",
            f"MXC_BIN_DIR does not contain {arch}/wxc-exec.exe: {mxc_dir}",
            hint="install @microsoft/mxc-sdk 1.3 or later and set MXC_BIN_DIR to its bin directory",
        )
    if path_wxc is not None:
        return DoctorCheck("binaries", "mxc", "ok", path_wxc)
    return DoctorCheck(
        "binaries",
        "mxc",
        "warn",
        "wxc-exec.exe not found in MXC_BIN_DIR or PATH",
        hint="install @microsoft/mxc-sdk 1.3 or later and set MXC_BIN_DIR to use SandboxWorkspace on Windows",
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
    default_home: Path | None = None,
) -> tuple[list[DoctorCheck], str | None, str | None]:
    """Check Python, Node.js, git, native binaries, and sandbox/helper tools."""
    effective_default = default_home if default_home is not None else home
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
        checks.append(_check_mxc())
    else:
        runner_check, runner_path = _check_hooks_runner(
            home, default_home=effective_default
        )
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


def check_agents(home: Path, *, is_windows: bool = False) -> list[DoctorCheck]:
    """Check Claude Code, Codex, and agy binaries and config directories."""
    checks: list[DoctorCheck] = []
    any_present = False
    for name, folder_name, env_var in _AGENT_SPECS:
        cli_path, env_err = _resolve_binary(
            name,
            env_var,
            is_windows=is_windows,
            require_exe_on_windows=True,
        )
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
