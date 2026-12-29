# Microsoft MXC (wxc-exec) lookup, launch request, and error recognition.

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from pathlib import PurePath
from typing import Any, Literal

from agentkit.agent._errors import ConfigError
from agentkit.agent._platform import find_program
from agentkit.agent._proc import windows_command_line

_ERROR_CODES = (
    "malformed_request",
    "unsupported_containment",
    "unsupported_phase",
    "backend_unavailable",
    "malformed_id",
    "stale_id",
    "not_provisioned",
    "not_started",
    "already_started",
    "already_stopped",
    "policy_validation",
    "backend_error",
)
_TIMEOUT_PREFIX = "script timed out after "


def read_mxc_error(stderr: bytes) -> Literal["timed_out", "failed"] | None:
    """Return what MXC reported about its own run, or None when it reported nothing."""
    for line in reversed(stderr.splitlines()):
        if not line.startswith(b'{"error":'):
            continue
        try:
            error = json.loads(line)["error"]
        except (ValueError, KeyError, TypeError):
            continue
        if not isinstance(error, dict):
            continue
        if error.get("code") in _ERROR_CODES:
            message = error.get("message")
            if isinstance(message, str) and message.startswith(_TIMEOUT_PREFIX):
                return "timed_out"
            return "failed"
    return None


def find_wxc_exec() -> str:
    """Find ``wxc-exec.exe`` in ``MXC_BIN_DIR`` (the MXC SDK's own setting) or on PATH."""
    arch = "arm64" if platform.machine().upper() == "ARM64" else "x64"
    bin_dir = os.environ.get("MXC_BIN_DIR", "")
    if os.path.isabs(bin_dir):
        candidate = os.path.join(bin_dir, arch, "wxc-exec.exe")
        if os.path.isfile(candidate):
            return candidate
    found = find_program("wxc-exec")
    if found is None:
        raise ConfigError(
            "wxc-exec.exe not found: install @microsoft/mxc-sdk 1.3 or later and set"
            " MXC_BIN_DIR to its bin directory"
        )
    return found


def build_request(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: PurePath,
    timeout_seconds: float,
    readwrite: Sequence[PurePath],
    readonly: Sequence[PurePath],
) -> dict[str, Any]:
    """Build one MXC 1.0.0 request for a process that reaches only the given paths."""
    container: dict[str, Any] = {"ui": {"isolation": "container"}}
    system_drive = env.get("SYSTEMDRIVE", "").lower()
    if cwd.drive.lower() != system_drive:
        # PowerShell silently starts elsewhere when it cannot list another drive's root.
        container["filesystem"] = {"enumeratePaths": [cwd.anchor]}
    return {
        "version": "1.0.0",
        "containment": "processcontainer",
        "process": {
            "commandLine": windows_command_line(argv),
            "cwd": str(cwd),
            "env": [f"{key}={value}" for key, value in sorted(env.items())],
            "timeout": max(1, round(timeout_seconds * 1000)),
        },
        "filesystem": {
            "readwritePaths": [str(path) for path in readwrite],
            "readonlyPaths": [str(path) for path in dict.fromkeys(readonly)],
        },
        "network": {"egress": {"default": "allow"}},
        "ui": {"disable": False, "clipboard": "none", "injection": False},
        "processContainer": container,
        "telemetry": {"enabled": False},
    }
