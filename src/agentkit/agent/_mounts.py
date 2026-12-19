# Sandbox mount and working-directory validation (best effort, see REVIEW.md).

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Final

from agentkit.agent._errors import ConfigError

DEFAULT_SANDBOX_CWD: Final = PurePosixPath("/work")
RESERVED_MOUNT_ROOTS: Final[tuple[PurePosixPath, ...]] = tuple(
    PurePosixPath(p)
    for p in (
        "/bin",
        "/dev",
        "/etc",
        "/home",
        "/lib",
        "/lib32",
        "/lib64",
        "/libx32",
        "/nix",
        "/proc",
        "/run",
        "/sbin",
        "/sys",
        "/tmp",
        "/usr",
        "/var",
        "/work",
    )
)


def _check_sandbox_path(path: object, label: str) -> PurePosixPath:
    # One leading slash, no NUL, no "..": PurePosixPath keeps a leading "//".
    if not isinstance(path, PurePosixPath):
        raise ConfigError(f"{label} must be a PurePosixPath, not {type(path).__name__}")
    text = str(path)
    if not text.startswith("/") or text.startswith("//"):
        raise ConfigError(f"{label} must start with a single '/': {text!r}")
    if "\0" in text or ".." in path.parts:
        raise ConfigError(f"{label} must not contain NUL or '..': {text!r}")
    return path


def _host_path(host: object, target: PurePosixPath) -> Path:
    if not isinstance(host, Path) or "\0" in str(host):
        raise ConfigError(f"mount {target} host path must be a Path without NUL")
    try:
        real = Path(os.path.realpath(host.expanduser()))
        os.stat(real)
    except FileNotFoundError as exc:
        raise ConfigError(f"mount host path does not exist: {host}") from exc
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"cannot check mount host path {host}: {exc}") from exc
    return real


def validate_mounts(
    mounts: Mapping[PurePosixPath, Path],
) -> Mapping[PurePosixPath, Path]:
    """Validate and freeze non-overlapping absolute read-only mount targets."""
    if not isinstance(mounts, Mapping):
        raise ConfigError("mounts must be a mapping of PurePosixPath to Path")
    checked: dict[PurePosixPath, Path] = {}
    for raw_target, host in mounts.items():
        target = _check_sandbox_path(raw_target, "mount target")
        if target == PurePosixPath("/"):
            raise ConfigError("mount target cannot be '/'")
        for reserved in RESERVED_MOUNT_ROOTS:
            if target.is_relative_to(reserved):
                raise ConfigError(f"mount target {target} is under reserved {reserved}")
        checked[target] = _host_path(host, target)
    targets = sorted(checked, key=str)
    for i, first in enumerate(targets):
        for second in targets[i + 1 :]:
            if second.is_relative_to(first) or first.is_relative_to(second):
                raise ConfigError(f"overlapping mount targets: {first} and {second}")
    return MappingProxyType(checked)


def validate_cwd(
    cwd: PurePosixPath, mounts: Mapping[PurePosixPath, Path]
) -> PurePosixPath:
    _check_sandbox_path(cwd, "cwd")
    if cwd == DEFAULT_SANDBOX_CWD or any(cwd.is_relative_to(t) for t in mounts):
        return cwd
    raise ConfigError(f"cwd {cwd} is neither {DEFAULT_SANDBOX_CWD} nor inside a mount")


def build_mounts_map(
    entries: Sequence[tuple[PurePosixPath, Path]],
) -> Mapping[PurePosixPath, Path]:
    """Reject duplicate targets and return a validated read-only mount mapping."""
    pairs = list(entries)
    targets = [target for target, _ in pairs]
    if len(set(targets)) != len(targets):
        raise ConfigError("duplicate mount target")
    return validate_mounts(dict(pairs))
