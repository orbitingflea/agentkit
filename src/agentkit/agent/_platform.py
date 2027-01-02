# Platform rules shared by the launcher: home variables, variable names, programs.

from __future__ import annotations

import os
import shlex
import shutil
import sys
from collections.abc import Mapping

IS_WINDOWS: bool = sys.platform == "win32"
_DEFAULT_PATH = "" if IS_WINDOWS else "/usr/bin:/bin"
_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD"


def host_path() -> str:
    """Return the program search path of this process."""
    return os.environ.get("PATH", _DEFAULT_PATH)


def home_env(home: str) -> dict[str, str]:
    """Return the variables that make ``home`` the user's home for a child process."""
    if not IS_WINDOWS:
        return {"HOME": home}
    drive, tail = os.path.splitdrive(home)
    return {"HOME": home, "USERPROFILE": home, "HOMEDRIVE": drive, "HOMEPATH": tail}


def home_from_env(env: Mapping[str, str]) -> str | None:
    """Return the home directory that a child process with ``env`` would use."""
    return env.get("USERPROFILE" if IS_WINDOWS else "HOME") or None


def env_name(name: str) -> str:
    """Return the one spelling used to compare variable names, which Windows folds."""
    return name.upper() if IS_WINDOWS else name


def _is_windows_search_dir(entry: str) -> bool:
    if not os.path.isabs(entry):
        return False
    if sys.platform == "win32":
        return bool(os.path.splitdrive(entry)[0])
    return True


def clean_windows_path(path: str, *, prepend_dir: str | None = None) -> str:
    """Keep only absolute Windows PATH entries, optionally placing ``prepend_dir`` first."""
    sep = ";" if (sys.platform == "win32" or ";" in path) else os.pathsep
    cleaned: list[str] = []
    seen: set[str] = set()
    raw_entries = [prepend_dir] if prepend_dir else []
    raw_entries.extend(path.split(sep))
    for raw_entry in raw_entries:
        entry = raw_entry.strip().strip('"')
        if not entry or not _is_windows_search_dir(entry):
            continue
        key = entry.lower() if sys.platform == "win32" else entry
        if key not in seen:
            seen.add(key)
            cleaned.append(entry)
    return sep.join(cleaned)


def _windows_candidates(name: str, exts: tuple[str, ...]) -> tuple[str, ...]:
    lower_name = name.lower()
    if any(lower_name.endswith(ext.lower()) for ext in exts):
        return (name,)
    out: list[str] = []
    seen: set[str] = set()
    for ext in exts:
        variants = (ext.lower(),) if sys.platform == "win32" else (ext.lower(), ext)
        for variant in variants:
            cand = f"{name}{variant}"
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def find_command(
    name: str,
    path: str | None = None,
    *,
    is_windows: bool | None = None,
    pathext: str | None = None,
) -> str | None:
    """Find ``name`` on ``path`` without Windows CWD lookup; accepts wrappers like ``.cmd``."""
    windows = IS_WINDOWS if is_windows is None else is_windows
    if not name:
        return None
    if not windows:
        return shutil.which(name, path=path)
    raw_exts = (
        os.environ.get("PATHEXT", _DEFAULT_PATHEXT) if pathext is None else pathext
    )
    exts = tuple(
        ext if ext.startswith(".") else f".{ext}"
        for ext in (part.strip() for part in raw_exts.split(";"))
        if ext
    ) or (".COM", ".EXE", ".BAT", ".CMD")
    candidates = _windows_candidates(name, exts)
    if (
        os.path.dirname(name)
        or "/" in name
        or "\\" in name
        or os.path.splitdrive(name)[0]
    ):
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return None
    search_path = os.environ.get("PATH", "") if path is None else path
    sep = ";" if (sys.platform == "win32" or ";" in search_path) else os.pathsep
    for raw_entry in search_path.split(sep):
        entry = raw_entry.strip().strip('"')
        if not entry or not _is_windows_search_dir(entry):
            continue
        for candidate in candidates:
            full = os.path.join(entry, candidate)
            if os.path.isfile(full):
                return full
    return None


def find_program(name: str, path: str | None = None) -> str | None:
    """Find ``name`` by path or on ``path``; on Windows only a real ``.exe``."""
    if not IS_WINDOWS:
        return shutil.which(name, path=path)
    if not name:
        return None
    filename = name if name.lower().endswith(".exe") else f"{name}.exe"
    if os.path.dirname(filename):
        return filename if os.path.isfile(filename) else None
    for entry in (host_path() if path is None else path).split(os.pathsep):
        candidate = os.path.join(entry.strip('"'), filename)
        if os.path.isabs(candidate) and os.path.isfile(candidate):
            return candidate
    return None


def split_command(text: str) -> list[str]:
    """Split a command line by the quoting rules of the current platform."""
    if sys.platform == "win32":
        from agentkit.agent._win32 import split_command_line

        return split_command_line(text)
    return shlex.split(text)
