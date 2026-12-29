# Platform rules shared by the launcher: home variables, variable names, programs.

from __future__ import annotations

import os
import shlex
import shutil
import sys
from collections.abc import Mapping

IS_WINDOWS: bool = sys.platform == "win32"
_DEFAULT_PATH = "" if IS_WINDOWS else "/usr/bin:/bin"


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
