"""Quoting for commands shown to the user."""

from __future__ import annotations

import shlex
import sys


def shell_quote(text: str) -> str:
    """Quote ``text`` for the shell of the host: PowerShell on Windows, else POSIX sh."""
    if sys.platform == "win32":
        return "'" + text.replace("'", "''") + "'"
    return shlex.quote(text)
