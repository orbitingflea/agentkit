"""Test-only audit-hook kill-sweep lever (loaded via PYTHONPATH in subprocess tests)."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

_raw_kill = os.environ.pop("AGENTKIT_HELPER_KILL_AT", "")
_raw_scope = os.environ.pop("AGENTKIT_HELPER_KILL_SCOPE", "")

if _raw_kill:
    _kill_at = int(_raw_kill)
    _scope = str(Path(_raw_scope).resolve()) if _raw_scope else ""
    _count = 0

    def _in_scope(val: object) -> bool:
        if not _scope:
            return True
        if not isinstance(val, (str, bytes, os.PathLike)):
            return False
        text = os.fsdecode(val)
        return text == _scope or text.startswith(_scope + os.sep)

    def _is_write_open(mode: object, flags: object) -> bool:
        if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
            return True
        if isinstance(flags, int):
            write_bits = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            return bool(flags & write_bits)
        return False

    def _hook(event: str, args: tuple[object, ...]) -> None:
        global _count
        hit = False
        if event == "subprocess.Popen":
            hit = True
        elif event == "os.rename" and len(args) >= 2:
            hit = _in_scope(args[0]) or _in_scope(args[1])
        elif event == "os.remove" and args:
            hit = _in_scope(args[0])
        elif event == "open" and len(args) >= 3:
            hit = _in_scope(args[0]) and _is_write_open(args[1], args[2])
        if not hit:
            return
        _count += 1
        if _count == _kill_at:
            os.kill(os.getpid(), signal.SIGKILL)

    sys.addaudithook(_hook)
