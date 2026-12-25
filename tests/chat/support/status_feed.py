"""Shared script-writing and process-group teardown audit helpers for status-feed tests."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest


def write_script(tmp_path: Path, name: str, body: str) -> list[str]:
    """Write a Python script in `tmp_path` and return an unbuffered invocation argv."""
    script = tmp_path / name
    script.write_text(body, encoding="utf-8")
    return [sys.executable, "-u", str(script)]


def copy_new_text(path: Path) -> str:
    """Return script lines that print all text added to `path`; they need `sys` and `time`."""
    return f"""
with open({str(path)!r}, encoding="utf-8") as added:
    while True:
        sys.stdout.write(added.read())
        sys.stdout.flush()
        time.sleep(0.02)
"""


class KillpgAudit:
    """Wrap `Popen` and `os.killpg` to detect any `killpg` on an already-reaped leader."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._lock = threading.Lock()
        self.procs: dict[int, subprocess.Popen[Any]] = {}
        self.calls: list[tuple[int, int, bool]] = []
        self.violations: list[tuple[int, int, int | None]] = []

        real_popen = subprocess.Popen
        real_killpg = os.killpg

        def tracked_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
            proc = real_popen(*args, **kwargs)
            with self._lock:
                self.procs[proc.pid] = proc
            return proc

        def audited_killpg(pgid: int, sig: int) -> None:
            with self._lock:
                proc = self.procs.get(pgid)
                if proc is not None:
                    reaped = (
                        proc.returncode is not None
                        or not Path(f"/proc/{pgid}").exists()
                    )
                    self.calls.append((pgid, sig, reaped))
                    if reaped:
                        self.violations.append((pgid, sig, proc.returncode))
            real_killpg(pgid, sig)

        monkeypatch.setattr(subprocess, "Popen", tracked_popen)
        monkeypatch.setattr(os, "killpg", audited_killpg)
