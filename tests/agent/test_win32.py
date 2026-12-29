from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from agentkit.agent._platform import split_command
from agentkit.agent._proc import ProcOutcome, run_process, spawn_process

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")

_WRITE_LATER = (
    "import pathlib, sys, time; time.sleep(3); pathlib.Path(sys.argv[1]).touch()"
)
_START_CHILD = (
    "import subprocess, sys;"
    f" subprocess.Popen([sys.executable, '-c', {_WRITE_LATER!r}, sys.argv[1]])"
)


def _run(code: str, *args: str, timeout: float = 60, limit: int = 0) -> ProcOutcome:
    return run_process(
        [sys.executable, "-c", code, *args],
        stdin=b"input",
        env=os.environ,
        timeout_seconds=timeout,
        memory_limit_mb=limit,
    )


def test_run_passes_input_output_and_exit_code() -> None:
    outcome = _run("import sys; sys.stdout.write(sys.stdin.read()); sys.exit(3)")
    assert (outcome.returncode, outcome.stdout) == (3, b"input")
    assert not outcome.timed_out


def test_run_ends_children_that_outlive_the_program(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    assert _run(_START_CHILD, str(mark)).returncode == 0
    time.sleep(4)
    assert not mark.exists()


def test_run_ends_the_tree_at_the_deadline(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    code = f"{_START_CHILD}; import time; time.sleep(60)"
    assert _run(code, str(mark), timeout=1.5).timed_out
    time.sleep(4)
    assert not mark.exists()


def test_stop_ends_the_tree(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    code = f"{_START_CHILD}; sys.stdin.read(); import time; time.sleep(60)"
    process = spawn_process([sys.executable, "-c", code, str(mark)], env=os.environ)
    time.sleep(1)
    process.stop()
    time.sleep(4)
    assert not mark.exists()


def test_memory_limit_covers_the_whole_tree() -> None:
    hold = "import time; data = bytearray(150 << 20); time.sleep(20)"
    code = (
        "import subprocess, sys;"
        f" children = [subprocess.Popen([sys.executable, '-c', {hold!r}])"
        " for _ in range(3)];"
        " [child.wait() for child in children]"
    )
    outcome = _run(code, limit=300)
    assert outcome.memory_exceeded
    assert outcome.peak_memory_mb is not None


def test_split_command_uses_windows_quoting() -> None:
    assert split_command(r'"C:\a b\x.exe" C:\new\t --k "v w"') == [
        r"C:\a b\x.exe",
        r"C:\new\t",
        "--k",
        "v w",
    ]
