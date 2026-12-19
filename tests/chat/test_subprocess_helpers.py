"""Unit tests for shared subprocess helpers (_subprocess.py)."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentkit.chat._subprocess import (
    LineFramer,
    ProcessExitProbe,
    StderrTail,
    clip_text,
    drain_nonblocking,
    has_other_group_members,
    kill_group,
    kill_process_tree,
    read_nonblocking,
    teardown_process_group,
    terminate_async_group,
)


def test_clip_text() -> None:
    assert clip_text("hello", 10) == "hello"
    assert clip_text("hello world", 8) == "hello..."
    assert clip_text("hello", 3) == "hel"
    assert clip_text("hello", 0) == ""


def test_line_framer_normal_multichunk_overflow_and_tail() -> None:
    overflows = 0

    def on_overflow() -> None:
        nonlocal overflows
        overflows += 1

    framer = LineFramer(5, on_overflow=on_overflow)
    assert framer.feed(b"ab") == []
    assert framer.feed(b"cde\n12345\n") == [b"abcde", b"12345"]
    assert overflows == 0

    # Oversized line across chunks is discarded through its newline once.
    assert framer.feed(b"123456") == []
    assert overflows == 1
    assert framer.feed(b"more-garbage") == []
    assert overflows == 1
    assert framer.feed(b"end\nok\n") == [b"ok"]
    assert overflows == 1

    # Single-chunk oversized line followed by a valid line.
    assert framer.feed(b"toolong\nhi\ntail") == [b"hi"]
    assert overflows == 2
    assert framer.finish() == b"tail"
    assert framer.finish() is None

    # Unterminated oversized tail yields None on finish.
    assert framer.feed(b"123456") == []
    assert framer.finish() is None
    assert overflows == 3


def test_stderr_tail_caps_lines_and_length() -> None:
    tail = StderrTail(max_lines=3, max_line_bytes=20, max_line_chars=10, max_chars=25)
    tail.feed(b"line1\nline2\nvery-long-line-exceeding-limit\nline4")
    result = tail.finish()
    lines = result.splitlines()
    assert len(lines) <= 3
    assert len(result) <= 25
    assert "line1" not in result
    assert lines[-1] == "line4"


def test_nonblocking_pipe_read_and_drain() -> None:
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(r_fd, False)
        assert read_nonblocking(r_fd, 64) is None

        os.write(w_fd, b"hello world")
        assert drain_nonblocking(r_fd, 5, chunk_size=3) == b"hello"
        assert drain_nonblocking(r_fd, 64, chunk_size=3) == b" world"
        assert drain_nonblocking(r_fd, 64) == b""

        os.close(w_fd)
        w_fd = -1
        assert read_nonblocking(r_fd, 64) == b""
    finally:
        os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)


def test_kill_group_and_teardown_kills_process_tree(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(child.pid)); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.exists() and (raw := pid_file.read_text().strip()).isdigit():
                child_pid = int(raw)
                break
            time.sleep(0.02)
        assert child_pid is not None
        assert has_other_group_members(proc.pid, proc.pid) is True
        assert kill_group(proc.pid, 0) is True

        with ProcessExitProbe(proc) as probe:
            assert probe.exited_nonreaping() is False
            rc = teardown_process_group(
                proc, proc.pid, probe, term_grace=0.1, kill_grace=0.5
            )
            assert rc != 0
            assert probe.exited() is True

        # Wait briefly for kernel to reap/clear the child PID.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and kill_group(proc.pid, 0):
            time.sleep(0.02)
        assert kill_group(proc.pid, 0) is False
        assert has_other_group_members(proc.pid, proc.pid) is False
    finally:
        if proc.returncode is None:
            kill_process_tree(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_process_exit_probe_detects_exit_without_reaping() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(0)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        with ProcessExitProbe(proc) as probe:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not probe.exited_nonreaping():
                time.sleep(0.01)
            assert probe.exited_nonreaping() is True
            # Still un-reaped until explicit wait().
            assert proc.returncode is None
    finally:
        assert proc.wait(timeout=2.0) == 0


def test_kill_process_tree_and_terminate_async_group() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert kill_process_tree(proc, signal.SIGKILL) is True
        assert proc.wait(timeout=2.0) != 0
        assert kill_process_tree(proc, signal.SIGKILL) is False
    finally:
        if proc.returncode is None:
            proc.kill()
            proc.wait(timeout=2.0)

    async def run_async_kill() -> int | None:
        aproc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        await terminate_async_group(aproc, grace=0.1)
        return aproc.returncode

    rc = asyncio.run(run_async_kill())
    assert rc is not None and rc != 0
    assert kill_group(-999999, 0) is False
    with pytest.raises(ValueError):
        LineFramer(0)


def test_has_other_group_members_falls_back_when_proc_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "child.pid"
    script = (
        "import signal, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(child.pid)); "
        "sys.exit(0)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.exists() and (raw := pid_file.read_text().strip()).isdigit():
                child_pid = int(raw)
                break
            time.sleep(0.02)
        assert child_pid is not None

        def no_proc(_path: str) -> object:
            raise FileNotFoundError("/proc")

        monkeypatch.setattr(os, "scandir", no_proc)
        assert has_other_group_members(proc.pid, proc.pid) is True
        assert has_other_group_members(-999999, -999999) is False

        with ProcessExitProbe(proc) as probe:
            teardown_process_group(
                proc, proc.pid, probe, term_grace=0.1, kill_grace=0.5
            )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and kill_group(proc.pid, 0):
            time.sleep(0.02)
        assert kill_group(proc.pid, 0) is False
        assert has_other_group_members(proc.pid, proc.pid) is False
    finally:
        if proc.returncode is None:
            kill_process_tree(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_terminate_async_group_preserves_and_propagates_cancelled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    from agentkit.chat import _subprocess

    signals: list[int] = []
    monkeypatch.setattr(
        _subprocess, "kill_group", lambda _pid, sig: (signals.append(sig), True)[1]
    )

    class _FakeProc:
        def __init__(self, steps: list[BaseException | int]) -> None:
            self.pid = 4242
            self.returncode: int | None = None
            self._steps = list(steps)

        async def wait(self) -> int:
            step = self._steps.pop(0)
            if isinstance(step, BaseException):
                raise step
            self.returncode = step
            return step

    # 1. CancelledError during initial SIGTERM wait is preserved and re-raised after SIGKILL.
    proc1 = _FakeProc([asyncio.CancelledError("stop-1"), 0])
    with pytest.raises(asyncio.CancelledError, match="stop-1"):
        asyncio.run(terminate_async_group(cast(Any, proc1), grace=0.5))
    assert signals == [signal.SIGTERM, signal.SIGKILL]

    # 2. CancelledError arriving during post-SIGKILL wait after TimeoutError propagates.
    signals.clear()
    proc2 = _FakeProc([TimeoutError(), asyncio.CancelledError("stop-2")])
    with pytest.raises(asyncio.CancelledError, match="stop-2"):
        asyncio.run(terminate_async_group(cast(Any, proc2), grace=0.5))
    assert signals == [signal.SIGTERM, signal.SIGKILL]
