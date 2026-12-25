"""Process teardown and close-race tests for `StatusFeedWatcher`."""

from __future__ import annotations

import contextlib
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from support.chat import chat
from support.status_feed import KillpgAudit, write_script

import agentkit.chat._status_feed as status_feed_mod
from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import StatusFeedWatcher
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def _kill_pid(pid: int | None) -> None:
    if pid is not None:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _assert_dead(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _holder_exit_script(
    tmp_path: Path, name: str, pid_file: Path, *, trailing: str = ""
) -> list[str]:
    tail = f"sys.stdout.write({trailing!r})\nsys.stdout.flush()\n" if trailing else ""
    return write_script(
        tmp_path,
        name,
        f"""
import os, pathlib, subprocess, sys, time
holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pathlib.Path({str(pid_file)!r}).write_text(str(holder.pid))
sys.stdout.write('{{"tid":"ok"}}\\n')
sys.stdout.flush()
time.sleep(0.05)
{tail}os._exit(7)
""",
    )


def test_close_sigkills_stubborn_descendant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = "stubborn"
    monkeypatch.setattr(status_feed_mod, "_TERM_GRACE_SECONDS", 0.2)
    audit = KillpgAudit(monkeypatch)
    pid_file = tmp_path / f"{prefix}.pid"
    ready_file = tmp_path / f"{prefix}.ready"
    gpid: int | None = None

    try:
        with chat(tmp_path / "data", RecordingAdapter(), MockRuntime()) as (
            core,
            router,
        ):
            router.on_message("p1", "k1", "one")
            t1 = router.session("sess-1")
            assert t1 is not None
            cmd = write_script(
                tmp_path,
                f"{prefix}.py",
                f"""
import json, pathlib, subprocess, sys, time
child_code = (
    "import pathlib, signal, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    f"pathlib.Path({str(ready_file)!r}).write_text('ready'); "
    "time.sleep(60)"
)
child = subprocess.Popen([sys.executable, "-c", child_code])
pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))
deadline = time.monotonic() + 3.0
while not pathlib.Path({str(ready_file)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
time.sleep(60)
""",
            )
            watcher = StatusFeedWatcher(core, cmd, startup_timeout=5.0)
            watcher.start()
            gpid = int(pid_file.read_text())
            watcher.close()
            _assert_dead(gpid)

        assert any(sig == signal.SIGKILL for _, sig, _ in audit.calls)
        assert audit.violations == []
    finally:
        _kill_pid(gpid)


def test_close_during_slow_post_exit_sync_never_signals_reaped_pgid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = KillpgAudit(monkeypatch)
    child_pid_file = tmp_path / "grandchild.pid"
    close_started = threading.Event()
    close_done = threading.Event()
    watcher_ref: list[StatusFeedWatcher] = []

    def close_on_after_exit(_project: str, _key: str, status: str | None) -> None:
        if status == "after-exit":
            watcher = watcher_ref[0]

            def do_close() -> None:
                close_started.set()
                watcher.close()
                close_done.set()

            threading.Thread(target=do_close, daemon=True).start()
            close_started.wait(timeout=2.0)
            time.sleep(0.1)

    store = ThreadStore(tmp_path / "data")
    store.save("p1", Thread("tid", "key", "Title", "", "open"))
    # Keep a child holding stdout open so leader exit is detected via exit probe,
    # not stdout EOF, before the unterminated trailing snapshot triggers set_status.
    cmd = _holder_exit_script(
        tmp_path, "exit_with_holder.py", child_pid_file, trailing='{"tid":"after-exit"}'
    )
    adapter = RecordingAdapter(on_set_status=close_on_after_exit)
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, _):
        watcher = StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.05, max_restart_delay=0.2
        )
        watcher_ref.append(watcher)
        watcher.start()
        assert close_done.wait(timeout=5.0)
        watcher.close()

    _assert_dead(int(child_pid_file.read_text()))
    assert audit.calls
    assert audit.violations == []
