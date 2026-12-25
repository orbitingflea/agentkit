"""Restart, backoff, and exit-teardown tests for `StatusFeedWatcher`."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from support.chat import chat, wait_until
from support.status_feed import KillpgAudit, write_script

import agentkit.chat._status_feed as status_feed_mod
from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import StatusFeedWatcher
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def _stubborn_restart_script(
    tmp_path: Path,
    name: str,
    runs: Path,
    pid_file: Path,
    ready_file: Path,
    thread_id: str,
) -> list[str]:
    return write_script(
        tmp_path,
        name,
        f"""
import json, pathlib, subprocess, sys, time
p = pathlib.Path({str(runs)!r})
run = len(p.read_text().splitlines()) + 1 if p.exists() else 1
with p.open("a") as fh:
    fh.write(f"{{run}}\\n")
if run == 1:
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
    print(json.dumps({{{thread_id!r}: "blocked"}}), flush=True)
    time.sleep(0.05)
    sys.exit(5)
print(json.dumps({{{thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
    )


def test_child_closing_stdout_while_alive_is_torn_down_and_restarted(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"
    first_pid_file = tmp_path / "first.pid"

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = write_script(
            tmp_path,
            "close_stdout.py",
            f"""
import json, os, pathlib, time
p = pathlib.Path({str(runs)!r})
run = len(p.read_text().splitlines()) + 1 if p.exists() else 1
with p.open("a") as fh:
    fh.write(f"{{run}}\\n")
if run == 1:
    pathlib.Path({str(first_pid_file)!r}).write_text(str(os.getpid()))
    print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
    time.sleep(0.05)
    os.close(1)
    time.sleep(60)
print(json.dumps({{{t1.thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.05, max_restart_delay=0.2
        ) as watcher:
            watcher.start()
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
            first_pid = int(first_pid_file.read_text())
            with pytest.raises(ProcessLookupError):
                os.kill(first_pid, 0)


def _restart_delays(caplog: pytest.LogCaptureFixture) -> list[float]:
    return [
        rec.args[1]
        for rec in caplog.records
        if isinstance(rec.args, tuple)
        and "restarting in" in rec.msg
        and isinstance(rec.args[1], float)
    ]


def test_backoff_grows_across_snapshot_crash_loop_and_resets_after_healthy_uptime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The feed's clock moves only while run 3 is alive, so only run 3 is healthy."""
    adapter = RecordingAdapter()
    runs, may_exit = tmp_path / "runs.txt", tmp_path / "may-exit"
    ticks = 0

    def status() -> str | None:
        return adapter.live_statuses.get(("p1", "k1"))

    def monotonic() -> float:
        nonlocal ticks
        ticks += status() == "in_progress"
        return float(ticks)

    monkeypatch.setattr(status_feed_mod, "time", SimpleNamespace(monotonic=monotonic))
    caplog.set_level(logging.WARNING, logger=status_feed_mod.__name__)
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = write_script(
            tmp_path,
            "crash_loop.py",
            f"""
import json, pathlib, sys, time
with open({str(runs)!r}, "a+") as fh:
    fh.write("x")
    fh.seek(0)
    run = len(fh.read())
status = {{1: "blocked", 2: "blocked", 3: "in_progress"}}.get(run, "done")
print(json.dumps({{{t1.thread_id!r}: status}}), flush=True)
while run == 3 and not pathlib.Path({str(may_exit)!r}).exists():
    time.sleep(0.01)
if run <= 3:
    sys.exit(2)
time.sleep(60)
""",
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=30.0, restart_delay=0.1, max_restart_delay=0.35
        ) as watcher:
            watcher.start()
            wait_until(lambda: ticks >= 3, timeout=30.0)
            may_exit.touch()
            wait_until(lambda: status() == "done", timeout=30.0)
    assert _restart_delays(caplog) == [0.1, 0.2, 0.1]


def test_slow_snapshot_apply_after_feed_exit_does_not_reset_backoff(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pidfile = tmp_path / "pid"

    def slow_apply(_project: str, _key: str, status: str | None) -> None:
        if status == "after-exit":
            pid = int(pidfile.read_text(encoding="utf-8"))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                except OSError:
                    break
                if stat.rsplit(")", 1)[-1].lstrip().startswith("Z"):
                    break
                time.sleep(0.01)
            time.sleep(0.45)

    store = ThreadStore(tmp_path / "data")
    store.save("p1", Thread("tid", "key", "Title", "", "open"))
    cmd = [
        sys.executable,
        "-c",
        (
            "import os, pathlib, sys; "
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
            'os.write(1, b\'{"tid":"ok"}\\n{"tid":"after-exit"}\\n\'); '
            "os._exit(7)"
        ),
        str(pidfile),
    ]
    caplog.set_level(logging.WARNING, logger="agentkit.chat._status_feed")
    with (
        chat(
            tmp_path / "data", RecordingAdapter(on_set_status=slow_apply), MockRuntime()
        ) as (core, _),
        StatusFeedWatcher(
            core, cmd, startup_timeout=3.0, restart_delay=0.1, max_restart_delay=0.35
        ) as watcher,
    ):
        watcher.start()
        wait_until(lambda: len(_restart_delays(caplog)) >= 3, timeout=30.0)
    assert _restart_delays(caplog)[:3] == [0.1, 0.2, 0.35]


def _assert_stubborn_restart_sigkilled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script_name: str
) -> None:
    monkeypatch.setattr(status_feed_mod, "_TERM_GRACE_SECONDS", 0.2)
    audit = KillpgAudit(monkeypatch)
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"
    child_pid_file = tmp_path / "stubborn.pid"
    child_ready_file = tmp_path / "stubborn.ready"
    gpid: int | None = None

    try:
        with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
            router.on_message("p1", "k1", "one")
            t1 = router.session("sess-1")
            assert t1 is not None
            cmd = _stubborn_restart_script(
                tmp_path,
                script_name,
                runs,
                child_pid_file,
                child_ready_file,
                t1.thread_id,
            )
            with StatusFeedWatcher(
                core,
                cmd,
                startup_timeout=5.0,
                restart_delay=0.05,
                max_restart_delay=0.2,
            ) as watcher:
                watcher.start()
                wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
                gpid = int(child_pid_file.read_text())
                with pytest.raises(ProcessLookupError):
                    os.kill(gpid, 0)

        assert any(sig == signal.SIGKILL for _, sig, _ in audit.calls)
        assert audit.violations == []
    finally:
        if gpid is not None:
            with contextlib.suppress(OSError):
                os.kill(gpid, signal.SIGKILL)


def test_sigterm_ignoring_descendant_is_sigkilled_before_leader_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_stubborn_restart_sigkilled(tmp_path, monkeypatch, "stubborn_descendant.py")
