"""Restart, backoff, and exit-teardown tests for `StatusFeedWatcher`."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import sys
import time
from pathlib import Path

import pytest
from support.chat import chat, wait_until
from support.status_feed import KillpgAudit, write_script

import agentkit.chat._status_feed as status_feed_mod
from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import StatusFeedWatcher
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def _holder_restart_script(
    tmp_path: Path, name: str, runs: Path, pid_file: Path, thread_id: str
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
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))
    print(json.dumps({{{thread_id!r}: "blocked"}}), flush=True)
    time.sleep(0.05)
    sys.exit(5)
print(json.dumps({{{thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
    )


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


def test_descendant_holding_stdout_is_torn_down_and_restarted(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"
    child_pid_file = tmp_path / "grandchild.pid"

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = _holder_restart_script(
            tmp_path, "holder.py", runs, child_pid_file, t1.thread_id
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.05, max_restart_delay=0.2
        ) as watcher:
            watcher.start()
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
            gpid = int(child_pid_file.read_text())
            with pytest.raises(ProcessLookupError):
                os.kill(gpid, 0)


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


def test_backoff_grows_across_snapshot_crash_loop_and_resets_after_healthy_uptime(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    events = tmp_path / "events.txt"

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = write_script(
            tmp_path,
            "crash_loop.py",
            f"""
import json, pathlib, sys, time
p = pathlib.Path({str(events)!r})
lines = p.read_text().splitlines() if p.exists() else []
run = sum(1 for line in lines if line.startswith("start ")) + 1
with p.open("a") as fh:
    fh.write(f"start {{run}} {{time.monotonic():.6f}}\\n")
if run in (1, 2):
    print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
    with p.open("a") as fh:
        fh.write(f"exit {{run}} {{time.monotonic():.6f}}\\n")
    sys.exit(2)
if run == 3:
    print(json.dumps({{{t1.thread_id!r}: "in_progress"}}), flush=True)
    time.sleep(0.45)
    with p.open("a") as fh:
        fh.write(f"exit {{run}} {{time.monotonic():.6f}}\\n")
    sys.exit(2)
print(json.dumps({{{t1.thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.1, max_restart_delay=0.35
        ) as watcher:
            watcher.start()
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")

        marks: dict[tuple[str, int], float] = {}
        for line in events.read_text().splitlines():
            kind, run_s, ts_s = line.split()
            marks[(kind, int(run_s))] = float(ts_s)

        # Run 2 emitted a snapshot then crashed immediately -> backoff doubled (~0.2s).
        gap_after_run2 = marks[("start", 3)] - marks[("exit", 2)]
        assert gap_after_run2 >= 0.16
        # Run 3 stayed healthy >= max_restart_delay (0.35s) -> backoff reset (~0.1s).
        gap_after_run3 = marks[("start", 4)] - marks[("exit", 3)]
        assert gap_after_run3 < 0.25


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
        delays: list[float] = []

        def _have_three() -> bool:
            delays[:] = [
                float(rec.args[1])
                for rec in caplog.records
                if isinstance(rec.args, tuple)
                and len(rec.args) >= 2
                and isinstance(rec.args[1], (int, float))
                and "restarting in" in rec.msg
            ]
            return len(delays) >= 3

        wait_until(_have_three, timeout=6.0)
    assert delays[:3] == [0.1, 0.2, 0.35]


def test_killpg_never_called_after_proc_reaped_on_exit_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = KillpgAudit(monkeypatch)
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = write_script(
            tmp_path,
            "exit_then_stay.py",
            f"""
import json, os, pathlib, time
p = pathlib.Path({str(runs)!r})
run = len(p.read_text().splitlines()) + 1 if p.exists() else 1
with p.open("a") as fh:
    fh.write(f"{{run}}\\n")
if run == 1:
    print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
    os._exit(7)
print(json.dumps({{{t1.thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.05, max_restart_delay=0.2
        ) as watcher:
            watcher.start()
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")

    assert audit.calls
    assert audit.violations == []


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


@pytest.mark.parametrize("missing_attr", ["waitid", "WNOWAIT"])
def test_descendant_holding_stdout_torn_down_without_waitid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_attr: str
) -> None:
    monkeypatch.setattr(os, missing_attr, None, raising=False)
    audit = KillpgAudit(monkeypatch)
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"
    child_pid_file = tmp_path / "grandchild.pid"
    gpid: int | None = None

    try:
        with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
            router.on_message("p1", "k1", "one")
            t1 = router.session("sess-1")
            assert t1 is not None
            cmd = _holder_restart_script(
                tmp_path, "holder_no_waitid.py", runs, child_pid_file, t1.thread_id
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

        assert audit.calls
        assert audit.violations == []
    finally:
        if gpid is not None:
            with contextlib.suppress(OSError):
                os.kill(gpid, signal.SIGKILL)


def test_sigterm_ignoring_descendant_sigkilled_without_waitid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "waitid", None, raising=False)
    _assert_stubborn_restart_sigkilled(tmp_path, monkeypatch, "stubborn_no_waitid.py")
