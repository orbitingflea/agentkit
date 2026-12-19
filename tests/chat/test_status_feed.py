"""Tests for supervised JSONL `StatusFeedWatcher` (`agentkit.chat._status_feed`)."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, wait_until
from support.status_feed import write_script

from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import StatusFeedWatcher
from agentkit.chat.testing import RecordingAdapter


def test_validation_and_lifecycle_errors(tmp_path: Path) -> None:
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, _):
        for bad_cmd, exc_type in (
            ("echo", TypeError),
            (b"echo", TypeError),
            (123, TypeError),
            ([], ValueError),
            (["ok", ""], ValueError),
            (["ok", "bad\x00arg"], ValueError),
            (["ok", 1], ValueError),
        ):
            with pytest.raises(exc_type):
                StatusFeedWatcher(core, cast(Any, bad_cmd))

        for kwargs, exc_type in (
            ({"startup_timeout": 0}, ValueError),
            ({"startup_timeout": -1}, ValueError),
            ({"startup_timeout": float("inf")}, ValueError),
            ({"startup_timeout": float("nan")}, ValueError),
            ({"startup_timeout": True}, TypeError),
            ({"restart_delay": 0}, ValueError),
            ({"restart_delay": "1"}, TypeError),
            ({"max_restart_delay": 0}, ValueError),
            ({"restart_delay": 5.0, "max_restart_delay": 2.0}, ValueError),
        ):
            with pytest.raises(exc_type):
                StatusFeedWatcher(core, [sys.executable], **cast(Any, kwargs))

        watcher = StatusFeedWatcher(core, [sys.executable])
        watcher.close()
        watcher.close()
        with pytest.raises(RuntimeError, match="closed"):
            watcher.start()


def test_first_snapshot_populated_and_authoritative_empty(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "first")
        router.on_message("p1", "k2", "second")
        t1 = router.session("sess-1")
        t2 = router.session("sess-2")
        assert t1 is not None and t2 is not None

        cmd = write_script(
            tmp_path,
            "populated.py",
            f"import json, time\n"
            f"print(json.dumps({{{t1.thread_id!r}: 'in_progress'}}), flush=True)\n"
            f"time.sleep(60)\n",
        )
        with StatusFeedWatcher(core, cmd, startup_timeout=5.0) as watcher:
            watcher.start()
            with pytest.raises(RuntimeError, match="already started"):
                watcher.start()
            assert adapter.live_statuses == {
                ("p1", "k1"): "in_progress",
                ("p1", "k2"): None,
            }

        # Authoritative `{}` clears stale prefixes across all stored threads.
        adapter.statuses.clear()
        empty_cmd = write_script(
            tmp_path,
            "empty.py",
            "import time\nprint('{}', flush=True)\ntime.sleep(60)\n",
        )
        with StatusFeedWatcher(core, empty_cmd, startup_timeout=5.0) as watcher:
            watcher.start()
            assert adapter.live_statuses == {("p1", "k1"): None, ("p1", "k2"): None}
            assert sorted(adapter.statuses) == [
                ("p1", "k1", None),
                ("p1", "k2", None),
            ]


def test_incremental_updates_and_malformed_lines_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = RecordingAdapter()
    control = tmp_path / "control.jsonl"
    control.write_text("", encoding="utf-8")

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k2", "two")
        t1 = router.session("sess-1")
        t2 = router.session("sess-2")
        assert t1 is not None and t2 is not None

        # Emit malformed lines before the first valid snapshot, then tail control file.
        cmd = write_script(
            tmp_path,
            "stream.py",
            f"""
import sys, time
print("not-json", flush=True)
print("[1, 2, 3]", flush=True)
print('{{"a": 123}}', flush=True)
print('{{"{t1.thread_id}": "in_progress"}}', flush=True)
path = {str(control)!r}
offset = 0
while True:
    with open(path, encoding="utf-8") as fh:
        fh.seek(offset)
        chunk = fh.read()
        offset = fh.tell()
    if chunk:
        sys.stdout.write(chunk)
        sys.stdout.flush()
    time.sleep(0.02)
""",
        )

        with (
            caplog.at_level(logging.WARNING, logger="agentkit.chat._status_feed"),
            StatusFeedWatcher(core, cmd, startup_timeout=5.0) as watcher,
        ):
            watcher.start()
            assert adapter.live_statuses == {
                ("p1", "k1"): "in_progress",
                ("p1", "k2"): None,
            }
            adapter.statuses.clear()

            # Malformed lines after startup must be logged and ignored, never clearing prefixes.
            with control.open("a", encoding="utf-8") as fh:
                fh.write("garbage\n")
                fh.write('{"bad": null}\n')
                fh.write(f'{{"{t1.thread_id}": ""}}\n')
                fh.write('{"": "blocked"}\n')
                fh.write("42\n")
                # Duplicate unchanged snapshot + newly added key.
                fh.write(
                    json.dumps({t1.thread_id: "in_progress", t2.thread_id: "blocked"})
                    + "\n"
                )

            wait_until(
                lambda: len(adapter.statuses) >= 2
                and adapter.live_statuses.get(("p1", "k2")) == "blocked"
            )
            # Every valid snapshot projects authoritatively onto Core.
            assert sorted(adapter.statuses) == [
                ("p1", "k1", "in_progress"),
                ("p1", "k2", "blocked"),
            ]

            adapter.statuses.clear()
            # Change t1 and remove t2.
            with control.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({t1.thread_id: "done"}) + "\n")

            wait_until(
                lambda: len(adapter.statuses) >= 2
                and adapter.live_statuses.get(("p1", "k1")) == "done"
                and adapter.live_statuses.get(("p1", "k2")) is None
            )
            assert adapter.live_statuses == {("p1", "k1"): "done", ("p1", "k2"): None}
            assert sorted(adapter.statuses) == [
                ("p1", "k1", "done"),
                ("p1", "k2", None),
            ]

        assert "Ignoring malformed status feed line" in caplog.text


def test_startup_failures_raise_and_clean_up(tmp_path: Path) -> None:
    with chat(tmp_path / "data", RecordingAdapter(), MockRuntime()) as (core, _):
        # 1. Missing binary -> RuntimeError immediately.
        missing = StatusFeedWatcher(
            core, [str(tmp_path / "no-such-binary")], startup_timeout=5.0
        )
        with pytest.raises(RuntimeError, match="failed to start status feed"):
            missing.start()

        # 2. Non-zero exit before first valid snapshot -> RuntimeError with code & stderr.
        fail_cmd = write_script(
            tmp_path,
            "fail.py",
            "import sys\nprint('root directory missing', file=sys.stderr, flush=True)\nsys.exit(3)\n",
        )
        exiting = StatusFeedWatcher(core, fail_cmd, startup_timeout=5.0)
        with pytest.raises(
            RuntimeError, match=r"exited with code 3.*root directory missing"
        ):
            exiting.start()

        # 3. Clean exit 0 with no valid snapshot -> RuntimeError.
        empty_exit_cmd = write_script(tmp_path, "exit0.py", "pass\n")
        exit0 = StatusFeedWatcher(core, empty_exit_cmd, startup_timeout=5.0)
        with pytest.raises(RuntimeError, match="exited with code 0"):
            exit0.start()

        # 4. Timeout waiting for first valid snapshot -> cleans up process and raises.
        pid_file = tmp_path / "hung.pid"
        hang_cmd = write_script(
            tmp_path,
            "hang.py",
            f"import os, sys, time\n"
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
            f"print('still booting', file=sys.stderr, flush=True)\n"
            f"time.sleep(60)\n",
        )
        hung = StatusFeedWatcher(core, hang_cmd, startup_timeout=0.3)
        with pytest.raises(RuntimeError, match="did not emit a valid snapshot"):
            hung.start()
        if pid_file.exists():
            pid = int(pid_file.read_text())
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


def test_mid_run_crash_preserves_prefixes_backs_off_and_reconciles(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = RecordingAdapter()
    state_file = tmp_path / "runs.txt"

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k2", "two")
        t1 = router.session("sess-1")
        t2 = router.session("sess-2")
        assert t1 is not None and t2 is not None

        # Run 1: emit t1=blocked then crash with exit 7.
        # Run 2: crash immediately (verifies backoff doubling without clearing prefixes).
        # Run 3: emit t2=in_progress (t1 vanished while down -> full reconcile clears t1!).
        cmd = write_script(
            tmp_path,
            "flaky.py",
            f"""
import json, pathlib, sys, time
p = pathlib.Path({str(state_file)!r})
lines = p.read_text().splitlines() if p.exists() else []
run = len(lines) + 1
with p.open("a") as fh:
    fh.write(f"{{run}} {{time.monotonic():.6f}}\\n")
if run == 1:
    print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
    time.sleep(0.05)
    print("boom on run 1", file=sys.stderr, flush=True)
    sys.exit(7)
if run == 2:
    print("boom on run 2", file=sys.stderr, flush=True)
    sys.exit(9)
print(json.dumps({{{t2.thread_id!r}: "in_progress"}}), flush=True)
time.sleep(60)
""",
        )

        with (
            caplog.at_level(logging.WARNING, logger="agentkit.chat._status_feed"),
            StatusFeedWatcher(
                core,
                cmd,
                startup_timeout=5.0,
                restart_delay=0.1,
                max_restart_delay=0.4,
            ) as watcher,
        ):
            watcher.start()
            assert adapter.live_statuses == {
                ("p1", "k1"): "blocked",
                ("p1", "k2"): None,
            }
            adapter.statuses.clear()

            # Wait for run 2 to fail; live prefix on k1 must stay untouched.
            wait_until(
                lambda: state_file.exists()
                and len(state_file.read_text().splitlines()) >= 2
            )
            assert adapter.statuses == []
            assert adapter.live_statuses == {
                ("p1", "k1"): "blocked",
                ("p1", "k2"): None,
            }

            # Wait for run 3 to emit the new snapshot -> full reconcile clears k1 and sets k2.
            wait_until(
                lambda: len(adapter.statuses) >= 2
                and adapter.live_statuses.get(("p1", "k1")) is None
                and adapter.live_statuses.get(("p1", "k2")) == "in_progress"
            )
            assert adapter.live_statuses == {
                ("p1", "k1"): None,
                ("p1", "k2"): "in_progress",
            }
            assert sorted(adapter.statuses) == [
                ("p1", "k1", None),
                ("p1", "k2", "in_progress"),
            ]

        # Verify exponential backoff grew between crash 1 -> run 2 and crash 2 -> run 3.
        timestamps = [
            float(line.split()[1]) for line in state_file.read_text().splitlines()
        ]
        assert len(timestamps) >= 3
        gap2 = timestamps[2] - timestamps[1]
        assert gap2 >= 0.15  # 2x restart_delay (0.2s) minus scheduling jitter
        assert "code 7" in caplog.text
        assert "boom on run 1" in caplog.text
        assert "code 9" in caplog.text


def test_close_terminates_child_and_wakes_backoff_promptly(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    with chat(tmp_path / "data", RecordingAdapter(), MockRuntime()) as (core, _):
        # Test clean termination of live child on close().
        live_cmd = write_script(
            tmp_path,
            "live.py",
            f"import os, time\n"
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
            f"print('{{}}', flush=True)\n"
            f"time.sleep(60)\n",
        )
        watcher = StatusFeedWatcher(core, live_cmd, startup_timeout=5.0)
        watcher.start()
        pid = int(pid_file.read_text())
        os.kill(pid, 0)
        t0 = time.monotonic()
        watcher.close()
        assert time.monotonic() - t0 < 2.0
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

        # Test close() interrupts long backoff sleep immediately.
        crash_cmd = write_script(
            tmp_path,
            "once.py",
            "import sys\nprint('{}', flush=True)\nsys.exit(1)\n",
        )
        backoff_watcher = StatusFeedWatcher(
            core, crash_cmd, startup_timeout=5.0, restart_delay=30.0
        )
        backoff_watcher.start()
        time.sleep(0.05)
        t1 = time.monotonic()
        backoff_watcher.close()
        assert time.monotonic() - t1 < 2.0
