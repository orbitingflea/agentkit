"""Framing, parsing, projection, and startup-close tests for `StatusFeedWatcher`."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest
from support.chat import chat, wait_until
from support.status_feed import write_script

from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import _MAX_LINE_BYTES, StatusFeedWatcher
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def test_parser_rejects_bad_utf8_duplicates_recursion_huge_int_and_oversized(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        tid = t1.thread_id
        cmd = write_script(
            tmp_path,
            "bad_lines.py",
            f"""
import json, sys, time
out = sys.stdout.buffer
out.write(json.dumps({{{tid!r}: "in_progress"}}).encode() + b"\\n")
out.flush()
time.sleep(0.05)
out.write(b'{{"' + b"\\xff" + b'": "blocked"}}\\n')
out.write('{{"{tid}": "done", "{tid}": "blocked"}}\\n'.encode())
out.write(("[" * 2500 + "]" * 2500 + "\\n").encode())
out.write(('{{"a": ' + "9" * 6000 + "}}\\n").encode())
out.write(b'{{"pad": "' + b"x" * {_MAX_LINE_BYTES} + b'"}}\\n')
out.write(json.dumps({{{tid!r}: "done"}}).encode() + b"\\n")
out.flush()
time.sleep(60)
""",
        )
        with (
            caplog.at_level(logging.WARNING, logger="agentkit.chat._status_feed"),
            StatusFeedWatcher(core, cmd, startup_timeout=5.0) as watcher,
        ):
            watcher.start()
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
            assert adapter.live_statuses == {("p1", "k1"): "done"}

        assert "Ignoring malformed status feed line" in caplog.text
        assert "Ignoring oversized status feed line" in caplog.text


def test_unterminated_trailing_snapshot_applied_on_eof(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    state = tmp_path / "runs.txt"
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = router.session("sess-1")
        assert t1 is not None
        cmd = write_script(
            tmp_path,
            "no_newline.py",
            f"""
import json, pathlib, sys, time
p = pathlib.Path({str(state)!r})
run = len(p.read_text().splitlines()) + 1 if p.exists() else 1
with p.open("a") as fh:
    fh.write(f"{{run}}\\n")
if run == 1:
    sys.stdout.write(json.dumps({{{t1.thread_id!r}: "blocked"}}))
    sys.stdout.flush()
    sys.exit(0)
sys.stdout.write(json.dumps({{{t1.thread_id!r}: "done"}}) + "\\n")
sys.stdout.flush()
time.sleep(60)
""",
        )
        with StatusFeedWatcher(
            core, cmd, startup_timeout=5.0, restart_delay=0.05, max_restart_delay=0.2
        ) as watcher:
            watcher.start()
            assert adapter.live_statuses.get(("p1", "k1")) in ("blocked", "done")
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
            assert adapter.live_statuses == {("p1", "k1"): "done"}


def test_close_during_start_wakes_promptly_and_raises(tmp_path: Path) -> None:
    with chat(tmp_path / "data", RecordingAdapter(), MockRuntime()) as (core, _):
        cmd = write_script(tmp_path, "silent.py", "import time\ntime.sleep(60)\n")
        watcher = StatusFeedWatcher(core, cmd, startup_timeout=10.0)
        errors: list[RuntimeError] = []

        def run_start() -> None:
            try:
                watcher.start()
            except RuntimeError as exc:
                errors.append(exc)

        t0 = time.monotonic()
        starter = threading.Thread(target=run_start)
        starter.start()
        time.sleep(0.1)
        watcher.close()
        starter.join(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert not starter.is_alive()
        assert elapsed < 3.0
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)


def test_initial_fail_fast_vs_steady_state_isolation_and_unowned_projects(
    tmp_path: Path,
) -> None:
    fail_keys: set[str] = set()

    def check_status(project: str, key: str, _status: str | None) -> None:
        if project != "p1":
            raise ValueError(f"unowned project: {project!r}")
        if key in fail_keys:
            raise RuntimeError(f"adapter error for {key}")

    adapter = RecordingAdapter(hidden_projects={"p2"}, on_set_status=check_status)
    control = tmp_path / "control.jsonl"
    control.write_text("", encoding="utf-8")

    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k2", "two")
        router.on_message("p2", "k3", "foreign")
        s1 = router.session("sess-1")
        s2 = router.session("sess-2")
        s3 = router.session("sess-3")
        assert s1 is not None and s2 is not None and s3 is not None

        # Initial snapshot uses fail_fast=True so adapter failure aborts startup.
        fail_keys.add("k1")
        init_cmd = write_script(
            tmp_path,
            "init.py",
            f"import json, time\n"
            f"print(json.dumps({{{s1.thread_id!r}: 'blocked'}}), flush=True)\n"
            f"time.sleep(60)\n",
        )
        with pytest.raises(
            RuntimeError, match="failed to apply initial status snapshot"
        ):
            StatusFeedWatcher(core, init_cmd, startup_timeout=5.0).start()

        # Steady state uses fail_fast=False and skips unowned projects cleanly.
        fail_keys.clear()
        stream_cmd = write_script(
            tmp_path,
            "stream.py",
            f"""
import json, sys, time
print(json.dumps({{{s1.thread_id!r}: "in_progress", {s3.thread_id!r}: "blocked"}}), flush=True)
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
        with StatusFeedWatcher(core, stream_cmd, startup_timeout=5.0) as watcher:
            watcher.start()
            assert adapter.live_statuses == {
                ("p1", "k1"): "in_progress",
                ("p1", "k2"): None,
            }
            fail_keys.add("k2")
            with control.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            s1.thread_id: "done",
                            s2.thread_id: "blocked",
                            s3.thread_id: "in_progress",
                        }
                    )
                    + "\n"
                )
            wait_until(lambda: adapter.live_statuses.get(("p1", "k1")) == "done")
            assert ("p2", "k3") not in adapter.live_statuses


def test_late_bound_thread_picked_up_on_identical_snapshot(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    control = tmp_path / "control.jsonl"
    control.write_text("", encoding="utf-8")
    data_dir = tmp_path / "data"

    with chat(data_dir, adapter, MockRuntime()) as (core, _):
        cmd = write_script(
            tmp_path,
            "late.py",
            f"""
import sys, time
print('{{"late-1": "blocked"}}', flush=True)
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
        with StatusFeedWatcher(core, cmd, startup_timeout=5.0) as watcher:
            watcher.start()
            assert adapter.live_statuses == {}
            ThreadStore(data_dir).save(
                "p1",
                Thread(
                    id="late-1",
                    key="k-late",
                    title="Late",
                    session_id="",
                    status="open",
                ),
            )
            with control.open("a", encoding="utf-8") as fh:
                fh.write('{"late-1": "blocked"}\n')
            wait_until(lambda: adapter.live_statuses.get(("p1", "k-late")) == "blocked")
            assert adapter.live_statuses == {("p1", "k-late"): "blocked"}
