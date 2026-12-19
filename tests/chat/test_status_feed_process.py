"""Process-exit probe, kqueue/poll fallback, and close-race tests for `StatusFeedWatcher`."""

from __future__ import annotations

import contextlib
import errno
import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, wait_until
from support.status_feed import KillpgAudit, write_script

import agentkit.chat._status_feed as status_feed_mod
import agentkit.chat._subprocess as subprocess_mod
from agentkit.chat import MockRuntime
from agentkit.chat._status_feed import StatusFeedWatcher
from agentkit.chat._store import ThreadStore
from agentkit.chat._subprocess import ProcessExitProbe
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def _kill_pid(pid: int | None) -> None:
    if pid is not None:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _disable_nonreaping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "waitid", None, raising=False)
    monkeypatch.setattr(select, "kqueue", None, raising=False)
    monkeypatch.setattr(subprocess_mod, "_proc_exited_via_procfs", lambda _pid: None)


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


def _install_racing_poll(
    monkeypatch: pytest.MonkeyPatch,
    watcher_ref: list[StatusFeedWatcher],
    close_threads: list[threading.Thread],
) -> threading.Event:
    popen_cls = subprocess.Popen
    real_poll = popen_cls.poll
    triggered = threading.Event()

    def racing_poll(self: subprocess.Popen[Any]) -> int | None:
        if self.returncode is None and watcher_ref and not triggered.is_set():
            with contextlib.suppress(ChildProcessError):
                res_pid, status = os.waitpid(self.pid, os.WNOHANG)
                if res_pid == self.pid:
                    triggered.set()
                    close_started = threading.Event()
                    watcher = watcher_ref[0]

                    def do_close() -> None:
                        close_started.set()
                        watcher.close()

                    t = threading.Thread(target=do_close, daemon=True)
                    close_threads.append(t)
                    t.start()
                    close_started.wait(timeout=2.0)
                    time.sleep(0.05)
                    self.returncode = os.waitstatus_to_exitcode(status)
                    return self.returncode
        return real_poll(self)

    monkeypatch.setattr(popen_cls, "poll", racing_poll)
    return triggered


def _install_fake_kqueue(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    attach_only: bool = False,
) -> list[Any]:
    real_waitid = os.waitid
    real_p_pid = os.P_PID
    real_flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    monkeypatch.setattr(os, "waitid", None, raising=False)
    monkeypatch.setattr(subprocess_mod, "_proc_exited_via_procfs", lambda _pid: None)

    kq_filter_proc = -5
    kq_ev_add = 0x1
    kq_ev_oneshot = 0x10
    kq_ev_error = 0x4000
    kq_note_exit = 0x80000000

    @dataclass
    class _FakeKevent:
        ident: int
        filter: int = 0
        flags: int = 0
        fflags: int = 0
        data: int = 0

    opened: list[Any] = []

    class _FakeKqueue:
        def __init__(self) -> None:
            self.closed = False
            self.pid: int | None = None
            opened.append(self)

        def _is_exited(self, pid: int) -> bool:
            try:
                return real_waitid(real_p_pid, pid, real_flags) is not None
            except ChildProcessError:
                return True

        def _exit_event(self, ident: int, *, allow_ev_error: bool) -> list[_FakeKevent]:
            if mode == "raise_esrch":
                raise ProcessLookupError(errno.ESRCH, "No such process")
            if allow_ev_error and mode == "ev_error_esrch":
                return [_FakeKevent(ident, flags=kq_ev_error, data=errno.ESRCH)]
            return [_FakeKevent(ident, fflags=kq_note_exit)]

        def control(
            self,
            changelist: list[_FakeKevent] | None,
            max_events: int = 0,
            timeout: float | None = None,
        ) -> list[_FakeKevent]:
            del max_events, timeout
            if attach_only:
                assert changelist
                return self._exit_event(changelist[0].ident, allow_ev_error=True)
            if changelist:
                ev = changelist[0]
                assert ev.filter == kq_filter_proc
                assert ev.flags & kq_ev_add
                assert ev.fflags & kq_note_exit
                self.pid = ev.ident
                if not self._is_exited(ev.ident):
                    return []
                return self._exit_event(ev.ident, allow_ev_error=True)
            if self.pid is not None and self._is_exited(self.pid):
                return self._exit_event(self.pid, allow_ev_error=False)
            return []

        def close(self) -> None:
            self.closed = True

    for attr, val in (
        ("kqueue", _FakeKqueue),
        ("kevent", _FakeKevent),
        ("KQ_FILTER_PROC", kq_filter_proc),
        ("KQ_EV_ADD", kq_ev_add),
        ("KQ_EV_ONESHOT", kq_ev_oneshot),
        ("KQ_EV_ERROR", kq_ev_error),
        ("KQ_NOTE_EXIT", kq_note_exit),
    ):
        monkeypatch.setattr(select, attr, val, raising=False)
    return opened


def _assert_close_sigkills_stubborn_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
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


def _assert_poll_reap_close_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    prefix: str,
    require_trigger: bool,
) -> None:
    pid_file = tmp_path / f"{prefix}.pid"
    watcher_ref: list[StatusFeedWatcher] = []
    close_threads: list[threading.Thread] = []
    triggered = _install_racing_poll(monkeypatch, watcher_ref, close_threads)
    audit = KillpgAudit(monkeypatch)
    gpid: int | None = None

    try:
        store = ThreadStore(tmp_path / "data")
        store.save("p1", Thread("tid", "key", "Title", "", "open"))
        cmd = _holder_exit_script(tmp_path, f"{prefix}.py", pid_file)
        with chat(tmp_path / "data", RecordingAdapter(), MockRuntime()) as (core, _):
            watcher = StatusFeedWatcher(
                core,
                cmd,
                startup_timeout=5.0,
                restart_delay=0.05,
                max_restart_delay=0.2,
            )
            watcher_ref.append(watcher)
            watcher.start()
            wait_until(lambda: pid_file.exists())
            gpid = int(pid_file.read_text())
            if require_trigger:
                assert triggered.wait(timeout=3.0)
            else:
                wait_until(
                    lambda: triggered.is_set() or not Path(f"/proc/{gpid}").exists(),
                    timeout=3.0,
                )
            watcher.close()
        for t in close_threads:
            t.join(timeout=3.0)

        assert audit.violations == []
        if not require_trigger:
            _assert_dead(gpid)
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


def test_close_sigkills_stubborn_descendant_without_waitid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "waitid", None, raising=False)
    _assert_close_sigkills_stubborn_child(tmp_path, monkeypatch, "stubborn_live")


def test_close_never_races_with_poll_reap_without_waitid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "waitid", None, raising=False)
    _assert_poll_reap_close_race(
        tmp_path, monkeypatch, prefix="race_holder", require_trigger=False
    )


@pytest.mark.parametrize("esrch_mode", ["poll", "raise_esrch", "ev_error_esrch"])
def test_kqueue_fallback_tears_down_descendant_without_waitid_or_procfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, esrch_mode: str
) -> None:
    opened = _install_fake_kqueue(monkeypatch, mode=esrch_mode)
    audit = KillpgAudit(monkeypatch)
    adapter = RecordingAdapter()
    runs = tmp_path / "runs.txt"
    child_pid_file = tmp_path / "kq_holder.pid"
    gpid: int | None = None

    try:
        with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
            router.on_message("p1", "k1", "one")
            t1 = router.session("sess-1")
            assert t1 is not None
            cmd = write_script(
                tmp_path,
                "kq_holder.py",
                f"""
import json, pathlib, subprocess, sys, time
p = pathlib.Path({str(runs)!r})
run = len(p.read_text().splitlines()) + 1 if p.exists() else 1
with p.open("a") as fh:
    fh.write(f"{{run}}\\n")
if run == 1:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))
    print(json.dumps({{{t1.thread_id!r}: "blocked"}}), flush=True)
    time.sleep(0.05)
    sys.exit(5)
print(json.dumps({{{t1.thread_id!r}: "done"}}), flush=True)
time.sleep(60)
""",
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
                _assert_dead(gpid)

        assert opened
        assert all(kq.closed for kq in opened)
        assert audit.calls
        assert audit.violations == []
    finally:
        _kill_pid(gpid)


@pytest.mark.parametrize("attach_mode", ["raise_esrch", "ev_error_esrch"])
def test_kqueue_probe_detects_already_exited_zombie_at_attach(
    monkeypatch: pytest.MonkeyPatch, attach_mode: str
) -> None:
    real_waitid = os.waitid
    real_p_pid = os.P_PID
    real_flags = os.WEXITED | os.WNOHANG | os.WNOWAIT

    proc = subprocess.Popen([sys.executable, "-c", "import os; os._exit(3)"])
    try:
        wait_until(lambda: real_waitid(real_p_pid, proc.pid, real_flags) is not None)
        opened = _install_fake_kqueue(monkeypatch, mode=attach_mode, attach_only=True)
        probe = ProcessExitProbe(proc)
        try:
            assert probe.exited_nonreaping() is True
            assert probe.exited() is True
            assert proc.returncode is None
        finally:
            probe.close()
        assert len(opened) == 1 and opened[0].closed
    finally:
        proc.wait()


def test_locked_poll_fallback_never_races_with_close_without_nonreaping_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_nonreaping(monkeypatch)
    _assert_poll_reap_close_race(
        tmp_path, monkeypatch, prefix="tier4_race", require_trigger=True
    )


def test_close_sigkills_stubborn_descendant_without_any_nonreaping_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_nonreaping(monkeypatch)
    _assert_close_sigkills_stubborn_child(tmp_path, monkeypatch, "tier4_stubborn")
