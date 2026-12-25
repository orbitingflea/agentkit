from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    HostWorkspace,
    LaunchConfig,
    RunnerResult,
    Session,
    _env_hook,
    _lease,
    _proc,
    run,
)
from agentkit.agent._env_hook import LaunchWatch, PreparedLaunch, watch_launch
from agentkit.agent._lease import LaunchLease, launch_lease
from agentkit.agent._types import LaunchLane

HAS_PROC = Path("/proc/self/status").exists()

_WATCH_HOOK = """#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

cmd = sys.argv[1]
state = Path(os.environ["MOCK_HOOK_STATE"])
state.mkdir(parents=True, exist_ok=True)
mode = os.environ.get("MOCK_WATCH_MODE", "ok")


def log(entry):
    with (state / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\\n")


if cmd == "prepare":
    req = json.loads(sys.stdin.read())
    log({"cmd": "prepare", "req": req})
    cdir = state / "cfg" / req["session_id"]
    cdir.mkdir(parents=True, exist_ok=True)
    resp = {
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": 1,
        "host_config_dir": str(cdir),
        "mounts": [],
        "env": {},
        "extra_args": [],
    }
    forced_provider = os.environ.get("MOCK_HOOK_PROVIDER")
    if forced_provider:
        resp["provider"] = forced_provider
    sys.stdout.write(json.dumps(resp))
elif cmd == "release":
    req = json.loads(sys.stdin.read())
    log({"cmd": "release", "req": req})
    sys.stdout.write(json.dumps({"ok": True}))
elif cmd == "watch":
    (state / "watch.pid").write_text(str(os.getpid()), encoding="utf-8")
    if mode == "unsupported":
        log({"cmd": "watch_unsupported", "pid": os.getpid()})
        sys.exit(2)
    if mode == "hang_with_grandchild":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        gc_file = state / "grandchild.pid"
        gc_code = (
            "import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(gc_file)!r}, 'w', encoding='utf-8').write(str(os.getpid())); "
            "time.sleep(60)"
        )
        subprocess.Popen(
            [sys.executable, "-c", gc_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 5.0
        while not gc_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
    log({"cmd": "watch_start", "pid": os.getpid()})
    while True:
        line = sys.stdin.readline()
        if not line:
            log({"cmd": "watch_eof", "pid": os.getpid()})
            break
        text = line.strip()
        if not text:
            continue
        obj = json.loads(text)
        log({"cmd": "watch_msg", "msg": obj})
        if obj.get("cmd") == "track":
            (state / "tracked.flag").write_text("1", encoding="utf-8")
            if mode == "emit_events":
                for i in range(64):
                    ev = {
                        "event": "restart_required",
                        "lease_id": obj["lease_id"],
                        "lease_epoch": obj["lease_epoch"],
                        "reason": f"probe-{i}",
                        "deadline_at": None,
                    }
                    sys.stdout.write(json.dumps(ev) + "\\n")
                sys.stdout.flush()
    if mode == "hang_with_grandchild":
        time.sleep(60)
"""

_WAIT_FOR_TRACK_CLI = """#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path

_ = sys.stdin.read()
flag = Path(os.environ["MOCK_HOOK_STATE"]) / "tracked.flag"
deadline = time.monotonic() + 5.0
while not flag.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": "done",
    "session_id": "claude-native-watch",
    "num_turns": 1,
}))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not HAS_PROC:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text("ascii", errors="ignore")
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat_text[stat_text.rindex(")") + 2] != "Z"


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _kill_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _read_events(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "events.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]


def _watch_env(
    tmp_path: Path,
    write_exe: Callable[..., Path],
    *,
    mode: str = "ok",
    provider: str | None = None,
) -> tuple[Path, dict[str, str]]:
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _WATCH_HOOK)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "AGENTKIT_LAUNCH_HOOK": f"{sys.executable} {hook}",
        "MOCK_HOOK_STATE": str(state),
        "MOCK_WATCH_MODE": mode,
    }
    if provider is not None:
        env["MOCK_HOOK_PROVIDER"] = provider
    return state, env


def _open_lease(
    tmp_path: Path,
    env: dict[str, str],
    session_id: str,
    *,
    watch_delay_seconds: float | None = None,
    lane: LaunchLane = "call",
    model: str = "sonnet",
    ephemeral: bool = True,
) -> AbstractContextManager[LaunchLease]:
    return launch_lease(
        session_id=session_id,
        provider="claude",
        lane=lane,
        model=model,
        cwd=str(tmp_path),
        mode="host",
        ephemeral=ephemeral,
        watch_delay_seconds=watch_delay_seconds,
        env=env,
    )


def test_default_delay_skips_watch_for_short_runs(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    assert _lease._WATCH_START_DELAY_S == 300.0
    state, env = _watch_env(tmp_path, write_exe)

    with _open_lease(tmp_path, env, "short-1") as lease:
        lease.result = RunnerResult(reply="fast")

    assert [e["cmd"] for e in _read_events(state)] == ["prepare", "release"]
    assert not (state / "watch.pid").exists()


def test_long_lease_tracks_untracks_and_exits_before_release(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    state, env = _watch_env(tmp_path, write_exe, mode="emit_events", provider="agy")

    with _open_lease(
        tmp_path, env, "long-1", model="claude-sonnet-5-5", watch_delay_seconds=0.02
    ) as lease:
        assert _wait_for(lambda: (state / "tracked.flag").exists())
        lease.result = RunnerResult(reply="ok", native_session_id="nat-1")

    watch_pid = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(watch_pid)

    events = _read_events(state)
    assert [e["cmd"] for e in events] == [
        "prepare",
        "watch_start",
        "watch_msg",
        "watch_msg",
        "watch_eof",
        "release",
    ]
    track_msg = events[2]["msg"]
    assert track_msg == {
        "cmd": "track",
        "lease_id": "lease-long-1",
        "lease_epoch": 1,
        "provider": "agy",
        "host_config_dir": str(state / "cfg" / "long-1"),
        "model": "claude-sonnet-5-5",
        "cwd": str(tmp_path),
    }
    untrack_msg = events[3]["msg"]
    assert untrack_msg == {
        "cmd": "untrack",
        "lease_id": "lease-long-1",
        "lease_epoch": 1,
    }


def test_run_and_session_turn_renew_long_leases_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state, env = _watch_env(tmp_path, write_exe)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(_lease, "_WATCH_START_DELAY_S", 0.02)

    cli = write_exe(tmp_path / "bin" / "claude", _WAIT_FOR_TRACK_CLI)
    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)

    rec = run(
        "one-shot", config=cfg, workspace=HostWorkspace(work), ledger_path=None
    ).record
    assert rec.ok, rec.error_message
    pid_one = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(pid_one)

    (state / "tracked.flag").unlink()
    sess = Session(cfg, HostWorkspace(work), ledger_path=None)
    turn_rec = sess.turn("session-turn").record
    assert turn_rec.ok, turn_rec.error_message
    pid_two = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(pid_two)

    cmds = [e["cmd"] for e in _read_events(state)]
    expected_cycle = [
        "prepare",
        "watch_start",
        "watch_msg",
        "watch_msg",
        "watch_eof",
        "release",
    ]
    assert cmds == expected_cycle * 2


def test_unsupported_watch_subcommand_does_not_fail_lease(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    state, env = _watch_env(tmp_path, write_exe, mode="unsupported")

    with _open_lease(tmp_path, env, "unsup-1", watch_delay_seconds=0.01) as lease:
        assert _wait_for(lambda: (state / "watch.pid").exists())
        time.sleep(0.05)
        lease.result = RunnerResult(reply="still-ok")

    watch_pid = int((state / "watch.pid").read_text("utf-8"))
    assert _wait_for(lambda: not _pid_exists(watch_pid), timeout=2.0)
    cmds = [e["cmd"] for e in _read_events(state)]
    assert cmds[0] == "prepare" and cmds[-1] == "release"


def test_hung_watch_and_sigterm_ignoring_grandchild_killed_before_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    monkeypatch.setattr(_env_hook, "_WATCH_EOF_GRACE_S", 0.1)
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)
    state, env = _watch_env(tmp_path, write_exe, mode="hang_with_grandchild")

    watch_pid: int | None = None
    gc_pid: int | None = None
    try:
        with _open_lease(
            tmp_path,
            env,
            "hang-1",
            lane="long",
            model="opus",
            ephemeral=False,
            watch_delay_seconds=0.01,
        ) as lease:
            assert _wait_for(lambda: (state / "tracked.flag").exists())
            assert _wait_for(lambda: (state / "grandchild.pid").exists())
            watch_pid = int((state / "watch.pid").read_text("utf-8"))
            gc_pid = int((state / "grandchild.pid").read_text("utf-8"))
            lease.result = RunnerResult(reply="ok")

        assert not _pid_exists(watch_pid)
        assert _wait_for(lambda: not _alive(gc_pid), timeout=1.0)
        assert _read_events(state)[-1]["cmd"] == "release"
    finally:
        _kill_pid(gc_pid)
        _kill_pid(watch_pid)


def test_concurrent_exit_during_watch_spawn_leaves_no_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    state, env = _watch_env(tmp_path, write_exe)
    spawn_started = threading.Event()
    allow_spawn = threading.Event()
    real_watch_launch = _lease.watch_launch

    def delayed_watch_launch(
        prepared: PreparedLaunch,
        *,
        provider: str,
        model: str,
        cwd: str,
        env: Mapping[str, str],
    ) -> LaunchWatch | None:
        spawn_started.set()
        allow_spawn.wait(timeout=5.0)
        return real_watch_launch(
            prepared, provider=provider, model=model, cwd=cwd, env=env
        )

    monkeypatch.setattr(_lease, "watch_launch", delayed_watch_launch)

    def release_gate() -> None:
        spawn_started.wait(timeout=5.0)
        time.sleep(0.05)
        allow_spawn.set()

    releaser = threading.Thread(target=release_gate, daemon=True)
    releaser.start()
    try:
        with _open_lease(tmp_path, env, "race-1", watch_delay_seconds=0.0) as lease:
            assert spawn_started.wait(timeout=5.0)
            lease.result = RunnerResult(reply="exiting-mid-spawn")
    finally:
        allow_spawn.set()
        releaser.join(timeout=2.0)

    watch_pid = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(watch_pid)
    events = _read_events(state)
    assert [e["cmd"] for e in events] == [
        "prepare",
        "watch_start",
        "watch_msg",
        "watch_msg",
        "watch_eof",
        "release",
    ]


def test_keyboard_interrupt_in_body_and_during_teardown_leaves_no_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    monkeypatch.setattr(_env_hook, "_WATCH_EOF_GRACE_S", 0.2)
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)
    state, env = _watch_env(tmp_path, write_exe, mode="hang_with_grandchild")

    real_sleep = _proc.time.sleep
    real_signal_session = _proc._signal_session
    armed = False
    interrupted_twice = False

    def arm_on_sigterm(sid: int, sig: signal.Signals) -> None:
        nonlocal armed
        real_signal_session(sid, sig)
        if sig == signal.SIGTERM:
            armed = True

    def interrupt_during_grace(seconds: float) -> None:
        nonlocal armed, interrupted_twice
        if armed:
            armed = False
            interrupted_twice = True
            raise KeyboardInterrupt()
        real_sleep(seconds)

    monkeypatch.setattr(_proc, "_signal_session", arm_on_sigterm)
    monkeypatch.setattr(_proc.time, "sleep", interrupt_during_grace)

    watch_pid: int | None = None
    gc_pid: int | None = None
    try:
        with (
            pytest.raises(KeyboardInterrupt),
            _open_lease(
                tmp_path,
                env,
                "kbint-1",
                lane="long",
                model="opus",
                ephemeral=False,
                watch_delay_seconds=0.01,
            ),
        ):
            assert _wait_for(lambda: (state / "tracked.flag").exists())
            assert _wait_for(lambda: (state / "grandchild.pid").exists())
            watch_pid = int((state / "watch.pid").read_text("utf-8"))
            gc_pid = int((state / "grandchild.pid").read_text("utf-8"))
            raise KeyboardInterrupt()

        assert interrupted_twice
        assert watch_pid is not None and not _pid_exists(watch_pid)
        assert gc_pid is not None and _wait_for(lambda: not _alive(gc_pid), timeout=1.0)
        events = _read_events(state)
        assert events[-1]["cmd"] == "release"
        assert events[-1]["req"]["reason"] == "error"
        assert events[-1]["req"]["report"] == {"error_kind": "setup_failed"}
    finally:
        _kill_pid(gc_pid)
        _kill_pid(watch_pid)


def test_keyboard_interrupt_during_mid_spawn_join_waits_for_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    state, env = _watch_env(tmp_path, write_exe)
    spawn_started = threading.Event()
    allow_spawn = threading.Event()
    real_watch_launch = _lease.watch_launch

    def delayed_watch_launch(
        prepared: PreparedLaunch,
        *,
        provider: str,
        model: str,
        cwd: str,
        env: Mapping[str, str],
    ) -> LaunchWatch | None:
        spawn_started.set()
        allow_spawn.wait(timeout=5.0)
        return real_watch_launch(
            prepared, provider=provider, model=model, cwd=cwd, env=env
        )

    monkeypatch.setattr(_lease, "watch_launch", delayed_watch_launch)

    real_wait = threading.Event.wait
    real_is_alive = threading.Thread.is_alive
    interrupted_wait = False

    def interrupting_wait(self: threading.Event, timeout: float | None = None) -> bool:
        nonlocal interrupted_wait
        if timeout == 0.1 and not interrupted_wait:
            interrupted_wait = True
            allow_spawn.set()
            raise KeyboardInterrupt()
        return real_wait(self, timeout=timeout)

    def premature_stopped_is_alive(self: threading.Thread) -> bool:
        if interrupted_wait and self.name.startswith("agentkit-lease-watch-"):
            return False
        return real_is_alive(self)

    monkeypatch.setattr(threading.Event, "wait", interrupting_wait)
    monkeypatch.setattr(threading.Thread, "is_alive", premature_stopped_is_alive)

    try:
        with (
            pytest.raises(KeyboardInterrupt),
            _open_lease(
                tmp_path, env, "race-kbint-1", watch_delay_seconds=0.0
            ) as lease,
        ):
            assert spawn_started.wait(timeout=5.0)
            lease.result = RunnerResult(reply="done")
    finally:
        allow_spawn.set()

    assert interrupted_wait
    watch_pid = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(watch_pid)
    events = _read_events(state)
    assert events[-1]["cmd"] == "release"


def test_watch_thread_start_failures_stay_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    write_exe: Callable[..., Path],
) -> None:
    state, env = _watch_env(tmp_path, write_exe)
    real_start = threading.Thread.start

    def fail_runtime(self: threading.Thread) -> None:
        if self.name.startswith("agentkit-lease-watch-"):
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_runtime)
    with (
        caplog.at_level("WARNING", logger="agentkit"),
        _open_lease(tmp_path, env, "rterr-1", watch_delay_seconds=0.01) as lease,
    ):
        lease.result = RunnerResult(reply="ok")
    assert "watch thread failed to start" in caplog.text.lower()
    assert [e["cmd"] for e in _read_events(state)] == ["prepare", "release"]

    state2, env2 = _watch_env(tmp_path / "k", write_exe)

    def kbint_after_spawn(self: threading.Thread) -> None:
        real_start(self)
        if self.name.startswith("agentkit-lease-watch-"):
            raise KeyboardInterrupt()

    monkeypatch.setattr(threading.Thread, "start", kbint_after_spawn)
    with (
        pytest.raises(KeyboardInterrupt),
        _open_lease(tmp_path, env2, "kbstart-1", watch_delay_seconds=0.05),
    ):
        pass
    time.sleep(0.1)
    assert not (state2 / "watch.pid").exists()
    assert [e["cmd"] for e in _read_events(state2)] == ["prepare", "release"]


def test_watch_launch_missing_binary_returns_none_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    prepared = PreparedLaunch(
        hook_cmd=("/nonexistent/agentkit-watch-hook",),
        lease_id="lease-miss",
        lease_epoch=1,
        host_config_dir="/tmp/cfg",
        mounts=(),
        env={},
        extra_args=(),
    )
    with caplog.at_level("WARNING", logger="agentkit"):
        assert (
            watch_launch(prepared, provider="claude", model="m", cwd="/tmp", env={})
            is None
        )
    assert "watch failed to start" in caplog.text.lower()


def test_watch_launch_stop_is_idempotent(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    state, env = _watch_env(tmp_path, write_exe)
    prepared = PreparedLaunch(
        hook_cmd=(sys.executable, str(tmp_path / "hook.py")),
        lease_id="lease-idem",
        lease_epoch=2,
        host_config_dir=str(tmp_path / "cfg"),
        mounts=(),
        env={},
        extra_args=(),
    )
    watch = watch_launch(
        prepared, provider="claude", model="m", cwd=str(tmp_path), env=env
    )
    assert watch is not None
    assert _wait_for(lambda: (state / "tracked.flag").exists())
    watch.stop()
    watch.stop()
    watch_pid = int((state / "watch.pid").read_text("utf-8"))
    assert not _pid_exists(watch_pid)
    msgs = [e["msg"] for e in _read_events(state) if e["cmd"] == "watch_msg"]
    assert [m["cmd"] for m in msgs] == ["track", "untrack"]
