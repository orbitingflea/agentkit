from __future__ import annotations

import ast
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import HostWorkspace, LaunchConfig, _env_hook, _proc, run
from agentkit.agent._env_hook import (
    LaunchHookError,
    PreparedLaunch,
    prepare_launch,
    release_launch,
)
from agentkit.agent._proc import run_process

PY = sys.executable
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
HAS_PROC = Path("/proc/self/status").exists()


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


def _wait_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def _kill_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _write_exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _imports_subprocess(path: Path) -> bool:
    tree = ast.parse(path.read_text("utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(
                alias.name == "subprocess" or alias.name.startswith("subprocess.")
                for alias in node.names
            ):
                return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "subprocess" or mod.startswith("subprocess."):
                return True
    return False


def test_proc_is_sole_subprocess_importer() -> None:
    src_dir = REPO_ROOT / "src" / "agentkit" / "agent"
    importers = sorted(p.name for p in src_dir.rglob("*.py") if _imports_subprocess(p))
    assert importers == ["_proc.py"]


_GRANDCHILD_HOOK = """#!/usr/bin/env python3
import os, subprocess, sys, time
from pathlib import Path

pid_file = Path(os.environ["HOOK_GRANDCHILD_PID_FILE"])
ignore_term = os.environ.get("HOOK_IGNORE_TERM") == "1"
keep_stdio = os.environ.get("HOOK_KEEP_STDIO") == "1"
sleep_s = float(os.environ.get("HOOK_SLEEP_S", "60"))

child_code = (
    "import os, signal, time; "
    + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_term else "")
    + f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(os.getpid())); "
    + f"time.sleep({sleep_s!r})"
)
stdio = None if keep_stdio else subprocess.DEVNULL
subprocess.Popen([sys.executable, "-c", child_code], stdout=stdio, stderr=stdio)
deadline = time.monotonic() + 5.0
while not pid_file.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
time.sleep(sleep_s)
"""


def test_prepare_launch_timeout_kills_sigterm_ignoring_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)
    hook = _write_exe(tmp_path / "hook.py", _GRANDCHILD_HOOK)
    pid_file = tmp_path / "gc.pid"
    env = {
        **ENV,
        "HOOK_GRANDCHILD_PID_FILE": str(pid_file),
        "HOOK_IGNORE_TERM": "1",
        "HOOK_KEEP_STDIO": "0",
        "HOOK_SLEEP_S": "60",
    }
    gc_pid: int | None = None
    try:
        with pytest.raises(LaunchHookError) as exc:
            prepare_launch(
                (PY, str(hook)),
                session_id="s1",
                provider="claude",
                lane="call",
                model="m",
                cwd=str(tmp_path),
                mode="host",
                ephemeral=True,
                timeout_seconds=1.0,
                env=env,
            )
        assert exc.value.error_kind == "timed_out"
        assert pid_file.exists()
        gc_pid = int(pid_file.read_text("utf-8").strip())
        assert _wait_dead(gc_pid), f"grandchild {gc_pid} survived prepare timeout"
    finally:
        _kill_pid(gc_pid)


def test_prepare_launch_timeout_does_not_block_on_inherited_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)
    hook = _write_exe(tmp_path / "hook.py", _GRANDCHILD_HOOK)
    pid_file = tmp_path / "gc_pipe.pid"
    env = {
        **ENV,
        "HOOK_GRANDCHILD_PID_FILE": str(pid_file),
        "HOOK_IGNORE_TERM": "0",
        "HOOK_KEEP_STDIO": "1",
        "HOOK_SLEEP_S": "12",
    }
    gc_pid: int | None = None
    started = time.monotonic()
    try:
        with pytest.raises(LaunchHookError) as exc:
            prepare_launch(
                (PY, str(hook)),
                session_id="s2",
                provider="claude",
                lane="call",
                model="m",
                cwd=str(tmp_path),
                mode="host",
                ephemeral=True,
                timeout_seconds=1.0,
                env=env,
            )
        elapsed = time.monotonic() - started
        assert exc.value.error_kind == "timed_out"
        assert pid_file.exists()
        gc_pid = int(pid_file.read_text("utf-8").strip())
        assert elapsed < 5.0, f"prepare blocked on grandchild stdio ({elapsed:.2f}s)"
        assert _wait_dead(gc_pid), f"grandchild {gc_pid} survived prepare timeout"
    finally:
        _kill_pid(gc_pid)


def test_release_launch_timeout_kills_grandchild_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(_env_hook, "_RELEASE_TIMEOUT_S", 0.3)
    hook = _write_exe(tmp_path / "hook.py", _GRANDCHILD_HOOK)
    pid_file = tmp_path / "rel_gc.pid"
    prepared = PreparedLaunch(
        hook_cmd=(PY, str(hook)),
        lease_id="lease-1",
        lease_epoch=1,
        host_config_dir="",
        mounts=(),
        env={},
        extra_args=(),
    )
    env = {
        **ENV,
        "HOOK_GRANDCHILD_PID_FILE": str(pid_file),
        "HOOK_IGNORE_TERM": "1",
        "HOOK_KEEP_STDIO": "0",
        "HOOK_SLEEP_S": "60",
    }
    gc_pid: int | None = None
    try:
        with caplog.at_level("WARNING", logger="agentkit"):
            release_launch(prepared, reason="completed", env=env)
        assert pid_file.exists()
        gc_pid = int(pid_file.read_text("utf-8").strip())
        assert _wait_dead(gc_pid), f"grandchild {gc_pid} survived release timeout"
        assert "timed out" in caplog.text.lower()
    finally:
        _kill_pid(gc_pid)


def test_second_keyboard_interrupt_during_grace_still_sigkills_and_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leader_file = tmp_path / "leader.pid"
    child_file = tmp_path / "child.pid"
    child_code = (
        "import os, signal, time;"
        " signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        f" open({str(child_file)!r}, 'w', encoding='utf-8').write(str(os.getpid()));"
        " time.sleep(60)"
    )
    leader_code = (
        "import os, signal, subprocess, sys, time;"
        " signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        f" open({str(leader_file)!r}, 'w', encoding='utf-8').write(str(os.getpid()));"
        f" subprocess.Popen([sys.executable, '-c', {child_code!r}]);"
        " time.sleep(60)"
    )

    real_sleep = time.sleep
    real_signal_session = _proc._signal_session
    armed = False
    interrupted = False

    def arm_on_sigterm(sid: int, sig: signal.Signals) -> None:
        nonlocal armed
        real_signal_session(sid, sig)
        if sig == signal.SIGTERM:
            armed = True

    def interrupt_during_grace(seconds: float) -> None:
        nonlocal armed, interrupted
        if armed:
            armed = False
            interrupted = True
            raise KeyboardInterrupt()
        real_sleep(seconds)

    monkeypatch.setattr(_proc, "_signal_session", arm_on_sigterm)
    monkeypatch.setattr(_proc.time, "sleep", interrupt_during_grace)

    leader_pid: int | None = None
    child_pid: int | None = None
    try:
        with pytest.raises(KeyboardInterrupt):
            run_process(
                [PY, "-c", leader_code],
                stdin=b"",
                env=ENV,
                timeout_seconds=0.6,
            )
        assert interrupted
        leader_pid = int(leader_file.read_text("utf-8").strip())
        child_pid = int(child_file.read_text("utf-8").strip())
        assert _wait_dead(
            leader_pid, timeout=0.5
        ), f"leader {leader_pid} survived double Ctrl-C"
        assert _wait_dead(
            child_pid, timeout=0.5
        ), f"child {child_pid} survived double Ctrl-C"
        assert not _pid_exists(leader_pid), f"leader {leader_pid} was not reaped"
    finally:
        _kill_pid(child_pid)
        _kill_pid(leader_pid)


_STRICT_MEMRUN = """#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path

args = sys.argv[1:]
sep = args.index("--")
mem_args = args[:sep]
inner = args[sep + 1:]
stats_path = Path(mem_args[mem_args.index("--stats-file") + 1])
record_path = Path(os.environ["STRICT_MEMRUN_RECORD"])
record = {
    "memrun_dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
    "memrun_xdg": os.environ.get("XDG_RUNTIME_DIR"),
    "memrun_socket": os.environ.get("MEMGATED_SOCKET"),
    "inner_argv": inner,
}
record_path.write_text(json.dumps(record), encoding="utf-8")

expected_dbus = os.environ.get("STRICT_EXPECT_DBUS")
if expected_dbus is not None and os.environ.get("DBUS_SESSION_BUS_ADDRESS") != expected_dbus:
    print(
        f"dbus mismatch: got {os.environ.get('DBUS_SESSION_BUS_ADDRESS')!r}",
        file=sys.stderr,
    )
    sys.exit(125)

pass_fds = tuple(
    int(mem_args[i + 1])
    for i in range(len(mem_args) - 1)
    if mem_args[i] == "--pass-fd"
)
proc = subprocess.run(inner, check=False, pass_fds=pass_fds)
stats_path.write_text(
    json.dumps({"peak_bytes": 12 * 1024 * 1024, "oom_killed": False}),
    encoding="utf-8",
)
sys.exit(proc.returncode)
"""

_NO_MOUNT_DBUS_HOOK = """#!/usr/bin/env python3
import json, sys

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
if cmd == "prepare":
    sys.stdout.write(json.dumps({
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": 1,
        "host_config_dir": "",
        "mounts": [],
        "env": {
            "DBUS_SESSION_BUS_ADDRESS": "",
            "HOOK_SECRET": "top-secret-token-123",
        },
        "extra_args": [],
    }))
else:
    sys.stdout.write(json.dumps({"ok": True}))
"""

_FAKE_AGY = """#!/usr/bin/env python3
import json, os, sys

_ = sys.stdin.read()
info = {
    "dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
    "secret": os.environ.get("HOOK_SECRET"),
    "xdg": os.environ.get("XDG_RUNTIME_DIR"),
}
print(json.dumps({
    "event": "result",
    "result": {
        "conversation_id": "agy-dbus-1",
        "status": "SUCCESS",
        "response": json.dumps(info),
    },
}))
"""


def test_host_hook_without_mounts_keeps_host_dbus_for_memrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    hook = _write_exe(tmp_path / "hook.py", _NO_MOUNT_DBUS_HOOK)
    cli = _write_exe(tmp_path / "bin" / "agy", _FAKE_AGY)
    memrun = _write_exe(tmp_path / "memrun", _STRICT_MEMRUN)
    record_path = tmp_path / "memrun-record.json"

    host_dbus = "unix:path=/run/user/1000/bus"
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", host_dbus)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("STRICT_MEMRUN_RECORD", str(record_path))
    monkeypatch.setenv("STRICT_EXPECT_DBUS", host_dbus)
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{PY} {hook}")
    monkeypatch.setattr(_proc, "_find_memrun", lambda: str(memrun))

    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    ws = HostWorkspace(work, memory_limit_mb=64)
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    data: dict[str, Any] = json.loads(rec.reply or "")
    assert data["dbus"] == ""
    assert data["secret"] == "top-secret-token-123"
    assert data["xdg"] == "/run/user/1000"

    mem_info: dict[str, Any] = json.loads(record_path.read_text("utf-8"))
    assert mem_info["memrun_dbus"] == host_dbus
    argv_joined = " ".join(mem_info["inner_argv"])
    assert "top-secret-token-123" not in argv_joined
    assert "HOOK_SECRET" not in argv_joined


def test_run_process_memrun_overrides_unset_pass_fds_and_rejects_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memrun = _write_exe(tmp_path / "memrun", _STRICT_MEMRUN)
    record_path = tmp_path / "memrun-direct.json"
    host_dbus = "unix:path=/run/user/1000/bus"
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", host_dbus)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setattr(_proc, "_find_memrun", lambda: str(memrun))

    # 1. Override via env + unset via child_memrun_overrides + pass_fds through env wrapper.
    with tempfile.TemporaryFile() as extra:
        extra.write(b"fd-ok")
        extra.seek(0)
        fd = extra.fileno()
        code = (
            "import json, os; print(json.dumps({"
            "'dbus': os.environ.get('DBUS_SESSION_BUS_ADDRESS'),"
            "'xdg': os.environ.get('XDG_RUNTIME_DIR'),"
            "'secret': os.environ.get('API_SECRET'),"
            f"'fd': os.read({fd}, 5).decode()"
            "}))"
        )
        out = run_process(
            [PY, "-c", code],
            stdin=b"",
            env={
                **ENV,
                "STRICT_MEMRUN_RECORD": str(record_path),
                "STRICT_EXPECT_DBUS": host_dbus,
                "XDG_RUNTIME_DIR": "/tmp/custom-xdg",
                "API_SECRET": "never-on-argv",
            },
            child_memrun_overrides={"DBUS_SESSION_BUS_ADDRESS": None},
            timeout_seconds=30,
            memory_limit_mb=64,
            pass_fds=(fd,),
        )
    assert out.returncode == 0
    seen = json.loads(out.stdout.decode("utf-8"))
    assert seen == {
        "dbus": None,
        "xdg": "/tmp/custom-xdg",
        "secret": "never-on-argv",
        "fd": "fd-ok",
    }
    mem_info = json.loads(record_path.read_text("utf-8"))
    assert mem_info["memrun_dbus"] == host_dbus
    assert mem_info["memrun_xdg"] == "/run/user/1000"
    inner_argv: list[str] = mem_info["inner_argv"]
    env_prefix = inner_argv[: inner_argv.index(PY)]
    assert "never-on-argv" not in " ".join(inner_argv)
    assert all("API_SECRET" not in arg for arg in env_prefix)

    # 2. child_memrun_overrides also applies when memory_limit_mb == 0.
    out_plain = run_process(
        [
            PY,
            "-c",
            "import os; print(repr(os.environ.get('DBUS_SESSION_BUS_ADDRESS')))",
        ],
        stdin=b"",
        env={**ENV, "DBUS_SESSION_BUS_ADDRESS": host_dbus},
        child_memrun_overrides={"DBUS_SESSION_BUS_ADDRESS": ""},
        timeout_seconds=30,
    )
    assert out_plain.returncode == 0 and out_plain.stdout.decode().strip() == "''"

    # 3. Non-_MEMRUN_ENV_KEYS in child_memrun_overrides are rejected.
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        run_process(
            [PY, "-c", "pass"],
            stdin=b"",
            env=ENV,
            child_memrun_overrides={"ANTHROPIC_API_KEY": "sk-secret"},
            timeout_seconds=30,
        )

    # 4. Host lacks DBUS_SESSION_BUS_ADDRESS while child sets it to "": memrun sees unset, child sees "".
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    out_absent = run_process(
        [
            PY,
            "-c",
            "import os; print(repr(os.environ.get('DBUS_SESSION_BUS_ADDRESS')))",
        ],
        stdin=b"",
        env={
            **ENV,
            "STRICT_MEMRUN_RECORD": str(record_path),
            "DBUS_SESSION_BUS_ADDRESS": "",
        },
        timeout_seconds=30,
        memory_limit_mb=64,
    )
    assert out_absent.returncode == 0 and out_absent.stdout.decode().strip() == "''"
    mem_absent = json.loads(record_path.read_text("utf-8"))
    assert mem_absent["memrun_dbus"] is None
