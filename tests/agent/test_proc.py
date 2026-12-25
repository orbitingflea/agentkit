from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import _proc
from agentkit.agent._proc import ProcError, run_process

PY = sys.executable
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
HAS_PROC = Path("/proc/self/status").exists()


def _alive(pid: int) -> bool:
    # A zombie still accepts signal 0, so /proc state "Z" counts as dead when readable.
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


def test_run_process_feeds_stdin_and_captures_output() -> None:
    code = "import sys; d = sys.stdin.read(); print(d.upper()); print('e', file=sys.stderr)"
    out = run_process([PY, "-c", code], stdin=b"hi", env=ENV, timeout_seconds=30)
    assert (out.returncode, out.stdout, out.stderr) == (0, b"HI\n", b"e\n")
    assert not out.timed_out and not out.memory_exceeded


def test_run_process_passes_only_given_env_and_fds() -> None:
    with tempfile.TemporaryFile() as extra:
        extra.write(b"from-fd")
        extra.seek(0)
        fd = extra.fileno()
        code = f"import os; print(sorted(os.environ)); print(os.read({fd}, 7))"
        out = run_process(
            [PY, "-c", code],
            stdin=b"",
            env={"ONLY": "1"},
            timeout_seconds=30,
            pass_fds=(fd,),
        )
    lines = out.stdout.decode().splitlines()
    assert "'ONLY'" in lines[0] and "PATH" not in lines[0]
    assert lines[1] == "b'from-fd'"


def test_run_process_uses_given_cwd(tmp_path: Path) -> None:
    out = run_process(
        [PY, "-c", "import os; print(os.getcwd())"],
        stdin=b"",
        env=ENV,
        timeout_seconds=30,
        cwd=tmp_path,
    )
    assert out.returncode == 0 and out.stdout.decode().strip() == os.path.realpath(
        tmp_path
    )


def test_timeout_kills_whole_group_including_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.1)
    pid_file = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time;"
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(pid_file)!r}, 'w').write(str(c.pid));"
        "time.sleep(60)"
    )
    started = time.monotonic()
    out = run_process([PY, "-c", code], stdin=b"", env=ENV, timeout_seconds=0.5)
    assert out.timed_out and out.returncode != 0
    assert time.monotonic() - started < 0.5 + _proc.KILL_GRACE_SECONDS + 5
    child = int(pid_file.read_text())
    for _ in range(100):
        if not _alive(child):
            break
        time.sleep(0.05)
    assert not _alive(child)


def test_lingering_descendant_is_killed_after_leader_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.1)
    pid_file = tmp_path / "child.pid"
    code = (
        "import subprocess, sys;"
        "c = subprocess.Popen([sys.executable, '-c',"
        " 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']);"
        f"open({str(pid_file)!r}, 'w').write(str(c.pid))"
    )
    out = run_process([PY, "-c", code], stdin=b"", env=ENV, timeout_seconds=30)
    assert out.returncode == 0 and not out.timed_out
    child = int(pid_file.read_text())
    for _ in range(100):
        if not _alive(child):
            break
        time.sleep(0.05)
    assert not _alive(child)


@pytest.mark.skipif(not HAS_PROC, reason="needs Linux /proc")
def test_run_process_teardown_kills_child_in_separate_pgid() -> None:
    child = (
        "import os, time; os.setpgrp();"
        " print(os.getpid(), os.getpgrp(), os.getsid(0), flush=True); time.sleep(60)"
    )
    code = (
        "import os, subprocess, sys;"
        f" c = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE);"
        " assert c.stdout is not None;"
        " print(os.getpgrp(), c.stdout.readline().decode().strip())"
    )
    out = run_process([PY, "-c", code], stdin=b"", env=ENV, timeout_seconds=30)
    assert out.returncode == 0 and not out.timed_out
    leader_pgid, child_pid, child_pgid, child_sid = (int(x) for x in out.stdout.split())
    assert child_pgid == child_pid != leader_pgid
    assert child_sid == leader_pgid
    for _ in range(100):
        if not _alive(child_pid):
            break
        time.sleep(0.05)
    assert not _alive(child_pid)


def test_memrun_normal_exit_stats_and_pass_fd(
    tmp_path: Path, install_fake_memrun: Callable[..., Path]
) -> None:
    install_fake_memrun()
    log_path = tmp_path / "memrun.json"
    with tempfile.TemporaryFile() as extra1, tempfile.TemporaryFile() as extra2:
        extra1.write(b"alpha")
        extra1.seek(0)
        extra2.write(b"beta")
        extra2.seek(0)
        fd1, fd2 = extra1.fileno(), extra2.fileno()
        code = (
            f"import os; print(os.read({fd1}, 5).decode(), os.read({fd2}, 4).decode())"
        )
        env = {
            **ENV,
            "FAKE_MEMRUN_LOG": str(log_path),
            "FAKE_MEMRUN_PEAK_BYTES": str(42 * 1024 * 1024 + 700_000),
        }
        out = run_process(
            [PY, "-c", code],
            stdin=b"",
            env=env,
            timeout_seconds=30,
            memory_limit_mb=512,
            pass_fds=(fd1, fd2),
        )
    assert out.returncode == 0 and not out.timed_out and not out.memory_exceeded
    assert out.stdout == b"alpha beta\n"
    assert out.peak_memory_mb == 43
    logged = json.loads(log_path.read_text("utf-8"))
    assert logged["mem"] == "512M" and logged["quiet"] is True
    assert logged["pass_fd"] == [fd1, fd2]
    assert logged["cmd"] == [PY, "-c", code]

    out_null = run_process(
        [PY, "-c", "pass"],
        stdin=b"",
        env={**ENV, "FAKE_MEMRUN_PEAK_BYTES": "null"},
        timeout_seconds=30,
        memory_limit_mb=64,
    )
    assert out_null.returncode == 0 and out_null.peak_memory_mb is None


def test_memrun_oom_sets_memory_exceeded(
    install_fake_memrun: Callable[..., Path],
) -> None:
    install_fake_memrun()
    out = run_process(
        [PY, "-c", "pass"],
        stdin=b"",
        env={
            **ENV,
            "FAKE_MEMRUN_OOM": "1",
            "FAKE_MEMRUN_PEAK_BYTES": str(128 * 1024 * 1024),
        },
        timeout_seconds=30,
        memory_limit_mb=128,
    )
    assert out.memory_exceeded and not out.timed_out
    assert out.returncode == 99 and out.peak_memory_mb == 128

    out_no_stats = run_process(
        [PY, "-c", "pass"],
        stdin=b"",
        env={**ENV, "FAKE_MEMRUN_OOM": "1", "FAKE_MEMRUN_SKIP_STATS": "1"},
        timeout_seconds=30,
        memory_limit_mb=128,
    )
    assert out_no_stats.memory_exceeded and out_no_stats.peak_memory_mb is None


@pytest.mark.parametrize("code", [2, 97, 98, 125])
def test_memrun_infra_exit_raises_proc_error(
    install_fake_memrun: Callable[..., Path], code: int
) -> None:
    install_fake_memrun()
    with pytest.raises(ProcError, match="daemon detail"):
        run_process(
            [PY, "-c", "pass"],
            stdin=b"",
            env={
                **ENV,
                "FAKE_MEMRUN_INFRA_EXIT": str(code),
                "FAKE_MEMRUN_STDERR": "daemon detail",
            },
            timeout_seconds=30,
            memory_limit_mb=128,
        )
    # Child exiting with 97/98/125 after memrun writes stats is a normal child exit.
    out = run_process(
        [PY, "-c", f"import sys; sys.exit({code})"],
        stdin=b"",
        env={**ENV, "FAKE_MEMRUN_PEAK_BYTES": str(10 * 1024 * 1024)},
        timeout_seconds=30,
        memory_limit_mb=128,
    )
    assert (
        out.returncode == code and not out.memory_exceeded and out.peak_memory_mb == 10
    )


def test_memrun_timeout_tears_down_cleanly(
    tmp_path: Path, install_fake_memrun: Callable[..., Path]
) -> None:
    install_fake_memrun()
    pid_file = tmp_path / "child.pid"
    code = (
        "import os, time;"
        f" open({str(pid_file)!r}, 'w').write(str(os.getpid()));"
        " time.sleep(60)"
    )
    out = run_process(
        [PY, "-c", code],
        stdin=b"",
        env={
            **ENV,
            "FAKE_MEMRUN_WRITE_ON_TERM": "1",
            "FAKE_MEMRUN_PEAK_BYTES": str(25 * 1024 * 1024),
        },
        timeout_seconds=0.6,
        memory_limit_mb=128,
    )
    assert out.timed_out and not out.memory_exceeded and out.peak_memory_mb == 25
    child_pid = int(pid_file.read_text())
    for _ in range(100):
        if not _alive(child_pid):
            break
        time.sleep(0.05)
    assert not _alive(child_pid)


def test_memory_limit_fails_closed_without_memrun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_proc, "_find_memrun", lambda: None)
    with pytest.raises(ProcError, match="memrun"):
        run_process(
            [PY, "-c", "pass"], stdin=b"", env=ENV, timeout_seconds=5, memory_limit_mb=1
        )
    out = run_process([PY, "-c", "pass"], stdin=b"", env=ENV, timeout_seconds=5)
    assert out.returncode == 0 and out.peak_memory_mb is None


def test_memrun_child_exit_99_not_oom_when_stats_says_false(
    install_fake_memrun: Callable[..., Path],
) -> None:
    install_fake_memrun()
    out = run_process(
        [PY, "-c", "import sys; sys.exit(99)"],
        stdin=b"",
        env={**ENV, "FAKE_MEMRUN_PEAK_BYTES": str(6 * 1024 * 1024)},
        timeout_seconds=30,
        memory_limit_mb=64,
    )
    assert out.returncode == 99 and not out.memory_exceeded and out.peak_memory_mb == 6


def test_memrun_strips_inherited_memrun_job(
    monkeypatch: pytest.MonkeyPatch, install_fake_memrun: Callable[..., Path]
) -> None:
    install_fake_memrun()
    monkeypatch.setenv("MEMRUN_JOB", "memrun-1-00000000.scope")
    out = run_process(
        [PY, "-c", "import os; print(os.environ.get('MEMRUN_JOB', 'ABSENT'))"],
        stdin=b"",
        env={**ENV, "MEMRUN_JOB": "memrun-2-00000000.scope"},
        timeout_seconds=30,
        memory_limit_mb=64,
    )
    assert out.returncode == 0 and out.stdout.decode().strip() == "ABSENT"


def test_memrun_timeout_sends_single_sigterm_to_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    # A leader that restores SIG_DFL after handling the first SIGTERM (like real memrun)
    # must survive teardown and write stats.json instead of being killed by a second SIGTERM.
    script = write_exe(
        tmp_path / "single-term-memrun",
        "#!/usr/bin/env python3\n"
        "import json, signal, sys, time\n"
        "stats_file = sys.argv[sys.argv.index('--stats-file') + 1]\n"
        "got = []\n"
        "def h(s, f):\n"
        "    got.append(s)\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "while not got:\n"
        "    time.sleep(0.02)\n"
        "time.sleep(0.1)\n"
        "with open(stats_file, 'w') as fh:\n"
        "    json.dump({'peak_bytes': 16 * 1024 * 1024, 'oom_killed': False}, fh)\n"
        "sys.exit(143)\n",
    )
    monkeypatch.setattr(_proc, "_find_memrun", lambda: str(script))
    out = run_process(
        [PY, "-c", "pass"],
        stdin=b"",
        env=ENV,
        timeout_seconds=1.0,
        memory_limit_mb=64,
    )
    assert out.timed_out and out.returncode == 143 and out.peak_memory_mb == 16


def test_read_memrun_stats_handles_corrupt_and_extreme_values(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    assert _proc._read_memrun_stats(bad_utf8) == (True, False, None, False)

    huge = tmp_path / "huge.json"
    huge.write_text(
        json.dumps({"peak_bytes": 10**320, "oom_killed": "false"}),
        encoding="utf-8",
    )
    assert _proc._read_memrun_stats(huge) == (True, True, None, False)


def test_find_memrun_resolves_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    exe = write_exe(tmp_path / "relbin" / "memrun")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "relbin")
    found = _proc._find_memrun()
    assert found is not None and os.path.isabs(found) and Path(found) == exe
