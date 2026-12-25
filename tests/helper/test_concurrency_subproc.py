"""Subprocess concurrency cap and SIGKILL recovery tests for agentkit-helper."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from agentkit.helper import _cli, _slots
from agentkit.helper._root import Root

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def _event(
    *,
    session_id: str = "s1",
    event: str = "Stop",
    launch: str = "interactive-cli",
    transcript_path: str | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "event": event,
        "launch": launch,
        "transcript_path": transcript_path,
    }


def _queue_one(
    state_root: Path,
    sid: str,
    helper: str = "light",
    *,
    payload: str | None = None,
    name: str = "1.1.aaaaaaaa.json",
) -> Path:
    root = state_root / sid.encode().hex() / helper
    (root / "queue").mkdir(parents=True, exist_ok=True)
    text = payload if payload is not None else json.dumps(_event(session_id=sid))
    (root / "queue" / name).write_text(text, encoding="utf-8")
    return root


def _read_telemetry(state_root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line
    ]


def _setup_subproc_fixture(
    tmp_path: Path, *, max_concurrency: int, sleep_s: float = 0.18
) -> tuple[Path, Path, dict[str, str]]:
    pkg_dir = tmp_path / "pkgs"
    pkg_dir.mkdir()
    state_home = tmp_path / "state"
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agentkit-helper").mkdir(parents=True)
    trace_path = tmp_path / "trace.jsonl"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "systemd-run"
    stub.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {shlex.quote(str(tmp_path / 'spawn.log'))}\n",
        "utf-8",
    )
    stub.chmod(0o755)
    (pkg_dir / "fake_plug.py").write_text(
        "from agentkit.helper import Plugin\n"
        "PLUGIN = Plugin(lambda ctx: 'pre', lambda ctx: 'go', lambda ctx, rec: ())\n",
        "utf-8",
    )
    package = pkg_dir / "agentkit"
    package.mkdir()
    (package / "__init__.py").write_text(
        (REPO_ROOT / "src/agentkit/__init__.py").read_text(encoding="utf-8")
        + "\nfrom pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    agent_pkg = package / "agent"
    agent_pkg.mkdir()
    (agent_pkg / "_limits.py").write_text(
        "def resolve_max_input_tokens(model, explicit=None): return explicit\n",
        "utf-8",
    )
    (agent_pkg / "__init__.py").write_text(
        "import fcntl, json, os, time\n"
        "from types import SimpleNamespace\n"
        "class SessionViewError(Exception): pass\n"
        "def prepare_hook_batch(events): return None, events, False\n"
        "def settle_round(*args, **kw):\n"
        "    return SimpleNamespace(saves=True, clears_queue=True, skipped=[], tries=0)\n"
        "class _O:\n"
        "    def __init__(self, *a, **kw): pass\n"
        "HostWorkspace = McpServer = AllowlistTools = LaunchConfig = _O\n"
        "class Session:\n"
        "    def __init__(self, *a, resume_id=None, **kw):\n"
        "        self.session_id = resume_id or f'sid-{os.getpid()}'\n"
        "    def turn(self, prompt):\n"
        f"        trace = {str(trace_path)!r}\n"
        f"        hold_s = float(os.environ.get('TEST_TURN_SLEEP_S', {sleep_s!r}))\n"
        "        marker = os.environ.get('TEST_ENTERED_FILE')\n"
        "        if marker:\n"
        "            open(marker, 'w', encoding='utf-8').write(str(os.getpid()))\n"
        "        t0 = time.monotonic()\n"
        "        with open(trace + '.lock', 'a', encoding='utf-8') as lk:\n"
        "            fcntl.flock(lk, fcntl.LOCK_EX)\n"
        "            open(trace, 'a', encoding='utf-8').write(\n"
        "                json.dumps({'ev': 'start', 'pid': os.getpid(), 't': t0}) + '\\n'\n"
        "            )\n"
        "        time.sleep(hold_s)\n"
        "        t1 = time.monotonic()\n"
        "        with open(trace + '.lock', 'a', encoding='utf-8') as lk:\n"
        "            fcntl.flock(lk, fcntl.LOCK_EX)\n"
        "            open(trace, 'a', encoding='utf-8').write(\n"
        "                json.dumps({'ev': 'end', 'pid': os.getpid(), 't': t1}) + '\\n'\n"
        "            )\n"
        "        usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)\n"
        "        return SimpleNamespace(record=SimpleNamespace(status='ok', reply='ok', usage=usage))\n",
        "utf-8",
    )
    (cfg_home / "agentkit-helper" / "config.toml").write_text(
        f"max_concurrency = {max_concurrency}\n\n"
        "[helper.light]\n"
        'workspace = "empty"\n'
        'launch = { model = "m" }\n\n'
        "[plugin.p]\n"
        'entry = "fake_plug"\n'
        'helper = "light"\n',
        "utf-8",
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "XDG_STATE_HOME": str(state_home),
        "XDG_CONFIG_HOME": str(cfg_home),
        "PYTHONPATH": f"{pkg_dir}{os.pathsep}{SRC_DIR}",
    }
    return state_home / "agentkit-helper", trace_path, env


def test_real_subprocesses_enforce_concurrency_cap_and_log_wait(
    tmp_path: Path,
) -> None:
    state_root, trace_path, env = _setup_subproc_fixture(
        tmp_path, max_concurrency=2, sleep_s=0.35
    )
    roots = [_queue_one(state_root, f"sess-{i}") for i in range(6)]
    procs = [
        subprocess.Popen(
            [sys.executable, "-B", "-m", "agentkit", "helper", "run", str(r)],
            env=env,
        )
        for r in roots
    ]
    for p in procs:
        assert p.wait(timeout=20) == 0

    events = [json.loads(line) for line in trace_path.read_text("utf-8").splitlines()]
    events.sort(key=lambda e: (e["t"], 0 if e["ev"] == "end" else 1))
    active = 0
    peak = 0
    for ev in events:
        active += 1 if ev["ev"] == "start" else -1
        peak = max(peak, active)
    assert peak == 2

    rows = _read_telemetry(state_root)
    assert len(rows) == 6
    assert all(0 <= r["slot"] < 2 and r["max_concurrency"] == 2 for r in rows)
    assert any(r["slot_wait_ms"] > 0 for r in rows)
    assert all(r["duration_ms"] >= 200 for r in rows)
    assert _cli.sweep(state_root) == []


def test_sigkill_of_polling_waiter_leaves_state_and_queue_untouched(
    tmp_path: Path,
) -> None:
    state_root, _trace_path, env = _setup_subproc_fixture(
        tmp_path, max_concurrency=1, sleep_s=0.05
    )
    root = _queue_one(state_root, "s-waiter")
    held = _slots.acquire_slot_blocking(state_root / "slots", 1)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "agentkit", "helper", "run", str(root)],
            env=env,
        )
        time.sleep(0.35)
        assert proc.poll() is None
        os.kill(proc.pid, signal.SIGKILL)
        assert proc.wait(timeout=5) == -signal.SIGKILL
        assert not (root / "state.json").exists()
        assert [p.name for p in (root / "queue").glob("*.json")] == [
            "1.1.aaaaaaaa.json"
        ]
    finally:
        held.release()

    # Subsequent run recovers cleanly with zero prior crash count.
    res = subprocess.run(
        [sys.executable, "-B", "-m", "agentkit", "helper", "run", str(root)],
        env=env,
        check=False,
        timeout=10,
    )
    assert res.returncode == 0
    assert list((root / "queue").glob("*.json")) == []
    assert Root(root).load()["crashes"] == {}


def test_sigkill_of_slot_holder_unblocks_waiter_immediately(tmp_path: Path) -> None:
    state_root, _trace_path, env = _setup_subproc_fixture(
        tmp_path, max_concurrency=1, sleep_s=10.0
    )
    r_hold = _queue_one(state_root, "s-holder")
    r_wait = _queue_one(state_root, "s-next")
    entered = tmp_path / "holder_entered"

    holder_env = {**env, "TEST_ENTERED_FILE": str(entered), "TEST_TURN_SLEEP_S": "10.0"}
    waiter_env = {**env, "TEST_TURN_SLEEP_S": "0.02"}
    p_hold = subprocess.Popen(
        [sys.executable, "-B", "-m", "agentkit", "helper", "run", str(r_hold)],
        env=holder_env,
    )
    deadline = time.monotonic() + 5.0
    while not entered.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert entered.exists()

    p_wait = subprocess.Popen(
        [sys.executable, "-B", "-m", "agentkit", "helper", "run", str(r_wait)],
        env=waiter_env,
    )
    time.sleep(0.2)
    assert p_wait.poll() is None

    os.kill(p_hold.pid, signal.SIGKILL)
    assert p_hold.wait(timeout=5) == -signal.SIGKILL
    assert p_wait.wait(timeout=5) == 0
    assert list((r_wait / "queue").glob("*.json")) == []
    rows = _read_telemetry(state_root)
    assert [r["session"] for r in rows] == ["s-next"]
    assert rows[0]["slot"] == 0
    assert not (tmp_path / "spawn.log").exists()
    assert [p.name for p in (r_hold / "queue").glob("*.json")] == ["1.1.aaaaaaaa.json"]
    assert not (r_hold / "worker.log").exists()

    # Periodic `agentkit helper sweep` recovers the orphaned root left by the SIGKILLed worker.
    sweep_res = subprocess.run(
        [sys.executable, "-B", "-m", "agentkit", "helper", "sweep"],
        env=env,
        check=False,
        timeout=10,
    )
    assert sweep_res.returncode == 0
    assert str(r_hold) in (tmp_path / "spawn.log").read_text("utf-8")
