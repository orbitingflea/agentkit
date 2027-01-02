"""Regression tests for fast Python `agentkit helper sweep` imports and retry_at."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _cli, _config
from agentkit.helper._root import Root

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"

_FORBIDDEN_SWEEP_MODULES = (
    "agentkit.helper._batch",
    "agentkit.helper._slots",
    "agentkit.helper._stateful",
    "agentkit.helper._stateless",
    "agentkit.helper._reply",
    "agentkit._markdown",
    "concurrent.futures",
    "secrets",
    "agentkit.agent",
)

_FORBIDDEN_IDLE_SWEEP_MODULES = (
    *_FORBIDDEN_SWEEP_MODULES,
    "agentkit.helper._workers",
    "agentkit._slots",
    "subprocess",
    "logging",
    "dataclasses",
    "inspect",
    "tempfile",
    "shutil",
    "datetime",
)


def _run_idle_sweep_probe(tree: Any) -> dict[str, Any]:
    probe = """
import json, sys
from agentkit.cli import main

rc = main(["helper", "sweep"])
loaded = sorted(sys.modules)
print(json.dumps({
    "rc": rc,
    "loaded": loaded,
    "agent_mods": [m for m in loaded if m == "agentkit.agent" or m.startswith("agentkit.agent.")],
}))
"""
    env = {
        "HOME": str(tree.home),
        "PATH": os.environ.get("PATH", ""),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "PYTHONPATH": str(_SRC),
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def _run_sweep_probe(tree: Any) -> dict[str, Any]:
    probe = """
import json, sys
from agentkit.cli import main
from agentkit.helper import _cli

spawned = []
_cli.spawn = lambda root, *, extra_env=(): spawned.append(str(root))
rc = main(["helper", "sweep"])
loaded = sorted(sys.modules)
print(json.dumps({
    "rc": rc,
    "spawned": spawned,
    "loaded": loaded,
    "agent_mods": [m for m in loaded if m == "agentkit.agent" or m.startswith("agentkit.agent.")],
}))
"""
    env = {
        "HOME": str(tree.home),
        "PATH": os.environ.get("PATH", ""),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "PYTHONPATH": str(_SRC),
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def _checkpoint_state(retry_at: float) -> dict[str, Any]:
    return {
        "talk": None,
        "mark": {
            "ran_at": 1_000_000.0,
            "committed_line": 12,
            "target": {
                "kind": "file",
                "agent": "codex",
                "session_id": "sid-1",
                "path": "/tmp/nonexistent.jsonl",
            },
            "cursor": {
                "kind": "file",
                "path": "/tmp/nonexistent.jsonl",
                "inode": 1,
                "offset": 128,
            },
        },
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": retry_at,
    }


def test_sweep_skips_worker_and_agent_imports(tree: Any) -> None:
    now = time.time()
    idle = tree.root_for("s-idle", "memory")
    (idle / "queue").mkdir(parents=True)
    tree.write_state(idle, _checkpoint_state(0.0))
    os.utime(idle / "state.json", (now - 60.0, now - 60.0))

    due = tree.root_for("s-due", "memory")
    tree.enqueue("s-due", "memory", tree.event(session_id="s-due"))
    tree.write_state(due, _checkpoint_state(now - 5.0))

    paused = tree.root_for("s-paused", "memory")
    tree.enqueue("s-paused", "memory", tree.event(session_id="s-paused"))
    tree.write_state(paused, _checkpoint_state(now + 30.0))

    result = _run_sweep_probe(tree)
    assert result["rc"] == 0
    assert result["spawned"] == [str(due)]
    loaded = set(result["loaded"])
    assert not result["agent_mods"]
    assert [m for m in _FORBIDDEN_SWEEP_MODULES if m in loaded] == []

    # Archiving an expired root lazily loads `secrets` inside prune(), still skipping worker/agent imports.
    expired = tree.root_for("s-expired", "memory")
    (expired / "queue").mkdir(parents=True)
    tree.write_state(expired, _checkpoint_state(0.0))
    old = now - _config.IDLE_STATE_PRUNE_S - 60.0
    os.utime(expired / "state.json", (old, old))
    (tree.state_root / "active" / ".all-sessions").unlink()

    result_prune = _run_sweep_probe(tree)
    assert result_prune["rc"] == 0
    assert result_prune["spawned"] == [str(due)]
    assert not expired.exists()
    loaded_prune = set(result_prune["loaded"])
    assert not result_prune["agent_mods"]
    assert [
        m for m in _FORBIDDEN_SWEEP_MODULES if m != "secrets" and m in loaded_prune
    ] == []


def test_idle_sweep_skips_workers_slots_and_subprocess_imports(tree: Any) -> None:
    # 1. Empty state folder (first full sweep creating .all-sessions) stays minimal.
    empty_res = _run_idle_sweep_probe(tree)
    assert empty_res["rc"] == 0
    assert not empty_res["agent_mods"]
    empty_loaded = set(empty_res["loaded"])
    assert [m for m in _FORBIDDEN_IDLE_SWEEP_MODULES if m in empty_loaded] == []

    # 2. Idle, paused (future retry_at), and locked roots still skip worker/slot/subprocess imports.
    now = time.time()
    idle = tree.root_for("s-idle", "memory")
    (idle / "queue").mkdir(parents=True)
    tree.write_state(idle, _checkpoint_state(0.0))
    os.utime(idle / "state.json", (now - 60.0, now - 60.0))

    paused = tree.root_for("s-paused", "memory")
    tree.enqueue("s-paused", "memory", tree.event(session_id="s-paused"))
    tree.write_state(paused, _checkpoint_state(now + 30.0))

    locked = tree.root_for("s-locked", "memory")
    tree.enqueue("s-locked", "memory", tree.event(session_id="s-locked"))
    tree.write_state(locked, _checkpoint_state(0.0))

    # Force a full idle sweep visiting s-idle, s-paused, and s-locked, then an indexed idle sweep.
    (tree.state_root / "active" / ".all-sessions").unlink()
    with open(locked / "lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        full_idle_res = _run_idle_sweep_probe(tree)
        indexed_idle_res = _run_idle_sweep_probe(tree)

    for res in (full_idle_res, indexed_idle_res):
        assert res["rc"] == 0
        assert not res["agent_mods"]
        loaded = set(res["loaded"])
        assert [m for m in _FORBIDDEN_IDLE_SWEEP_MODULES if m in loaded] == []

    # 3. Direct empty work() and lazy _cli.subprocess attribute compatibility.
    compat_probe = """
import json, sys
from agentkit.helper import _cli

ok = _cli.work([], {})
before_sub = "subprocess" in sys.modules
before_workers = "agentkit.helper._workers" in sys.modules
sub_mod = _cli.subprocess
after_sub = "subprocess" in sys.modules
print(json.dumps({
    "ok": ok,
    "before_sub": before_sub,
    "before_workers": before_workers,
    "after_sub": after_sub,
    "same_mod": sub_mod is sys.modules["subprocess"],
}))
"""
    env = {
        "HOME": str(tree.home),
        "PATH": os.environ.get("PATH", ""),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "PYTHONPATH": str(_SRC),
    }
    proc = subprocess.run(
        [sys.executable, "-c", compat_probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    compat = json.loads(proc.stdout)
    assert compat == {
        "ok": True,
        "before_sub": False,
        "before_workers": False,
        "after_sub": True,
        "same_mod": True,
    }

    # 4. Non-idle sweep with a due root still imports _workers/_slots and spawns normally.
    due = tree.root_for("s-due", "memory")
    tree.enqueue("s-due", "memory", tree.event(session_id="s-due"))
    tree.write_state(due, _checkpoint_state(now - 5.0))
    with open(locked / "lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        due_res = _run_sweep_probe(tree)
    assert due_res["rc"] == 0
    assert due_res["spawned"] == [str(due)]
    due_loaded = set(due_res["loaded"])
    assert "agentkit.helper._workers" in due_loaded
    assert "agentkit._slots" in due_loaded


def test_sweep_clamps_retry_at_against_per_root_clock(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    first = tree.root_for("a-first", "memory")
    second = tree.root_for("b-second", "memory")
    third = tree.root_for("c-third", "memory")
    tree.enqueue("a-first", "memory", tree.event(session_id="a-first"))
    tree.enqueue("b-second", "memory", tree.event(session_id="b-second"))
    tree.enqueue("c-third", "memory", tree.event(session_id="c-third"))

    spawned: list[Path] = []

    real_retry_at = Root.retry_at

    def retry_at(root: Root) -> float:
        out = real_retry_at(root)
        if root.path == first:
            # Clock advances mid-sweep; b-second records a fresh retry_at valid
            # for per-root time (now[0] + RETRY_S), while c-third exceeds horizon.
            now[0] += 5.0
            tree.write_state(second, _checkpoint_state(now[0] + _config.RETRY_S))
            tree.write_state(third, _checkpoint_state(now[0] + _config.RETRY_S + 10.0))
        return out

    monkeypatch.setattr(Root, "retry_at", retry_at)
    monkeypatch.setattr(
        _cli, "spawn", lambda root, *, extra_env=(): spawned.append(root)
    )

    out = _cli.sweep(tree.state_root)
    assert out == [first, third]
    assert spawned == [first, third]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, 0.0),
        ("{corrupt json", 0.0),
        ("[]", 0.0),
        ("123", 0.0),
        ("null", 0.0),
        (json.dumps({"retry_at": None}), 0.0),
        (json.dumps({"retry_at": "1000010"}), 0.0),
        (json.dumps({"retry_at": True}), 0.0),
        (json.dumps({"retry_at": -5.0}), 0.0),
        (json.dumps({"retry_at": float("nan")}), 0.0),
        (json.dumps({"retry_at": float("inf")}), 0.0),
        (json.dumps({"retry_at": 1_000_000.0 + _config.RETRY_S + 1.0}), 0.0),
        (json.dumps({"retry_at": 1_000_000.0 + _config.RETRY_S}), 1_000_060.0),
        (json.dumps(_checkpoint_state(1_000_030.0)), 1_000_030.0),
    ],
)
def test_root_retry_at_matches_load_across_edge_inputs(
    tree: Any, clock: Any, content: str | None, expected: float
) -> None:
    clock.set(1_000_000.0)
    root = tree.root_for("s-retry", "memory")
    root.mkdir(parents=True)
    r = Root(root)
    if content is not None:
        r.state_path.write_text(content, encoding="utf-8")

    assert r.retry_at() == expected
    assert r.retry_at() == r.load()["retry_at"]


def test_root_retry_at_rejects_symlink_and_fifo_and_sweep_rechecks_lock(
    tree: Any, clock: Any, spawner: Any
) -> None:
    clock.set(5_000_000.0)
    target = tree.tmp / "outside.json"
    target.write_text(json.dumps({"retry_at": clock.now + 30.0}), encoding="utf-8")

    sym_root = tree.root_for("s-sym", "memory")
    tree.enqueue("s-sym", "memory", tree.event(session_id="s-sym"))
    (sym_root / "state.json").symlink_to(target)
    assert Root(sym_root).retry_at() == 0.0

    fifo_root = tree.root_for("s-fifo", "memory")
    tree.enqueue("s-fifo", "memory", tree.event(session_id="s-fifo"))
    os.mkfifo(fifo_root / "state.json")
    assert Root(fifo_root).retry_at() == 0.0

    # Expired locked root must not be archived because prune rechecks under lock.
    locked_expired = tree.root_for("s-locked-exp", "memory")
    (locked_expired / "queue").mkdir(parents=True)
    tree.write_state(locked_expired, {})
    old = clock.now - _config.IDLE_STATE_PRUNE_S - 10.0
    os.utime(locked_expired / "state.json", (old, old))

    with open(locked_expired / "lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        spawned = _cli.sweep(tree.state_root)

    assert spawned == [fifo_root, sym_root]
    assert locked_expired.is_dir() and (locked_expired / "state.json").is_file()
