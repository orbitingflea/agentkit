"""Subprocess concurrency cap and SIGKILL recovery tests for agentkit-helper."""

from __future__ import annotations

import concurrent.futures
import errno
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _cli, _slots, _workers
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


def _start(env: dict[str, str], *args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-B", "-m", "agentkit", "helper", *args], env=env
    )


def _queued(root: Path) -> list[str]:
    return [p.name for p in (root / "queue").glob("*.json")]


def _peak_turns(trace_path: Path) -> int:
    events = [json.loads(line) for line in trace_path.read_text("utf-8").splitlines()]
    events.sort(key=lambda e: (e["t"], 0 if e["ev"] == "end" else 1))
    active = peak = 0
    for ev in events:
        active += 1 if ev["ev"] == "start" else -1
        peak = max(peak, active)
    return peak


def test_sweep_drains_a_burst_with_no_more_workers_than_max_concurrency(
    tree: Any,
) -> None:
    state_root, trace_path, env = _setup_subproc_fixture(
        tree.tmp, max_concurrency=2, sleep_s=0.1
    )
    pids = tree.tmp / "pids"
    (tree.tmp / "bin" / "systemd-run").write_text(
        '#!/bin/sh\nwhile [ "$1" != -- ]; do shift; done\nshift\n'
        f'"$@" &\necho $! >> {shlex.quote(str(pids))}\n',
        "utf-8",
    )
    roots = [_queue_one(state_root, f"sess-{i}") for i in range(12)]

    assert _start(env, "sweep").wait(timeout=20) == 0
    deadline = time.monotonic() + 20.0
    while any(map(_queued, roots)) and time.monotonic() < deadline:
        time.sleep(0.02)

    assert [root for root in roots if _queued(root)] == []
    assert len(pids.read_text("utf-8").split()) == 2
    assert _peak_turns(trace_path) == 2


def test_surplus_workers_exit_at_once_and_leave_their_events_queued(
    tree: Any,
) -> None:
    state_root, trace_path, env = _setup_subproc_fixture(
        tree.tmp, max_concurrency=2, sleep_s=3.0
    )
    roots = [_queue_one(state_root, f"sess-{i}") for i in range(6)]
    procs = [_start(env, "run", str(root)) for root in roots]
    deadline = time.monotonic() + 20.0
    while (
        sum(p.poll() is None for p in procs) > 2 or not trace_path.exists()
    ) and time.monotonic() < deadline:
        time.sleep(0.02)
    left = [root for root, p in zip(roots, procs, strict=True) if p.poll() is not None]
    assert len(left) == 4
    assert all(_queued(root) and not (root / "state.json").exists() for root in left)

    for p in procs:
        assert p.wait(timeout=20) == 0
    assert [root for root in roots if _queued(root)] == left
    assert _peak_turns(trace_path) == 2

    fast = {**env, "TEST_TURN_SLEEP_S": "0.01"}
    assert _start(fast, "run", *map(str, left)).wait(timeout=20) == 0
    assert [root for root in roots if _queued(root)] == []
    rows = tree.read_telemetry(state_root)
    assert len(rows) == 6
    assert all(0 <= r["slot"] < 2 and r["max_concurrency"] == 2 for r in rows)


def test_worker_continues_with_the_next_root_after_an_error(
    tree: Any, monkeypatch: Any
) -> None:
    roots = [_queue_one(tree.state_root, f"sess-{i}") for i in range(3)]
    done: list[Path] = []

    def run(root: Path, _conf: Any, _until: float) -> None:
        if root == roots[0]:
            raise RuntimeError("boom")
        done.append(root)

    monkeypatch.setattr(_cli, "run", run)
    assert _cli.work(roots, {"max_concurrency": 1}) is False
    assert done == roots[1:]
    assert _cli.work(roots[1:], {"max_concurrency": 1}) is True


def test_a_busy_root_leaves_its_worker_to_other_roots(
    tree: Any, monkeypatch: Any
) -> None:
    roots = [_queue_one(tree.state_root, f"sess-{i}") for i in range(3)]
    monkeypatch.setattr(_cli, "WORKER_S", 0.3, raising=False)
    batches: list[Path] = []

    def batch(root: Path, _conf: Any) -> bool:
        # A new event arrives during each batch.
        batches.append(root)
        time.sleep(0.02)
        if len(batches) > 100:
            raise AssertionError("the worker never leaves the busy root")
        return True

    monkeypatch.setattr(_cli, "batch", batch)
    assert _cli.work(roots, {"max_concurrency": 1}) is True
    assert batches.count(roots[0]) > 1
    assert batches[-2:] == roots[1:]
    assert all(map(_queued, roots))


def test_sweep_waits_for_a_worker_slot(tree: Any, monkeypatch: Any) -> None:
    root = _queue_one(tree.state_root, "sess-waits")
    spawned: list[Path] = []
    monkeypatch.setattr(_cli, "spawn", lambda *roots, **_kw: spawned.extend(roots))
    held = _workers.take_worker(tree.state_root, 1)
    assert held is not None
    assert _cli.sweep(tree.state_root, cap=1) == []
    timer = threading.Timer(0.3, held.release)
    timer.start()
    assert _cli.sweep(tree.state_root, cap=1, wait_s=10) == [root]
    timer.join()
    assert spawned == [root]


def test_a_claimed_worker_slot_is_not_given_out_twice(tree: Any) -> None:
    state_root = tree.state_root
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        claims = pool.map(lambda _: _workers.claim_workers(state_root, 4, 2), range(40))
        assert sum(claims) == 4

    # A worker takes a claimed slot. The slot is free when the worker ends.
    lease = _workers.take_worker(state_root, 4)
    assert lease is not None
    assert _workers.claim_workers(state_root, 4, 4) == 0
    lease.release()
    assert _workers.claim_workers(state_root, 4, 4) == 1

    # A claim ends by itself when no worker starts.
    for slot in (state_root / "workers").iterdir():
        old = time.time() - _workers.CLAIM_S - 1
        os.utime(slot, (old, old))
    assert _workers.claim_workers(state_root, 4, 9) == 4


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


def test_sigkill_of_worker_frees_its_slot_and_sweep_recovers_its_root(
    tree: Any,
) -> None:
    tmp_path = tree.tmp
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

    assert _start(waiter_env, "run", str(r_wait)).wait(timeout=10) == 0
    assert _queued(r_wait) == ["1.1.aaaaaaaa.json"]

    os.kill(p_hold.pid, signal.SIGKILL)
    assert p_hold.wait(timeout=5) == -signal.SIGKILL
    assert _start(waiter_env, "run", str(r_wait)).wait(timeout=10) == 0
    assert _queued(r_wait) == []
    rows = tree.read_telemetry(state_root)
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


def test_take_worker_prefers_claimed_slot_when_earlier_slot_frees(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tree.state_root
    held0 = _workers.take_worker(state_root, 2)
    assert held0 is not None and held0.slot == 0
    assert _workers.claim_workers(state_root, 2, 1) == 1

    held0.release()
    lease = _workers.take_worker(state_root, 2)
    try:
        assert lease is not None and lease.slot == 1
        assert _workers.claim_workers(state_root, 2, 1) == 1
    finally:
        if lease is not None:
            lease.release()

    workers_dir = state_root / "workers"
    os.chmod(workers_dir, 0o755)
    now = time.time()
    os.utime(workers_dir / "slot-0.lock", (now - 20.0, now - 20.0))
    os.utime(workers_dir / "slot-1.lock", (now, now))
    oldest = _workers.take_worker(state_root, 2)
    try:
        assert oldest is not None and oldest.slot == 0
        assert (os.stat(workers_dir).st_mode & 0o777) == 0o700
    finally:
        if oldest is not None:
            oldest.release()

    os.utime(workers_dir / "slot-0.lock", (now - 10.0, now - 10.0))
    os.utime(workers_dir / "slot-1.lock", (now, now))
    real_open = _workers.open_private_file
    cleared_first = False

    def race_clear_slot0(path: Path, *, create: bool = True) -> int:
        nonlocal cleared_first
        if not cleared_first and path.name == "slot-0.lock":
            cleared_first = True
            os.utime(path, (0, 0))
        return real_open(path, create=create)

    monkeypatch.setattr(_workers, "open_private_file", race_clear_slot0)
    raced = _workers.take_worker(state_root, 2)
    try:
        assert raced is not None and raced.slot == 1
    finally:
        if raced is not None:
            raced.release()
    monkeypatch.setattr(_workers, "open_private_file", real_open)

    huge_cap_state = tree.tmp / "huge-cap" / "agentkit-helper"
    huge = _workers.take_worker(huge_cap_state, 10**9)
    try:
        assert huge is not None and huge.slot == 0
    finally:
        if huge is not None:
            huge.release()


def test_claim_workers_skips_corrupt_slot_and_rejects_symlink_dir(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tree.state_root
    workers_dir = state_root / "workers"
    workers_dir.mkdir(parents=True)
    bad_slot0 = workers_dir / "slot-0.lock"
    bad_slot0.mkdir()
    os.utime(bad_slot0, (0, 0))

    assert _workers.claim_workers(state_root, 2, 1) == 1
    assert (workers_dir / "slot-1.lock").is_file()

    (workers_dir / "slot-1.lock").unlink()
    (workers_dir / "slot-1.lock").mkdir()
    with pytest.raises(OSError):
        _workers.claim_workers(state_root, 2, 1)

    outside = tree.tmp / "outside-workers"
    outside.mkdir()
    linked_state = tree.tmp / "linked-state"
    linked_state.mkdir()
    (linked_state / "workers").symlink_to(outside)
    with pytest.raises(NotADirectoryError):
        _workers.claim_workers(linked_state, 2, 1)
    assert list(outside.iterdir()) == []

    missing_state = tree.tmp / "missing-claim" / "agentkit-helper"
    claimed = _workers.claim_slots(missing_state, 2, 1)
    assert len(claimed) == 1
    slot_num, mtime_ns = claimed[0]
    vanished = missing_state / "workers" / f"slot-{slot_num}.lock"
    vanished.unlink()
    assert _workers.release_claim(missing_state, slot_num, mtime_ns) is False
    assert not vanished.exists()

    enospc_state = tree.tmp / "enospc-state" / "agentkit-helper"
    real_claim = _workers._claim
    attempts = 0

    def fail_on_second(path: Path) -> int | None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return real_claim(path)
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(_workers, "_claim", fail_on_second)
    with pytest.raises(OSError) as exc_info:
        _workers.claim_slots(enospc_state, 10**9, 2)
    assert exc_info.value.errno == errno.ENOSPC
    assert attempts == 2
    monkeypatch.setattr(_workers, "_claim", real_claim)
    assert _workers.claim_workers(enospc_state, 1, 1) == 1

    eacces_state = tree.tmp / "eacces-state" / "agentkit-helper"
    (eacces_state / "workers").mkdir(parents=True)
    locked_slot0 = eacces_state / "workers" / "slot-0.lock"
    locked_slot0.write_bytes(b"")
    os.utime(locked_slot0, (0, 0))

    def fail_slot0_eacces(path: Path) -> int | None:
        if path == locked_slot0:
            raise PermissionError(errno.EACCES, "permission denied", str(path))
        return real_claim(path)

    monkeypatch.setattr(_workers, "_claim", fail_slot0_eacces)
    assert _workers.claim_workers(eacces_state, 2, 1) == 1
    assert (eacces_state / "workers" / "slot-1.lock").is_file()
    monkeypatch.setattr(_workers, "_claim", real_claim)

    vanish_state = tree.tmp / "vanish-claim" / "agentkit-helper"
    (vanish_state / "workers").mkdir(parents=True)
    vanish_slot = vanish_state / "workers" / "slot-0.lock"
    vanish_slot.write_bytes(b"")
    os.utime(vanish_slot, (0, 0))
    real_open = _workers.open_private_file

    def unlink_before_open(path: Path, *, create: bool = True) -> int:
        if path == vanish_slot:
            path.unlink(missing_ok=True)
        return real_open(path, create=create)

    monkeypatch.setattr(_workers, "open_private_file", unlink_before_open)
    assert len(_workers.claim_slots(vanish_state, 1, 1)) == 1
    monkeypatch.setattr(_workers, "open_private_file", real_open)


def test_spawn_fallback_tries_next_root_log_and_releases_claim_on_total_failure(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tree.state_root
    r_bad = _queue_one(state_root, "a-bad")
    r_good = _queue_one(state_root, "b-good")
    secret = tree.tmp / "secret.txt"
    secret.write_text("keep", encoding="utf-8")
    (r_bad / "worker.log").symlink_to(secret)

    popens: list[list[str]] = []

    def fail_systemd(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("systemd-run")

    monkeypatch.setattr(_cli.subprocess, "run", fail_systemd)
    monkeypatch.setattr(
        _cli.subprocess, "Popen", lambda cmd, **_kw: popens.append(list(cmd))
    )

    started = _cli.sweep(state_root, cap=1)
    assert started == [r_bad, r_good]
    assert len(popens) == 1
    assert (r_good / "worker.log").is_file()
    assert secret.read_text(encoding="utf-8") == "keep"

    popens.clear()
    solo_state = tree.tmp / "solo-state" / "agentkit-helper"
    r_only_bad = _queue_one(solo_state, "only-bad")
    (r_only_bad / "worker.log").symlink_to(secret)
    assert _cli.sweep(solo_state, cap=1) == []
    assert popens == []
    assert _workers.claim_workers(solo_state, 1, 1) == 1
    assert secret.read_text(encoding="utf-8") == "keep"

    race_state = tree.tmp / "race-state" / "agentkit-helper"
    r1 = _queue_one(race_state, "race-1")
    r2 = _queue_one(race_state, "race-2")
    held_fds: list[int] = []

    def spawn_race(*roots: Path, **_kw: Any) -> bool:
        if len(held_fds) == 0:
            fd = _slots.open_private_file(race_state / "workers" / "slot-1.lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.utime(fd, (0, 0))
            held_fds.append(fd)
            return True
        return False

    monkeypatch.setattr(_cli, "spawn", spawn_race)
    try:
        assert _cli.sweep(race_state, cap=2) == [r1]
        assert _workers.claim_workers(race_state, 2, 1) == 1
    finally:
        for fd in held_fds:
            os.close(fd)
    assert r2.is_dir()


def test_sweep_caps_worker_command_line_size(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tree.state_root
    roots = [_queue_one(state_root, f"cap-{i:02d}") for i in range(10)]
    per_root_bytes = len(os.fsencode(roots[0])) + 1
    monkeypatch.setattr(_cli, "_MAX_WORKER_ARG_BYTES", per_root_bytes * 2)

    shares: list[tuple[Path, ...]] = []
    monkeypatch.setattr(_cli, "spawn", lambda *r, **_kw: (shares.append(r), True)[1])

    import random

    offsets = iter([0, 3, 6, 8])
    seen_args: list[int] = []
    monkeypatch.setattr(
        random,
        "randrange",
        lambda stop: (seen_args.append(stop), next(offsets))[1],
    )
    seen_across_sweeps: set[Path] = set()
    for _ in range(4):
        shares.clear()
        for slot in (state_root / "workers").glob("slot-*.lock"):
            os.utime(slot, (0, 0))
        started = _cli.sweep(state_root, cap=2)
        assert len(shares) == 2
        assert all(len(share) == 2 for share in shares)
        assert len(started) == 4
        assert set(started) == {root for share in shares for root in share}
        assert started == [root for root in roots if root in set(started)]
        seen_across_sweeps.update(started)
    assert seen_args == [10, 10, 10, 10]
    assert seen_across_sweeps == set(roots)

    monkeypatch.setattr(_cli, "_MAX_WORKER_ARG_BYTES", 1)
    shares.clear()
    single_state = tree.tmp / "single-cap" / "agentkit-helper"
    r_big = _queue_one(single_state, "big")
    assert _cli.sweep(single_state, cap=1) == [r_big]
    assert shares == [(r_big,)]


def test_work_acquires_slot_per_state_directory(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_a = tree.tmp / "state-a" / "agentkit-helper"
    state_b = tree.tmp / "state-b" / "agentkit-helper"
    root_a = _queue_one(state_a, "sess-a")
    root_b = _queue_one(state_b, "sess-b")

    ran: list[Path] = []
    monkeypatch.setattr(_cli, "run", lambda root, _conf, _until: ran.append(root))

    held_b = _workers.take_worker(state_b, 1)
    assert held_b is not None
    try:
        assert _cli.work([root_a, root_b], {"max_concurrency": 1}) is True
        assert ran == [root_a]
    finally:
        held_b.release()

    ran.clear()
    assert _cli.work([root_b, Path("/")], {"max_concurrency": 1}) is False
    assert ran == [root_b]
    assert _cli.work([], {"max_concurrency": 1}) is True
