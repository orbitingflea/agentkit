"""Invariants for simplified Area 3 drain, slots, foreground bypass, AST checks, and systemd."""

from __future__ import annotations

import ast
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    drain_all,
    extract_session,
    init_v3_pool,
    nudge_organizer,
)
from agentkit.memory._bookmarks import target_key
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._slots import acquire_slot_blocking

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src" / "agentkit" / "memory"
_OK = OrganizerResult(reply="[]")


def _seed(root: Path) -> Path:
    init_v3_pool(root, Pool.SYNCED)
    return root


def _tr(tmp_path: Path, name: str, text: str = "Durable memory note.") -> Path:
    p = tmp_path / f"{name}.jsonl"
    p.write_text(
        json.dumps({"role": "user", "ts": "2026-12-13T10:00:00Z", "content": text})
        + "\n",
        encoding="utf-8",
    )
    return p.resolve()


def _cfg(
    synced: Path, state: Path, *, idle: float = 0.0, max_concurrency: int = 0
) -> HostConfig:
    prof = SeatProfile("ext", "fake", "m", "low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=prof,
            idle_fallback_seconds=idle,
            max_concurrency=max_concurrency,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def test_m6_queue_modules_never_use_blocking_flock_or_sleep() -> None:
    """M6: Drain/spawn/bookmark modules never call blocking flock or time.sleep."""
    for fname in ("_bookmarks.py", "_spawn.py", "_drain.py"):
        tree = ast.parse((_SRC_DIR / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
            if attr == "flock":
                src = ast.unparse(node)
                assert (
                    "LOCK_NB" in src or "LOCK_UN" in src
                ), f"{fname}: blocking flock: {src}"
            if attr == "sleep":
                raise AssertionError(f"{fname} must not call time.sleep")


def test_concurrency_slots_and_foreground_bypass(tmp_path: Path) -> None:
    """Background drainer waits on global slot cap while foreground extract bypasses slots."""
    synced = _seed(tmp_path / "synced")
    state = tmp_path / "state"
    t1 = _tr(tmp_path, "t1", "Fact one for slot test.")
    t2 = _tr(tmp_path, "t2", "Fact two for foreground bypass.")
    cfg = _cfg(synced, state, max_concurrency=1)

    nudge_organizer(
        synced,
        session="s-slot",
        targets=[FileSessionTarget.from_input(t1)],
        state_dir=state,
        spawn=False,
        now=10.0,
    )
    key = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(t1))
    lease = acquire_slot_blocking(state / "slots", cap=1, poll_interval=0.01)
    bg_out: list[Any] = []
    bg_seen: list[str] = []

    def bg_worker() -> None:
        bg_out.append(
            _drain_transcript(
                key,
                state_dir=state,
                config=cfg,
                runner_override={"fake": lambda r: (bg_seen.append(r.prompt), _OK)[1]},
                slot_poll_interval=0.01,
                now_fn=lambda: 10.0,
            )
        )

    th = threading.Thread(target=bg_worker)
    th.start()
    try:
        # Foreground extract_session on a different transcript bypasses global slots immediately!
        fg = extract_session(
            synced,
            None,
            targets=[FileSessionTarget.from_input(t2)],
            session="s-fg",
            config=cfg,
            state_dir=state,
            runner_override={"fake": lambda _r: _OK},
            auto_commit=False,
        )
        assert fg.status == "noop" and fg.windows_processed == 1
        assert bg_out == []
    finally:
        lease.release()
    th.join(timeout=5.0)
    assert len(bg_out) == 1 and bg_out[0].status == "noop"
    assert len(bg_seen) == 1 and "Fact one for slot test." in bg_seen[0]


def test_sigkill_of_slot_holder_releases_slot_via_kernel(tmp_path: Path) -> None:
    slots_dir = tmp_path / "slots"
    code = (
        f"import sys, time; sys.path.insert(0, {str(_SRC_DIR.parents[1])!r}); "
        f"from pathlib import Path; from agentkit.memory._slots import acquire_slot_blocking; "
        f"lease = acquire_slot_blocking(Path({str(slots_dir)!r}), cap=1, poll_interval=0.01); "
        f"print('HELD', flush=True); time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "HELD"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
    lease = acquire_slot_blocking(slots_dir, cap=1, poll_interval=0.01)
    try:
        assert lease.slot == 0
    finally:
        lease.release()


def test_drain_all_sweep_and_portable_systemd_units(tmp_path: Path) -> None:
    synced = _seed(tmp_path / "synced")
    state = tmp_path / "state"
    tr2 = _tr(tmp_path, "live")
    nudge_organizer(
        synced,
        session="s-rec",
        targets=[FileSessionTarget.from_input(tr2)],
        state_dir=state,
        spawn=False,
        now=500.0,
    )
    summary = drain_all(state, spawn=False, now=500.0)
    assert (
        target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr2))
        in summary["spawned"]
    )

    svc = (_REPO_ROOT / "systemd" / "agentkit-memory-drain.service").read_text(
        encoding="utf-8"
    )
    tmr = (_REPO_ROOT / "systemd" / "agentkit-memory-drain.timer").read_text(
        encoding="utf-8"
    )
    assert "agentkit memory drain --all" in svc
    assert "/home/" not in svc and "/Users/" not in svc
    assert "Unit=agentkit-memory-drain.service" in tmr
