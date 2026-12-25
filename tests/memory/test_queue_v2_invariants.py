"""Invariants for simplified Area 3 drain, slots, foreground bypass, AST checks, and systemd."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from agentkit._slots import acquire_slot_blocking
from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    OrganizerResult,
    Pool,
    StoreLayout,
    extract_session,
    init_v3_pool,
    nudge_organizer,
)
from agentkit.memory._bookmarks import target_key
from agentkit.memory._drain import _drain_transcript
from tests.memory.test_queue_v2_core import _cfg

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
        f"from pathlib import Path; from agentkit._slots import acquire_slot_blocking; "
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
