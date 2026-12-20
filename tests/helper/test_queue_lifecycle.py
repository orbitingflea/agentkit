"""Minimal runtime lifecycle tests (M1-M3): admission, TTL, sweep/pruning, watermarks."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any

from agentkit.helper import Plugin, _cli, _config
from agentkit.helper._root import Root

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_m1_admit_once_no_batch_due_drop_and_hook_wakes_retained_queue(
    tree: Any, fake_agent: Any, clock: Any, spawner: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    seen: list[list[str]] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (seen.append([e["id"] for e in c.events]), "go")[1],
            lambda c, r: (),
        )
    )
    conf = tree.conf({"p": mod}, when=[{"events": ["Stop"], "every_s": 300}])
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)

    # Already-admitted files in queue run even if mark.ran_at is recent (no batch due()).
    root = tree.root_for("sess-m", "light")
    (root / "queue").mkdir(parents=True)
    Root(root).save(
        {
            "talk": None,
            "mark": {"ran_at": clock.now - 5.0},
            "posted": {},
            "delivered": [],
            "crashes": {},
            "first_fail": {},
            "retry_at": 0.0,
        },
    )
    tree.enqueue(
        "sess-m",
        "light",
        tree.event(session_id="sess-m", id="e1"),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)
    assert seen == [["e1"]]

    # Non-due PostTool hook still spawns a worker when retained queue is past retry_at.
    tree.enqueue(
        "sess-m",
        "light",
        tree.event(session_id="sess-m", id="retained"),
        name="2.1.bbbbbbbb.json",
    )
    _cli.hook(tree.event(session_id="sess-m", event="PostTool", id="non-due"), conf)
    assert spawner.roots == [root]


def test_m2_per_file_ttl_expires_old_keeps_fresh_and_healthy_sibling_commits(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    fake_agent.add_turn(raise_exc=RuntimeError("transient outage"))
    fake_agent.add_turn(raise_exc=RuntimeError("transient outage"))
    fake_agent.add_turn("ok", next_sid="sid-1", context_tokens=10)

    seen_ids: list[list[str]] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (seen_ids.append([e["id"] for e in c.events]), "go")[1],
            lambda c, r: (),
        )
    )
    conf = tree.conf({"p": mod})
    root = tree.root_for("s-m2", "light")
    tree.enqueue(
        "s-m2",
        "light",
        tree.event(session_id="sess-m", id="old"),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)
    assert tree.queue_files(root) == ["1.1.aaaaaaaa.json"]

    # Near TTL expiry, a fresh event arrives; on the next failure only old expires, fresh stays.
    clock.advance(_config.BATCH_TTL_S + 1.0)
    tree.enqueue(
        "s-m2",
        "light",
        tree.event(session_id="sess-m", id="fresh"),
        name="2.1.bbbbbbbb.json",
    )
    _cli.run(root, conf)
    assert tree.dead_files(root) == ["1.1.aaaaaaaa.dead"]
    assert tree.queue_files(root) == ["2.1.bbbbbbbb.json"]
    st = Root(root).load()
    assert list(st["first_fail"]) == ["2.1.bbbbbbbb.json"]

    # Once outage ends and backoff clears, fresh event commits cleanly.
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert seen_ids[-1] == ["fresh"]
    assert tree.queue_files(root) == []

    # Broken sibling import + healthy sibling returning None -> retries broken up to MAX_TRIES, then commits.
    healthy = plugin.register(Plugin(lambda c: "pre", lambda c: None, lambda c, r: ()))
    conf_mix = tree.conf({"broken": "no_such_plugin_zzz", "ok": healthy})
    tree.enqueue(
        "s-m2",
        "light",
        tree.event(session_id="sess-m", id="skip"),
        name="3.1.cccccccc.json",
    )
    for attempt in range(_config.MAX_TRIES):
        _cli.run(root, conf_mix)
        if attempt < _config.MAX_TRIES - 1:
            assert tree.queue_files(root) == ["3.1.cccccccc.json"]
            clock.advance(_config.RETRY_S + 1.0)
    assert tree.queue_files(root) == []
    assert Root(root).load()["retry_at"] == 0.0


def test_m2_sweep_nonblocking_pruning_and_systemd_units(
    tree: Any, clock: Any, spawner: Any
) -> None:
    clock.set(2_000_000.0)
    r_due = tree.state_root / "11" / "light"
    r_backoff = tree.state_root / "22" / "light"
    r_locked = tree.state_root / "33" / "light"
    r_active = tree.state_root / "35" / "light"
    r_idle = tree.state_root / "44" / "light"
    for r in (r_due, r_backoff, r_locked, r_active, r_idle):
        (r / "queue").mkdir(parents=True)

    ev_json = json.dumps(tree.event(session_id="sess-m"))
    (r_due / "queue" / "1.json").write_text(ev_json, encoding="utf-8")
    (r_backoff / "queue" / "1.json").write_text(ev_json, encoding="utf-8")
    Root(r_backoff).save(
        {
            "talk": None,
            "mark": {},
            "posted": {},
            "delivered": [],
            "crashes": {},
            "first_fail": {},
            "retry_at": clock.now + 30.0,
        },
    )
    (r_locked / "queue" / "1.json").write_text(ev_json, encoding="utf-8")

    # Active root prunes stale .dead/.tmp while keeping fresh .dead and staying active.
    act_old_dead = r_active / "queue" / "old.dead"
    act_new_dead = r_active / "queue" / "new.dead"
    act_old_tmp = r_active / "queue" / ".old.json.tmp"
    act_state = r_active / "state.json"
    for path in (act_old_dead, act_new_dead, act_old_tmp, act_state):
        path.write_text("x", encoding="utf-8")
    os.utime(
        act_old_dead,
        (clock.now - _config.DEAD_PRUNE_S - 10, clock.now - _config.DEAD_PRUNE_S - 10),
    )
    os.utime(act_new_dead, (clock.now - 60, clock.now - 60))
    os.utime(
        act_old_tmp,
        (clock.now - _config.TMP_PRUNE_S - 10, clock.now - _config.TMP_PRUNE_S - 10),
    )
    os.utime(act_state, (clock.now - 60, clock.now - 60))

    # Idle root cleans stale *.tmp, archives *.dead + state.json + worker.log, and rmdirs.
    idle_dead = r_idle / "queue" / "archived.dead"
    old_tmp = r_idle / "queue" / ".old.json.tmp"
    old_root_tmp = r_idle / "state.tmp"
    idle_state = r_idle / "state.json"
    idle_log = r_idle / "worker.log"
    idle_lock = r_idle / "lock"
    for path in (
        idle_dead,
        old_tmp,
        old_root_tmp,
        idle_state,
        idle_log,
        idle_lock,
    ):
        path.write_text("x", encoding="utf-8")

    os.utime(
        idle_dead,
        (clock.now - _config.DEAD_PRUNE_S - 10, clock.now - _config.DEAD_PRUNE_S - 10),
    )
    os.utime(
        old_tmp,
        (clock.now - _config.TMP_PRUNE_S - 10, clock.now - _config.TMP_PRUNE_S - 10),
    )
    os.utime(
        old_root_tmp,
        (clock.now - _config.TMP_PRUNE_S - 10, clock.now - _config.TMP_PRUNE_S - 10),
    )
    os.utime(
        idle_state,
        (
            clock.now - _config.IDLE_STATE_PRUNE_S - 10,
            clock.now - _config.IDLE_STATE_PRUNE_S - 10,
        ),
    )

    with open(r_locked / "lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _cli.entrypoint(["sweep"]) == 0

    assert spawner.roots == [r_due]
    assert not act_old_dead.exists() and act_new_dead.exists()
    assert not act_old_tmp.exists() and r_active.is_dir()
    assert not r_idle.exists() and not r_idle.parent.exists()
    arch_dir = tree.state_root / "archive" / "1970-01-24" / "44" / "light"
    assert (arch_dir / "archived.dead").is_file()
    assert (arch_dir / "state.json").is_file()
    assert (arch_dir / "worker.log").is_file()

    # Verify systemd unit templates and README stay portable and document timer + setsid limits.
    svc = (REPO_ROOT / "systemd" / "agentkit-helper-sweep.service").read_text("utf-8")
    tmr = (REPO_ROOT / "systemd" / "agentkit-helper-sweep.timer").read_text("utf-8")
    readme = (REPO_ROOT / "docs/helper.md").read_text("utf-8")
    assert "agentkit helper sweep" in svc and "/home/" not in svc
    assert "%h/.local/bin/agentkit-helper" not in svc
    assert "[Timer]" in tmr and "OnUnitActiveSec=" in tmr
    assert "agentkit-helper-sweep.timer" in readme and "cron" in readme
    assert "setsid" in readme and "cgroup" in readme
    assert "sweeps orphaned roots" not in readme
    assert 1000 <= len(readme) <= 3500


def test_m3_complete_lines_committed_watermark_rotation_crash_and_inode_reset(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    seen: list[tuple[int, int, int]] = []
    emit_prompt = [True]

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        seen.append(
            (
                ctx.cursor.total_lines,
                ctx.cursor.last_seen_line,
                ctx.cursor.committed_line,
            )
        )
        return "go" if emit_prompt[0] else None

    mod = plugin.register(Plugin(lambda c: "pre", _prompt, lambda c, r: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    root = tree.root_for("s-m3", "light")
    tx = tree.tmp / "tx.jsonl"

    def run_once(n: int) -> dict[str, Any]:
        tree.enqueue(
            "s-m3",
            "light",
            tree.event(session_id="sess-m", transcript_path=str(tx)),
            name=f"{n}.1.aaaaaaa{n}.json",
        )
        _cli.run(root, conf)
        st = tree.read_state(root)
        assert st is not None
        return st

    # Partial 3rd line (no trailing \n) is NOT counted.
    tx.write_text("{}\n{}\n{partial", encoding="utf-8")
    st1 = run_once(1)
    assert seen[-1] == (2, 0, 0)
    assert st1["mark"]["line"] == 2
    assert st1["mark"]["cursor"]["byte_offset"] == len("{}\n{}\n")

    # Complete line 3 + line 4; skip turn (prompt=None) advances committed_line but keeps mark["line"].
    tx.write_text("{}\n{}\n{}\n{}\n", encoding="utf-8")
    emit_prompt[0] = False
    st2 = run_once(2)
    assert seen[-1] == (4, 2, 2)
    assert st2["mark"]["line"] == 2
    assert st2["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # Talk idle rotation resets last_seen_line to 0 but preserves committed_line=4.
    emit_prompt[0] = True
    clock.advance(_config.IDLE_S + 10.0)
    tx.write_text("{}\n" * 6, encoding="utf-8")
    st3 = run_once(3)
    assert seen[-1] == (6, 0, 4)
    assert st3["mark"]["line"] == 6
    assert st3["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # File replacement (new inode, MORE lines) resets both last_seen_line and committed_line.
    tx_new = tree.tmp / "tx.new"
    tx_new.write_text('{"n":1}\n' * 10, encoding="utf-8")
    os.replace(tx_new, tx)
    run_once(4)
    assert seen[-1] == (10, 0, 0)

    # Prior crash drops talk and resets last_seen_line=0 while preserving committed_line=10.
    st_pre = tree.read_state(root)
    assert st_pre is not None
    st_pre["crashes"] = {"5.1.aaaaaaa5.json": 1}
    tree.write_state(root, st_pre)
    run_once(5)
    assert seen[-1] == (10, 0, 10)
