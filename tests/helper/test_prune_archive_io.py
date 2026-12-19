"""Tests for PR F5: Root.prune archiving, inode lock check, ENOENT retry, posted eviction, and open_regular."""

from __future__ import annotations

import errno
import fcntl
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _cli, _config, _fs
from agentkit.helper._root import Root
from agentkit.helper._transcript import read_transcript


def _utc_day(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=UTC)
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"


def _open_fd_count() -> int | None:
    proc_fd = Path("/proc/self/fd")
    return len(os.listdir(proc_fd)) if proc_fd.is_dir() else None


def test_prune_archives_idle_root_and_removes_empty_session_parent(
    tree: Any, clock: Any
) -> None:
    clock.set(5_000_000.0)
    now = clock.now
    old_idle = now - _config.IDLE_STATE_PRUNE_S - 10.0
    old_tmp = now - _config.TMP_PRUNE_S - 10.0

    # Session with one helper: session parent should be removed after pruning.
    r_solo = tree.state_root / "sess11" / "light"
    (r_solo / "queue").mkdir(parents=True)
    (r_solo / "queue" / "1.dead").write_text('{"dead":1}', encoding="utf-8")
    (r_solo / "queue" / ".stale.tmp").write_text("tmp", encoding="utf-8")
    (r_solo / ".state.json.1.abcdef.tmp").write_text("tmp", encoding="utf-8")
    (r_solo / "state.json").write_text('{"mark":{"ran_at":10.0}}', encoding="utf-8")
    (r_solo / "worker.log").write_text("worker output\n", encoding="utf-8")
    (r_solo / "lock").write_text("", encoding="utf-8")
    os.utime(r_solo / "queue" / "1.dead", (old_idle, old_idle))
    os.utime(r_solo / "queue" / ".stale.tmp", (old_tmp, old_tmp))
    os.utime(r_solo / ".state.json.1.abcdef.tmp", (old_tmp, old_tmp))
    os.utime(r_solo / "state.json", (old_idle, old_idle))

    # Session with a sibling helper: sibling keeps session parent alive.
    r_sib_idle = tree.state_root / "sess22" / "old_helper"
    r_sib_live = tree.state_root / "sess22" / "live_helper"
    (r_sib_idle / "queue").mkdir(parents=True)
    (r_sib_live / "queue").mkdir(parents=True)
    (r_sib_idle / "state.json").write_text('{"mark":{"ran_at":20.0}}', encoding="utf-8")
    (r_sib_live / "state.json").write_text('{"mark":{"ran_at":30.0}}', encoding="utf-8")
    os.utime(r_sib_idle / "state.json", (old_idle, old_idle))
    os.utime(r_sib_live / "state.json", (now - 60.0, now - 60.0))

    Root(r_solo).prune(now)
    Root(r_sib_idle).prune(now)
    Root(r_sib_live).prune(now)

    day = _utc_day(now)
    arch_solo = tree.state_root / "archive" / day / "sess11" / "light"
    assert not r_solo.exists()
    assert not r_solo.parent.exists()
    assert (arch_solo / "1.dead").read_text("utf-8") == '{"dead":1}'
    assert (arch_solo / "state.json").read_text("utf-8") == '{"mark":{"ran_at":10.0}}'
    assert (arch_solo / "worker.log").read_text("utf-8") == "worker output\n"
    assert not (arch_solo / ".stale.tmp").exists()
    assert not (arch_solo / ".state.json.1.abcdef.tmp").exists()

    arch_sib = tree.state_root / "archive" / day / "sess22" / "old_helper"
    assert not r_sib_idle.exists()
    assert (arch_sib / "state.json").read_text("utf-8") == '{"mark":{"ran_at":20.0}}'
    assert r_sib_live.is_dir() and (r_sib_live / "state.json").is_file()


def test_prune_under_lock_skips_contended_root_and_prunes_stateless_root_by_mtime(
    tree: Any, clock: Any
) -> None:
    clock.set(5_000_000.0)
    now = clock.now
    old_idle = now - _config.IDLE_STATE_PRUNE_S - 10.0
    old_tmp = now - _config.TMP_PRUNE_S - 10.0

    # Contended lock prevents cleaning even stale *.tmp files (D5a).
    r_locked = tree.state_root / "sess_lk" / "light"
    (r_locked / "queue").mkdir(parents=True)
    stale_tmp = r_locked / ".state.json.1.aabbcc.tmp"
    stale_tmp.write_text("in-flight", encoding="utf-8")
    os.utime(stale_tmp, (old_tmp, old_tmp))
    with open(r_locked / "lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        Root(r_locked).prune(now)
    assert stale_tmp.is_file()

    # Stateless root past mtime (even with no lock file yet) is pruned cleanly.
    r_nostate_old = tree.state_root / "sess_nostate_old" / "light"
    (r_nostate_old / "queue").mkdir(parents=True)
    os.utime(r_nostate_old / "queue", (old_idle, old_idle))
    os.utime(r_nostate_old, (old_idle, old_idle))
    Root(r_nostate_old).prune(now)
    assert not r_nostate_old.exists()
    assert not r_nostate_old.parent.exists()
    assert not (tree.state_root / "archive").exists()

    # Stateless root within mtime threshold is kept intact.
    r_nostate_fresh = tree.state_root / "sess_nostate_fresh" / "light"
    (r_nostate_fresh / "queue").mkdir(parents=True)
    os.utime(r_nostate_fresh / "queue", (now - 60.0, now - 60.0))
    os.utime(r_nostate_fresh, (now - 60.0, now - 60.0))
    Root(r_nostate_fresh).prune(now)
    assert r_nostate_fresh.is_dir() and (r_nostate_fresh / "queue").is_dir()


def test_prune_aborts_cleanly_on_enotempty_race_and_sweep_skips_archive_and_slots(
    tree: Any, clock: Any, spawner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock.set(5_000_000.0)
    now = clock.now
    old_idle = now - _config.IDLE_STATE_PRUNE_S - 10.0

    # Simulate a hook writing into queue/ right before os.rmdir(queue/).
    r_race = tree.state_root / "sess_race" / "light"
    (r_race / "queue").mkdir(parents=True)
    (r_race / "state.json").write_text('{"mark":{"ran_at":1.0}}', encoding="utf-8")
    (r_race / "worker.log").write_text("log", encoding="utf-8")
    os.utime(r_race / "state.json", (old_idle, old_idle))

    real_rmdir = os.rmdir
    injected = False

    def rmdir_with_race(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal injected
        if not injected and Path(path) == r_race / "queue":
            injected = True
            (r_race / "queue" / "raced.json").write_text(
                json.dumps(tree.event()), encoding="utf-8"
            )
        real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir_with_race)
    Root(r_race).prune(now)

    assert injected
    assert (r_race / "queue" / "raced.json").is_file()
    assert (r_race / "state.json").is_file()
    assert (r_race / "worker.log").is_file()
    assert (r_race / "lock").is_file()
    assert not (tree.state_root / "archive").exists()

    # sweep() must skip archive/ and slots/ completely.
    arch_fake = tree.state_root / "archive" / "2026-01-01"
    (arch_fake / "queue").mkdir(parents=True)
    (arch_fake / "queue" / "1.json").write_text(
        json.dumps(tree.event()), encoding="utf-8"
    )
    slots_sub = tree.state_root / "slots" / "nested"
    (slots_sub / "queue").mkdir(parents=True)
    (slots_sub / "queue" / "1.json").write_text(
        json.dumps(tree.event()), encoding="utf-8"
    )
    spawned = _cli.sweep(tree.state_root)
    assert arch_fake not in spawned
    assert slots_sub not in spawned
    assert (arch_fake / "queue" / "1.json").is_file()
    assert (slots_sub / "queue" / "1.json").is_file()


def test_lock_post_flock_inode_verification_and_enqueue_enoent_retry(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree.state_root / "sess_ino" / "light"
    root.mkdir(parents=True)
    r = Root(root)

    # Unlinking lock between flock and lstat must make Root.lock() yield False.
    real_flock = fcntl.flock
    unlinked = False

    def flock_then_unlink(fd: int, op: int) -> None:
        nonlocal unlinked
        real_flock(fd, op)
        if not unlinked:
            unlinked = True
            r.lock_path.unlink()

    monkeypatch.setattr(fcntl, "flock", flock_then_unlink)
    with r.lock() as got:
        assert got is False
    assert unlinked

    # Replacing lock with a new inode between flock and lstat must yield False.
    replaced = False

    def flock_then_replace(fd: int, op: int) -> None:
        nonlocal replaced
        real_flock(fd, op)
        if not replaced:
            replaced = True
            r.lock_path.unlink()
            r.lock_path.write_text("new-inode", encoding="utf-8")

    monkeypatch.setattr(fcntl, "flock", flock_then_replace)
    with r.lock() as got:
        assert got is False
    assert replaced
    monkeypatch.setattr(fcntl, "flock", real_flock)

    # Normal lock still succeeds when inode matches.
    with r.lock() as got:
        assert got is True

    # Root.enqueue() retries once on ENOENT (simulating concurrent Root.prune rmdir).
    r_enq = Root(tree.state_root / "sess_enq" / "light")
    real_atomic = _fs.atomic_write_json
    attempts = 0

    def atomic_once_enoent(path: Path, payload: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            os.rmdir(r_enq.queue)
            os.rmdir(r_enq.path)
            raise FileNotFoundError(errno.ENOENT, "pruned", str(path))
        real_atomic(path, payload)

    monkeypatch.setattr("agentkit.helper._root.atomic_write_json", atomic_once_enoent)
    dest = r_enq.enqueue(tree.event(session_id="sess_enq"))
    assert attempts == 2
    assert dest.is_file()
    assert json.loads(dest.read_text("utf-8"))["session_id"] == "sess_enq"


def test_save_evicts_old_posted_entries_past_idle_prune_window(
    tree: Any, clock: Any
) -> None:
    clock.set(5_000_000.0)
    root = tree.root_for("s-posted", "light")
    root.mkdir(parents=True)
    r = Root(root)
    st = r.load()
    st["posted"] = {
        "p:expired": clock.now - _config.IDLE_STATE_PRUNE_S - 1.0,
        "p:boundary": clock.now - _config.IDLE_STATE_PRUNE_S,
        "p:fresh": clock.now - 10.0,
    }
    r.save(st)

    persisted = json.loads(r.state_path.read_text("utf-8"))
    assert "p:expired" not in persisted["posted"]
    assert persisted["posted"]["p:boundary"] == clock.now - _config.IDLE_STATE_PRUNE_S
    assert persisted["posted"]["p:fresh"] == clock.now - 10.0


def test_open_regular_and_unique_o_excl_enforced_across_python_io(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(_fs, "read_regular_bytes")

    before_fds = _open_fd_count()

    # open_regular rejects FIFO, symlink, and directory without blocking or leaking FDs.
    fifo = tree.tmp / "pipe"
    os.mkfifo(fifo)
    target = tree.tmp / "target.txt"
    target.write_text("secret", encoding="utf-8")
    sym = tree.tmp / "link"
    sym.symlink_to(target)
    sub = tree.tmp / "dir"
    sub.mkdir()

    for bad in (fifo, sym, sub):
        with pytest.raises(OSError):
            _fs.open_regular(bad, os.O_RDONLY)

    # read_transcript rejects symlink without leaking FDs.
    tx, err = read_transcript(sym)
    assert tx is None and err is not None and "not a regular file" in err

    # Root.lock(), Root.load(), and Root.scan() reject FIFO/symlink without blocking.
    r_bad = Root(tree.state_root / "sess_bad_io" / "light")
    r_bad.queue.mkdir(parents=True)
    os.mkfifo(r_bad.lock_path)
    with r_bad.lock() as got:
        assert got is False
    r_bad.lock_path.unlink()
    r_bad.lock_path.symlink_to(target)
    with r_bad.lock() as got:
        assert got is False
    r_bad.lock_path.unlink()

    os.mkfifo(r_bad.state_path)
    assert r_bad.load()["mark"] == {}
    r_bad.state_path.unlink()
    r_bad.state_path.symlink_to(target)
    assert r_bad.load()["mark"] == {}
    r_bad.state_path.unlink()

    os.mkfifo(r_bad.queue / "1.json")
    (r_bad.queue / "2.json").symlink_to(target)
    assert r_bad.scan() is None
    assert (r_bad.queue / "1.dead").exists()
    assert (r_bad.queue / "2.dead").is_symlink()

    # _cli.spawn() fallback rejects FIFO and symlink worker.log without blocking or clobbering target.
    popens: list[Any] = []

    def fail_systemd(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("systemd-run")

    monkeypatch.setattr(_cli.subprocess, "run", fail_systemd)
    monkeypatch.setattr(_cli.subprocess, "Popen", lambda *a, **kw: popens.append(a))

    os.mkfifo(r_bad.worker_log)
    _cli.spawn(r_bad.path)
    assert popens == []
    r_bad.worker_log.unlink()

    r_bad.worker_log.symlink_to(target)
    _cli.spawn(r_bad.path)
    assert popens == []
    assert target.read_text("utf-8") == "secret"
    r_bad.worker_log.unlink()

    # atomic_write_json uses unique O_EXCL temp file and ignores a poisoned state.tmp FIFO.
    poison_tmp = r_bad.path / "state.tmp"
    os.mkfifo(poison_tmp)
    _fs.atomic_write_json(r_bad.state_path, {"ok": True})
    assert json.loads(r_bad.state_path.read_text("utf-8")) == {"ok": True}
    assert poison_tmp.exists()

    if before_fds is not None:
        assert _open_fd_count() == before_fds


def test_sweep_rechecks_quiet_roots_for_work_and_expiry(
    tree: Any, clock: Any, spawner: Any
) -> None:
    quiet = tree.root_for("quiet", "light")
    (quiet / "queue").mkdir(parents=True)
    tree.write_state(quiet, {})
    state = quiet / "state.json"
    os.utime(state, (clock.now, clock.now))
    stale = quiet / ".state.tmp"
    stale.touch()
    os.utime(stale, (clock.now, clock.now))

    assert _cli.sweep(tree.state_root) == []
    assert stale.exists()
    assert not (quiet / "lock").exists()
    clock.advance(_config.TMP_PRUNE_S + 1)
    assert _cli.sweep(tree.state_root) == []
    assert not stale.exists()
    assert state.exists()

    event = tree.enqueue("quiet", "light", tree.event())
    assert _cli.sweep(tree.state_root) == [quiet]
    assert event.exists()
    event.unlink()
    clock.advance(_config.IDLE_STATE_PRUNE_S)
    assert _cli.sweep(tree.state_root) == []
    assert not quiet.exists()


def test_sweep_skips_locks_on_clean_roots_and_ignores_workspace(
    tree: Any, clock: Any, spawner: Any
) -> None:
    recent = tree.root_for("recent", "light")
    (recent / "queue").mkdir(parents=True)
    tree.write_state(recent, {})
    state = recent / "state.json"
    os.utime(state, (clock.now, clock.now))
    paused = tree.root_for("paused", "light")
    tree.enqueue("paused", "light", tree.event())
    tree.write_state(paused, {"retry_at": clock.now + 30})
    workspace = tree.state_root / "empty" / "nested"
    (workspace / "queue").mkdir(parents=True)
    (workspace / "queue" / "1.json").write_text("{}")

    assert _cli.sweep(tree.state_root) == []
    assert not (recent / "lock").exists()
    assert not (paused / "lock").exists()
    clock.advance(30)
    assert _cli.sweep(tree.state_root) == [paused]


def test_sweep_skips_symlinked_queue(tree: Any, clock: Any, spawner: Any) -> None:
    root = tree.root_for("linked", "light")
    root.mkdir(parents=True)
    outside = tree.tmp / "other"
    outside.mkdir()
    (root / "queue").symlink_to(outside)
    (outside / "1.json").write_text("{}")
    stale = outside / "external.tmp"
    stale.touch()
    os.utime(stale, (0, 0))

    assert _cli.sweep(tree.state_root) == []
    Root(root).prune(clock.now)
    assert stale.exists()
