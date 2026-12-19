"""Unit tests for agentkit.helper._slots primitives and crash-safe JSONL logging."""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import math
import os
import stat
import threading
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _config, _slots

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_max_concurrency_validation(caplog: pytest.LogCaptureFixture) -> None:
    assert _config.max_concurrency({}) == _config.DEFAULT_MAX_CONCURRENCY == 4
    assert _config.max_concurrency({"max_concurrency": 0}) == 0
    assert _config.max_concurrency({"max_concurrency": 1}) == 1
    assert _config.max_concurrency({"max_concurrency": 12}) == 12

    for bad in (True, False, -1, -99, "4", 2.5, [2], {"n": 2}):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _config.max_concurrency({"max_concurrency": bad}) == 4
        assert any("invalid max_concurrency" in r.getMessage() for r in caplog.records)


def test_config_example_toml_documents_max_concurrency() -> None:
    conf = tomllib.loads((REPO_ROOT / "examples/helper.toml").read_text("utf-8"))
    assert conf["max_concurrency"] == 4


def test_acquire_unlimited_skips_dir_creation(tmp_path: Path) -> None:
    slots_dir = tmp_path / "slots"
    for cap in (0, -3):
        lease = _slots.acquire_slot_blocking(slots_dir, cap)
        assert lease.slot == -1
        assert lease.cap == 0
        assert lease.wait_ms == 0
        assert lease._fd is None
        lease.release()
        lease.release()
    assert not slots_dir.exists()


def test_acquire_enforces_modes_across_umasks_and_idempotent_release(
    tmp_path: Path,
) -> None:
    slots_dir = tmp_path / "slots_wide"
    old_umask = os.umask(0o000)
    try:
        lease = _slots.acquire_slot_blocking(slots_dir, 2)
    finally:
        os.umask(old_umask)
    try:
        assert lease.slot == 0
        assert lease.cap == 2
        assert stat.S_IMODE(os.lstat(slots_dir).st_mode) == 0o700
        slot_file = slots_dir / "slot-0.lock"
        assert slot_file.is_file()
        assert slot_file.stat().st_size == 0
        assert (slot_file.stat().st_mode & 0o777) == 0o600
    finally:
        lease.release()
        lease.release()
    assert (slots_dir / "slot-0.lock").exists()

    # Restrictive umask (0o400) must not make newly created slot files unreadable.
    slots_dir_narrow = tmp_path / "slots_narrow"
    old_umask = os.umask(0o400)
    try:
        lease1 = _slots.acquire_slot_blocking(slots_dir_narrow, 1)
    finally:
        os.umask(old_umask)
    try:
        assert stat.S_IMODE(os.lstat(slots_dir_narrow).st_mode) == 0o700
        assert (
            stat.S_IMODE(os.stat(slots_dir_narrow / "slot-0.lock").st_mode) & 0o600
        ) == 0o600
    finally:
        lease1.release()

    lease2 = _slots.acquire_slot_blocking(slots_dir_narrow, 1)
    assert lease2.slot == 0
    lease2.release()


def test_acquire_rejects_symlinks_non_dirs_and_fifos(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_slots"
    sym_dir.symlink_to(real_dir)
    sym_lease = _slots.acquire_slot_blocking(sym_dir, 1)
    assert sym_lease.slot == -1 and sym_lease._fd is None
    assert sym_lease.error is not None and "symlink" in sym_lease.error

    file_path = tmp_path / "not_a_dir"
    file_path.write_text("x", encoding="utf-8")
    file_lease = _slots.acquire_slot_blocking(file_path, 1)
    assert file_lease.slot == -1 and file_lease._fd is None
    assert file_lease.error is not None and "not a directory" in file_lease.error

    slots_sym = tmp_path / "slots_sym_file"
    slots_sym.mkdir(mode=0o700)
    target = tmp_path / "target.lock"
    target.write_text("", encoding="utf-8")
    (slots_sym / "slot-0.lock").symlink_to(target)
    sym_file_lease = _slots.acquire_slot_blocking(slots_sym, 1)
    assert sym_file_lease.slot == -1 and sym_file_lease._fd is None
    assert sym_file_lease.error is not None

    slots_fifo = tmp_path / "slots_fifo"
    slots_fifo.mkdir(mode=0o700)
    os.mkfifo(slots_fifo / "slot-0.lock")
    t0 = time.monotonic()
    fifo_lease = _slots.acquire_slot_blocking(slots_fifo, 1)
    assert time.monotonic() - t0 < 0.2
    assert fifo_lease.slot == -1 and fifo_lease._fd is None
    assert fifo_lease.error is not None and "regular file" in fifo_lease.error


def test_acquire_clamps_poll_interval_and_polls_until_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slots_dir = tmp_path / "slots"
    active_held = [_slots.acquire_slot_blocking(slots_dir, 1)]
    sleeps: list[float] = []
    real_sleep = time.sleep

    def _spy_sleep(sec: float) -> None:
        sleeps.append(sec)
        real_sleep(0.005)
        if len(sleeps) >= 2:
            active_held[0].release()

    monkeypatch.setattr(_slots.time, "sleep", _spy_sleep)
    try:
        lease = _slots.acquire_slot_blocking(slots_dir, 1, poll_interval=0.0)
        try:
            assert lease.slot == 0
            assert len(sleeps) >= 2
            # Clamped interval is 0.01s * uniform(0.8, 1.2) -> [0.008, 0.012].
            assert all(0.008 <= s <= 0.012 for s in sleeps)
        finally:
            lease.release()
    finally:
        active_held[0].release()

    # Non-finite poll_interval also clamps to 0.01s.
    active_held[0] = _slots.acquire_slot_blocking(slots_dir, 1)
    sleeps.clear()
    try:
        lease2 = _slots.acquire_slot_blocking(slots_dir, 1, poll_interval=math.nan)
        try:
            assert all(0.008 <= s <= 0.012 for s in sleeps)
        finally:
            lease2.release()
    finally:
        active_held[0].release()


def test_append_concurrency_log_heals_truncated_tails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000.0)
    log_path = tmp_path / "concurrency-2023-11-14.jsonl"

    # Case 1: valid row + short partial tail.
    log_path.write_bytes(b'{"a": 1}\n{"truncated": ')
    assert _slots.append_concurrency_log(tmp_path, {"a": 2}) is True
    rows = [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]
    assert rows == [{"a": 1}, {"a": 2}]

    # Case 2: valid row + partial tail larger than _HEAL_CHUNK_BYTES (4096 B).
    log_path.write_bytes(b'{"a": 1}\n' + b"x" * 9000)
    assert _slots.append_concurrency_log(tmp_path, {"a": 3}) is True
    rows = [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]
    assert rows == [{"a": 1}, {"a": 3}]

    # Case 3: only a partial line with no newline at all.
    log_path.write_bytes(b'{"no_newline": true')
    assert _slots.append_concurrency_log(tmp_path, {"a": 4}) is True
    rows = [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]
    assert rows == [{"a": 4}]


def test_append_concurrency_log_rolls_back_on_short_write_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000.0)
    assert _slots.append_concurrency_log(tmp_path, {"ok": 1}) is True
    log_path = tmp_path / "concurrency-2023-11-14.jsonl"
    before = log_path.read_bytes()

    real_write = os.write
    calls = [0]

    def _partial_then_zero(fd: int, buf: Any) -> int:
        calls[0] += 1
        if calls[0] == 1:
            return real_write(fd, bytes(buf)[:5])
        return 0

    monkeypatch.setattr(_slots.os, "write", _partial_then_zero)
    assert _slots.append_concurrency_log(tmp_path, {"ok": 2}) is False
    assert log_path.read_bytes() == before

    calls[0] = 0

    def _partial_then_enospc(fd: int, buf: Any) -> int:
        calls[0] += 1
        if calls[0] == 1:
            return real_write(fd, bytes(buf)[:4])
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(_slots.os, "write", _partial_then_enospc)
    assert _slots.append_concurrency_log(tmp_path, {"ok": 3}) is False
    assert log_path.read_bytes() == before


def test_append_concurrency_log_timeout_and_special_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000.0)
    shard_name = "concurrency-2023-11-14.jsonl"
    lock_path = tmp_path / ".concurrency.jsonl.lock"
    with open(lock_path, "a", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t0 = time.monotonic()
        ok = _slots.append_concurrency_log(tmp_path, {"x": 1}, lock_timeout_s=0.05)
        elapsed = time.monotonic() - t0
        fcntl.flock(lk, fcntl.LOCK_UN | fcntl.LOCK_NB)
    assert ok is False
    assert 0.04 <= elapsed < 0.5
    assert list(tmp_path.glob("concurrency*.jsonl")) == []

    # Symlink log path rejected safely.
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    victim = tmp_path / "victim.jsonl"
    victim.write_text("keep\n", encoding="utf-8")
    (sym_root / shard_name).symlink_to(victim)
    assert _slots.append_concurrency_log(sym_root, {"x": 2}) is False
    assert victim.read_text("utf-8") == "keep\n"

    # FIFO log path fails safely without blocking.
    fifo_root = tmp_path / "fifo_root"
    fifo_root.mkdir()
    os.mkfifo(fifo_root / shard_name)
    t0 = time.monotonic()
    assert _slots.append_concurrency_log(fifo_root, {"x": 3}) is False
    assert time.monotonic() - t0 < 0.2


def test_append_concurrency_log_concurrent_writers_preserve_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000.0)
    n_threads = 6
    per_thread = 15
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for seq in range(per_thread):
                ok = _slots.append_concurrency_log(
                    tmp_path, {"tid": tid, "seq": seq, "pad": "x" * 200}
                )
                assert ok is True
        except (AssertionError, OSError, ValueError) as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
    raw = (tmp_path / "concurrency-2023-11-14.jsonl").read_text("utf-8")
    assert raw.endswith("\n")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == n_threads * per_thread
    assert {(r["tid"], r["seq"]) for r in rows} == {
        (t, s) for t in range(n_threads) for s in range(per_thread)
    }


def test_append_concurrency_log_shards_daily_utc_and_seals_prior_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t_before = datetime(2026, 12, 7, 23, 59, 59, tzinfo=UTC).timestamp()
    t_after = datetime(2026, 12, 8, 0, 0, 0, tzinfo=UTC).timestamp()
    t_tz_test = datetime(2026, 12, 8, 1, 0, 0, tzinfo=UTC).timestamp()
    clock = [t_before]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    assert _slots.append_concurrency_log(tmp_path, {"seq": 1, "ts": t_before}) is True
    day1 = tmp_path / "concurrency-2026-12-07.jsonl"
    day2 = tmp_path / "concurrency-2026-12-08.jsonl"
    assert day1.is_file()
    assert not day2.exists()
    assert not (tmp_path / "concurrency.jsonl").exists()
    assert (tmp_path / ".concurrency.jsonl.lock").is_file()
    day1_before = day1.read_bytes()

    # Crossing UTC midnight seals day1 even when rec["ts"] predates midnight.
    clock[0] = t_after
    assert _slots.append_concurrency_log(tmp_path, {"seq": 2, "ts": t_before}) is True
    assert day1.read_bytes() == day1_before
    assert day2.is_file()
    assert not (tmp_path / "concurrency.jsonl").exists()

    # Non-UTC local timezone (2026-12-08T01:00:00Z is Dec 7 in PST) still shards by UTC.
    clock[0] = t_tz_test
    prev_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "America/Los_Angeles"
        if hasattr(time, "tzset"):
            time.tzset()
        assert _slots.append_concurrency_log(tmp_path, {"seq": 3}) is True
    finally:
        if prev_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = prev_tz
        if hasattr(time, "tzset"):
            time.tzset()

    assert [json.loads(line) for line in day1.read_text("utf-8").splitlines()] == [
        {"seq": 1, "ts": t_before}
    ]
    assert [json.loads(line) for line in day2.read_text("utf-8").splitlines()] == [
        {"seq": 2, "ts": t_before},
        {"seq": 3},
    ]

    # Non-finite / out-of-range clock values fail safely without raising.
    for bad_ts in (math.nan, math.inf, 1e20):
        clock[0] = bad_ts
        assert _slots.append_concurrency_log(tmp_path, {"seq": 4}) is False


def test_open_session_failure_and_setup_delay_excluded_from_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from agentkit.helper import Plugin, _agent, _cli

    state_root = tmp_path / "state" / "agentkit-helper"
    mod = ModuleType("fake_setup_timing")
    mod.PLUGIN = Plugin(  # type: ignore[attr-defined]
        lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()
    )
    monkeypatch.setitem(sys.modules, "fake_setup_timing", mod)
    conf = {
        "max_concurrency": 1,
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": "fake_setup_timing", "helper": "light"}},
    }

    def _queue(sid: str) -> Path:
        root = state_root / sid.encode().hex() / "light"
        (root / "queue").mkdir(parents=True, exist_ok=True)
        ev = {
            "session_id": sid,
            "event": "Stop",
            "cwd": str(tmp_path),
            "launch": "interactive-cli",
            "transcript_path": "",
        }
        (root / "queue" / "1.1.aaaaaaaa.json").write_text(json.dumps(ev), "utf-8")
        return root

    # 1. open_session failure must not record a turn row.
    def _fail_open(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("session setup failed")

    monkeypatch.setattr(_agent, "open_session", _fail_open)
    assert _cli.batch(_queue("s-setup-fail"), conf, slot_poll_interval=0.01) is False
    assert list(state_root.glob("concurrency*.jsonl")) == []

    # 2. open_session setup delay must not be counted in duration_ms.
    class _FakeSession:
        session_id = None

        def turn(self, _prompt: str) -> object:
            time.sleep(0.05)
            return SimpleNamespace(
                record=SimpleNamespace(
                    status="ok",
                    reply="ok",
                    session_id="sid-1",
                    usage=SimpleNamespace(context_tokens=0, cache_read_tokens=0),
                )
            )

    def _slow_open(*_args: object, **_kwargs: object) -> _FakeSession:
        time.sleep(0.25)
        return _FakeSession()

    monkeypatch.setattr(_agent, "open_session", _slow_open)
    assert _cli.batch(_queue("s-setup-slow"), conf, slot_poll_interval=0.01) is True
    assert not (state_root / "concurrency.jsonl").exists()
    rows = [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert 30 <= rows[0]["duration_ms"] < 180
