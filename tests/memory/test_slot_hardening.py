"""Tests for crash-safe JSONL appending, concurrency slots, and nonblocking regular-file readers."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from agentkit.memory import AgentKitMemoryError, Pool, ValidationError
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._slots import acquire_slot_blocking
from agentkit.memory._store import load_item


def test_append_jsonl_heals_trailing_partial_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    log_path.write_bytes(b'{"a":1}\n{"partial":')
    _append_jsonl(tmp_path, "events.jsonl", {"b": 2})
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": 2}]

    only_partial = tmp_path / "only_partial.jsonl"
    only_partial.write_bytes(b'{"broken_first_line"')
    _append_jsonl(tmp_path, "only_partial.jsonl", {"c": 3})
    assert [
        json.loads(line)
        for line in only_partial.read_text(encoding="utf-8").splitlines()
    ] == [{"c": 3}]


def test_append_jsonl_rolls_back_on_partial_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "events.jsonl"
    _append_jsonl(tmp_path, "events.jsonl", {"n": 0})
    baseline = log_path.read_bytes()
    real_write = os.write
    calls = 0

    def failing_write(fd: int, buf: bytes | memoryview) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(fd, bytes(buf[:4]))
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(os, "write", failing_write)
    with pytest.raises(OSError) as exc_info:
        _append_jsonl(tmp_path, "events.jsonl", {"n": 2})
    assert exc_info.value.errno == errno.ENOSPC
    monkeypatch.setattr(os, "write", real_write)
    assert log_path.read_bytes() == baseline


def test_fifo_and_symlink_rejected_nonblockingly(tmp_path: Path) -> None:
    fifo_log = tmp_path / "fifo.jsonl"
    os.mkfifo(fifo_log)
    with pytest.raises(AgentKitMemoryError, match="regular file"):
        _append_jsonl(tmp_path, "fifo.jsonl", {"x": 1})

    fifo_item = tmp_path / "s-03k9ma10001.md"
    os.mkfifo(fifo_item)
    assert read_regular_bytes(fifo_item) is None
    with pytest.raises(ValidationError, match="regular file"):
        load_item(fifo_item, pool=Pool.SYNCED)


def test_concurrency_slot_acquisition_and_release(tmp_path: Path) -> None:
    slots = tmp_path / "slots"
    lease0 = acquire_slot_blocking(slots, cap=2, poll_interval=0.01)
    lease1 = acquire_slot_blocking(slots, cap=2, poll_interval=0.01)
    try:
        assert {lease0.slot, lease1.slot} == {0, 1}
    finally:
        lease0.release()
        lease1.release()
    exempt = acquire_slot_blocking(slots, cap=0)
    assert exempt.slot == -1
    exempt.release()
