"""Regression tests for shared top-level helpers."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from agentkit._numbers import finite_number
from agentkit._source_hash import read_regular_bytes, read_regular_file_bytes
from agentkit.chat._names_ledger import Ledger
from agentkit.chat._names_model import Limits
from agentkit.memory._locks import finite_nonneg_float
from agentkit.memory._quota import _read_quota_entry


def test_finite_number_handles_overflow_across_callers(tmp_path: Path) -> None:
    huge = 10**400
    assert finite_number(huge) is None
    assert finite_nonneg_float(huge) == 0.0

    ledger_path = tmp_path / "names.json"
    ledger_path.write_text(
        json.dumps({"v": 2, "global_retry_at": huge, "slots": {"c1": [10.0, huge]}}),
        encoding="utf-8",
    )
    loaded = Ledger(tmp_path).load(0.0, Limits())
    assert loaded.global_retry_at == float("-inf") and loaded.slots == {"c1": [10.0]}

    quota_path = tmp_path / "quota.json"
    quota_path.write_text(
        json.dumps({"not_before": huge, "attempts": 2}), encoding="utf-8"
    )
    assert _read_quota_entry(quota_path) == (None, 2)


def test_read_regular_file_bytes_on_directory_closes_fd(tmp_path: Path) -> None:
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        assert read_regular_file_bytes(tmp_path) is None
    assert len(os.listdir("/proc/self/fd")) == before


def test_read_regular_bytes_sizes_short_reads_and_hazards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    small = tmp_path / "small.bin"
    small.write_bytes(b"hello world")
    large = tmp_path / "large.bin"
    large_data = (b"abcdefgh" * 20_000) + b"end"
    large.write_bytes(large_data)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "link.bin"
    link.symlink_to(small)

    before_fds = len(os.listdir("/proc/self/fd"))
    assert read_regular_bytes(empty) == b""
    assert read_regular_bytes(str(empty)) == b""
    assert read_regular_bytes(small) == b"hello world"
    assert read_regular_bytes(str(small)) == b"hello world"
    assert read_regular_bytes(large) == large_data
    assert read_regular_bytes(str(large)) == large_data
    assert read_regular_bytes(tmp_path) is None
    assert read_regular_bytes(fifo) is None
    with pytest.raises(OSError) as exc_info:
        read_regular_bytes(link)
    assert exc_info.value.errno == errno.ELOOP
    assert len(os.listdir("/proc/self/fd")) == before_fds

    # Verify large regular files read in one st_size-sized read plus EOF probe.
    real_read = os.read
    read_calls: list[int] = []

    def counting_read(fd: int, n: int) -> bytes:
        read_calls.append(n)
        return real_read(fd, n)

    monkeypatch.setattr(os, "read", counting_read)
    assert read_regular_bytes(large) == large_data
    assert len(read_calls) == 2 and read_calls[0] == len(large_data)

    # Verify short os.read returns loop until EOF without truncating.
    monkeypatch.setattr(os, "read", lambda fd, n: real_read(fd, min(n, 13)))
    assert read_regular_bytes(small) == b"hello world"
    assert read_regular_bytes(large) == large_data
    assert len(os.listdir("/proc/self/fd")) == before_fds

    # Verify read failure still closes the descriptor.
    def fail_read(_fd: int, _n: int) -> bytes:
        raise OSError(errno.EIO, "simulated read error")

    monkeypatch.setattr(os, "read", fail_read)
    with pytest.raises(OSError) as io_exc:
        read_regular_bytes(small)
    assert io_exc.value.errno == errno.EIO
    assert len(os.listdir("/proc/self/fd")) == before_fds
