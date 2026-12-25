"""Regression tests for shared top-level helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agentkit._numbers import finite_number
from agentkit._source_hash import read_regular_file_bytes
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
