from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from agentkit.agent import (
    CallRecord,
    CallResult,
    ConfigError,
    HostWorkspace,
    RunnerResult,
    TokenUsage,
)

MakeRecord = Callable[..., CallRecord]


def test_token_usage_accepts_none_and_zero() -> None:
    usage = TokenUsage(0, None, 3)
    assert usage.input_tokens == 0 and usage.cache_read_tokens is None


@pytest.mark.parametrize("bad", [-1, 2**63, True, 1.5, "3"])
def test_token_usage_rejects_bad_counts(bad: Any) -> None:
    with pytest.raises(ConfigError, match="output_tokens"):
        TokenUsage(output_tokens=bad)


def test_ok_and_error_records(make_record: MakeRecord) -> None:
    assert make_record().ok
    failed = make_record(status="error", error_kind="timed_out", error_message="slow")
    assert not failed.ok and failed.error_kind == "timed_out"


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "ok", "error_kind": "timed_out"},
        {"status": "error", "error_kind": None},
        {"status": "error", "error_kind": "exploded"},
        {"status": "maybe"},
        {"workspace_kind": "container"},
        {"tools_kind": "narrow"},
        {"written": datetime(2026, 1, 1)},
        {"written": "2026-01-01T00:00:00Z"},
        {"call_id": ""},
        {"call_id": "a\0b"},
        {"model": "bad\ud800"},
        {"source": None},
        {"native_session_id": ""},
        {"tags": {"k": 1}},
        {"tags": {"": "v"}},
        {"tags": [("k", "v")]},
        {"duration_ms": -1},
        {"duration_ms": None},
        {"home_isolated": 1},
        {"usage": None},
        {"prompt": b"bytes"},
        {"transcript": "text"},
        {"error_message": None},
        {"peak_memory_mb": -1},
        {"peak_memory_mb": True},
        {"peak_memory_mb": 1.5},
        {"peak_memory_mb": 2**63},
    ],
)
def test_record_rejects_invalid_fields(
    make_record: MakeRecord, overrides: dict[str, Any]
) -> None:
    with pytest.raises(ConfigError):
        make_record(**overrides)


def test_tags_are_frozen_copies(make_record: MakeRecord) -> None:
    tags = {"run": "r1", "empty": ""}
    record = make_record(tags=tags)
    tags["run"] = "changed"
    assert isinstance(record.tags, MappingProxyType)
    assert record.tags == {"run": "r1", "empty": ""}
    frozen: Any = record.tags
    with pytest.raises(TypeError):
        frozen["run"] = "x"


def test_record_accepts_host_and_session_invalid(make_record: MakeRecord) -> None:
    record = make_record(
        workspace_kind="host",
        home_isolated=False,
        status="error",
        error_kind="session_invalid",
        error_message="not found",
    )
    assert record.workspace_kind == "host" and record.error_kind == "session_invalid"


def test_host_workspace_validates_and_normalizes(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    ws = HostWorkspace(link)
    assert ws.cwd == Path(os.path.realpath(target))
    assert ws.writable is True and ws.memory_limit_mb == 0
    ro = HostWorkspace(target, writable=False, memory_limit_mb=64)
    assert not ro.writable and ro.memory_limit_mb == 64

    file_path = tmp_path / "file.txt"
    file_path.write_text("x")
    broken = tmp_path / "broken"
    broken.symlink_to(tmp_path / "missing")
    bad: Any = str(target)
    cases: list[dict[str, Any]] = [
        {"cwd": tmp_path / "missing"},
        {"cwd": tmp_path / "missing" / ".." / "real"},
        {"cwd": broken},
        {"cwd": file_path},
        {"cwd": bad},
        {"cwd": Path("a\0b")},
        {"cwd": Path("~no_such_user_agentkit_test")},
        {"cwd": target, "writable": 1},
        {"cwd": target, "memory_limit_mb": -1},
        {"cwd": target, "memory_limit_mb": 1},
        {"cwd": target, "memory_limit_mb": 15},
        {"cwd": target, "memory_limit_mb": True},
    ]
    for kwargs in cases:
        with pytest.raises(ConfigError):
            HostWorkspace(**kwargs)


def test_peak_memory_mb_validation_and_call_result_default(
    make_record: MakeRecord,
) -> None:
    rec = make_record(peak_memory_mb=0)
    assert rec.peak_memory_mb == 0
    assert CallResult(rec).peak_memory_mb == 0
    rec_hi = make_record(peak_memory_mb=512)
    assert CallResult(rec_hi).peak_memory_mb == 512
    assert CallResult(make_record()).peak_memory_mb is None
    assert RunnerResult(reply="ok", peak_memory_mb=64).peak_memory_mb == 64
    for bad in (-1, True, 1.5, "4", 2**63):
        bad_val: Any = bad
        with pytest.raises(ConfigError, match="peak_memory_mb"):
            RunnerResult(reply="ok", peak_memory_mb=bad_val)
