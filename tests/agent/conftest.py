from __future__ import annotations

import functools
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from agentkit.agent import CallRecord, TokenUsage


@functools.cache
def _bwrap_works() -> bool:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return False
    probe = [bwrap, "--ro-bind", "/", "/", "--unshare-pid", "true"]
    return subprocess.run(probe, capture_output=True, check=False).returncode == 0


@pytest.fixture(autouse=True)
def _clear_launch_hook_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_DIR", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_CACHE_DIR", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_CACHE_MAX_BYTES", raising=False)
    monkeypatch.delenv("T3CODE_BASE_DIR", raising=False)
    monkeypatch.delenv("T3CODE_HOME", raising=False)


@pytest.fixture
def require_bwrap() -> None:
    if not _bwrap_works():
        pytest.skip("bwrap is not usable")


def _record(**overrides: Any) -> CallRecord:
    fields: dict[str, Any] = {
        "call_id": "call-1",
        "written": datetime(2026, 12, 1, 12, 0, 0, 123456, tzinfo=UTC),
        "duration_ms": 1500,
        "source": "agentkit-review",
        "tags": {"run": "r1"},
        "runner": "claude",
        "model": "opus",
        "effort": "high",
        "workspace_kind": "sandbox",
        "tools_kind": "full",
        "status": "ok",
        "error_kind": None,
        "error_message": "",
        "usage": TokenUsage(10, 20, 30, 40, 50),
        "home_isolated": True,
        "native_session_id": "sess-1",
        "prompt": "hello",
        "reply": "world",
        "transcript": b'{"type":"result"}\n',
    }
    fields.update(overrides)
    return CallRecord(**fields)


@pytest.fixture
def make_record() -> Callable[..., CallRecord]:
    return _record
