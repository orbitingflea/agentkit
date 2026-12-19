"""Unit tests for open_session() wiring (run in CI without agentkit installed)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _agent, _config


def test_open_session_passes_store_prompt_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeHostWorkspace:
        def __init__(self, cwd: Path, writable: bool) -> None:
            self.cwd = cwd
            self.writable = writable

    class FakeMcpServer:
        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            self.command = command
            self.env = env

    class FakeAllowlistTools:
        def __init__(self, servers: dict[str, Any], tools: Any, readonly: bool) -> None:
            self.servers = servers
            self.tools = tools
            self.readonly = readonly

    class FakeLaunchConfig:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class FakeSession:
        def __init__(
            self,
            lc: Any,
            w: Any,
            allow: Any,
            *,
            resume_id: Any = None,
            source: str = "",
            store_prompt: bool = True,
            prior_context_tokens: int = 0,
            lane: str | None = None,
        ) -> None:
            captured.clear()
            captured.update(
                lc=lc,
                w=w,
                allow=allow,
                resume_id=resume_id,
                source=source,
                store_prompt=store_prompt,
                prior_context_tokens=prior_context_tokens,
                lane=lane,
            )

    run_captured: dict[str, Any] = {}

    def fake_run(prompt: str, **kw: Any) -> dict[str, Any]:
        run_captured.clear()
        run_captured["prompt"] = prompt
        run_captured.update(kw)
        return run_captured

    fake_aa: Any = types.ModuleType("agentkit")
    fake_aa.HostWorkspace = FakeHostWorkspace
    fake_aa.McpServer = FakeMcpServer
    fake_aa.AllowlistTools = FakeAllowlistTools
    fake_aa.LaunchConfig = FakeLaunchConfig
    fake_aa.Session = FakeSession
    fake_aa.run = fake_run
    monkeypatch.setitem(sys.modules, "agentkit", fake_aa)

    helper = {"workspace": "empty", "launch": {"model": "test-model"}}
    session = _agent.open_session(helper, {}, tmp_path, [], "prev-sid")

    assert isinstance(session, FakeSession)
    assert captured["resume_id"] == "prev-sid"
    assert captured["source"] == "agentkit-helper"
    assert captured["store_prompt"] is False
    assert captured["prior_context_tokens"] == 0
    assert captured["lane"] == "short"
    assert captured["allow"].readonly is False

    # Explicit launch.lane is preserved instead of being overwritten with "short".
    _agent.open_session(
        {"workspace": "empty", "launch": {"model": "test-model", "lane": "long"}},
        {},
        tmp_path,
        [],
        None,
    )
    assert captured["lc"].kw["lane"] == "long"
    assert captured.pop("lane") is None

    _agent.open_session(
        helper, {}, tmp_path, [], "prev-sid", prior_context_tokens=42_000
    )
    assert captured["prior_context_tokens"] == 42_000
    assert captured["lane"] == "short"

    # Fresh session (old=None) never forwards prior_context_tokens > 0.
    _agent.open_session(helper, {}, tmp_path, [], None, prior_context_tokens=42_000)
    assert captured["prior_context_tokens"] == 0

    _agent.run_once(helper, {}, tmp_path, [], "hello", system_prompt="sys rules")
    assert run_captured["prompt"] == "hello"
    assert run_captured["source"] == "agentkit-helper"
    assert run_captured["store_prompt"] is False
    assert run_captured["system_prompt"] == "sys rules"
    assert "lane" not in run_captured
    assert run_captured["tools"].readonly is False

    _agent.open_session(
        {"workspace": "transcript", "launch": {"model": "test-model"}},
        {},
        tmp_path,
        [],
        None,
    )
    allow_tr: Any = captured["allow"]
    assert allow_tr.readonly is True

    _agent.open_session(
        {
            "workspace": "transcript",
            "read_files": False,
            "launch": {"model": "test-model"},
        },
        {},
        tmp_path,
        [],
        None,
    )
    allow_no_rf: Any = captured["allow"]
    assert allow_no_rf.readonly is False


def test_allow_read_files_and_sanitize_prompt() -> None:
    assert _config.allow_read_files({"workspace": "empty"}) is False
    assert _config.allow_read_files({"workspace": "empty", "read_files": True}) is False
    assert _config.allow_read_files({"workspace": "transcript"}) is True
    assert (
        _config.allow_read_files({"workspace": "transcript", "read_files": True})
        is True
    )
    assert (
        _config.allow_read_files({"workspace": "transcript", "read_files": False})
        is False
    )
    for bad in ("true", 1, 0, None, []):
        assert (
            _config.allow_read_files({"workspace": "transcript", "read_files": bad})
            is False
        )

    assert (
        _agent.sanitize_prompt("ok \x00 \ud800 \udfff café")
        == "ok \ufffd \ufffd \ufffd café"
    )
    assert _agent.sanitize_prompt("plain text\nline 2") == "plain text\nline 2"


def test_open_session_and_run_once_report_incompatible_agentkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Obj:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    class LegacySession:
        def __init__(
            self,
            lc: Any,
            w: Any,
            allow: Any,
            *,
            resume_id: Any = None,
            source: str = "",
        ) -> None:
            pass

    class MidSession:
        def __init__(
            self,
            lc: Any,
            w: Any,
            allow: Any,
            *,
            resume_id: Any = None,
            source: str = "",
            store_prompt: bool = True,
            lane: str | None = None,
        ) -> None:
            pass

    class NoLaneSession:
        def __init__(
            self,
            lc: Any,
            w: Any,
            allow: Any,
            *,
            resume_id: Any = None,
            source: str = "",
            store_prompt: bool = True,
            prior_context_tokens: int = 0,
        ) -> None:
            pass

    def legacy_run(
        prompt: str,
        *,
        config: Any,
        workspace: Any,
        tools: Any,
        source: str = "",
    ) -> Any:
        return None

    fake_aa: Any = types.ModuleType("agentkit")
    fake_aa.HostWorkspace = _Obj
    fake_aa.McpServer = _Obj
    fake_aa.AllowlistTools = _Obj
    fake_aa.LaunchConfig = _Obj
    fake_aa.Session = LegacySession
    fake_aa.run = legacy_run
    monkeypatch.setitem(sys.modules, "agentkit", fake_aa)

    helper = {"workspace": "empty", "launch": {"model": "test-model"}}

    with pytest.raises(RuntimeError, match=r"store_prompt.*lane.*598570c7"):
        _agent.open_session(helper, {}, tmp_path, [], None)

    fake_aa.Session = NoLaneSession
    with pytest.raises(RuntimeError, match=r"lane.*598570c7"):
        _agent.open_session(helper, {}, tmp_path, [], None)

    fake_aa.Session = MidSession
    assert isinstance(_agent.open_session(helper, {}, tmp_path, [], None), MidSession)
    with pytest.raises(RuntimeError, match=r"prior_context_tokens.*598570c7"):
        _agent.open_session(
            helper, {}, tmp_path, [], "prev-sid", prior_context_tokens=50
        )

    with pytest.raises(RuntimeError, match=r"store_prompt.*system_prompt.*598570c7"):
        _agent.run_once(helper, {}, tmp_path, [], "hello", system_prompt="sys")
