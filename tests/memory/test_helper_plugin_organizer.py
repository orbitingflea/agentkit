"""Tests for excluding automated/background memory runs from helper selector runs."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.memory import (
    ORGANIZER_ENV_VAR,
    ORGANIZER_PROMPT_PREFIX,
    OrganizerRequest,
    Pool,
    SeatProfile,
    format_item,
    init_v3_pool,
    load_session_context,
)
from agentkit.memory.helper_plugin import handle, requests

S1 = "s-03k9ma10001"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


class _Ctx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]
    final_round: bool = True


class _BatchResult(NamedTuple):
    key: str
    record: Any


def _setup_plugin_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    synced = tmp_path / "synced"
    state_dir = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    (synced / "v3" / "items" / f"{S1}.md").write_text(
        format_item(
            S1,
            "rule",
            "Example rule",
            [SRC],
            "Keep rules clean.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state_dir}"\n',
        encoding="utf-8",
    )
    return cfg, synced, state_dir


def _ok_results() -> tuple[_BatchResult, ...]:
    record = SimpleNamespace(
        status="ok",
        reply=json.dumps({"picks": [[S1, 2]]}),
        error_kind=None,
        error_message="",
        duration_ms=100,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    return (_BatchResult("root", record),)


def test_builtin_runner_passes_organizer_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_configs: list[Any] = []
    captured_runs: list[dict[str, Any]] = []

    class FakeLaunchConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            captured_configs.append(kwargs)

    class FakeHostWorkspace:
        def __init__(self, *, cwd: Path, writable: bool) -> None:
            self.cwd = cwd
            self.writable = writable

    fake_record = SimpleNamespace(
        ok=True,
        reply="done",
        transcript=b"",
        duration_ms=10,
        native_session_id="sess-1",
        error_kind=None,
        error_message="",
        usage=SimpleNamespace(context_tokens=100),
    )
    fake_call_res = SimpleNamespace(record=fake_record, ledger_error=None)

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        captured_runs.append(kwargs)
        return fake_call_res

    fake_agentkit: Any = ModuleType("agentkit.agent")
    fake_agentkit.AllowlistTools = lambda **kw: SimpleNamespace(**kw)
    fake_agentkit.CallResult = SimpleNamespace
    fake_agentkit.ConfigError = RuntimeError
    fake_agentkit.HostWorkspace = FakeHostWorkspace
    fake_agentkit.LaunchConfig = FakeLaunchConfig
    fake_agentkit.default_ledger_path = lambda: None
    fake_agentkit.run = fake_run

    monkeypatch.setattr("agentkit.agent", fake_agentkit)
    monkeypatch.setitem(sys.modules, "agentkit.agent", fake_agentkit)
    sys.modules.pop("agentkit.memory._builtin_runner", None)
    runner_mod = importlib.import_module("agentkit.memory._builtin_runner")
    try:
        runner = runner_mod._BuiltinPassRunner()
        req = OrganizerRequest(
            seat=SeatProfile("default", "claude", "haiku", "low"),
            stage_dir=tmp_path,
            prompt="Run extractor",
            timeout_seconds=10.0,
        )
        res = runner(req)
        assert res.reply == "done"
        assert captured_configs[0]["extra_env"] == {ORGANIZER_ENV_VAR: "1"}
        assert len(captured_runs) == 1
    finally:
        sys.modules.pop("agentkit.memory._builtin_runner", None)


@pytest.mark.parametrize("env_value", ["1", "true"])
def test_helper_plugin_skips_when_organizer_env_is_truthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    cfg, _, state_dir = _setup_plugin_env(tmp_path)
    monkeypatch.setenv(ORGANIZER_ENV_VAR, env_value)
    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-org-env",
                "launch": "headless-cli",
                "cwd": str(tmp_path),
                "prompt": "Normal prompt",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    assert requests(ctx) == ()
    assert handle(ctx, _ok_results()) == ()
    assert not (state_dir / "selector.jsonl").exists()


def test_helper_plugin_skips_automated_and_organizer_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _, state_dir = _setup_plugin_env(tmp_path)
    monkeypatch.delenv(ORGANIZER_ENV_VAR, raising=False)

    organizer_cases: list[tuple[str, str, str, bool]] = [
        ("sess-automated", str(tmp_path), "Hello", True),
        ("sess-org-prompt", str(tmp_path), f"{ORGANIZER_PROMPT_PREFIX} run", False),
    ]
    for session_id, cwd, text, automated in organizer_cases:
        ctx = _Ctx(
            events=(
                {
                    "event": "PromptSubmit",
                    "session_id": session_id,
                    "launch": "headless-cli",
                    "automated": automated,
                    "cwd": cwd,
                    "prompt": text,
                },
            ),
            cursor=None,
            options={"host_config": str(cfg)},
        )
        assert requests(ctx) == ()
        assert handle(ctx, _ok_results()) == ()

    monkeypatch.setenv(ORGANIZER_ENV_VAR, "0")
    normal_ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-normal",
                "launch": "interactive-cli",
                "automated": False,
                "cwd": str(tmp_path),
                "prompt": "Fix a bug",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    assert [r.key for r in requests(normal_ctx)] == ["root"]
    posts = handle(normal_ctx, _ok_results())
    assert len(posts) == 1
    posts[0].on_delivered()
    assert load_session_context("sess-normal", state_dir=state_dir).injected == (S1,)
