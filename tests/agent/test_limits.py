from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    AllowlistTools,
    ConfigError,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
    SandboxWorkspace,
    Session,
    TokenUsage,
    read_call,
    run,
)
from agentkit.agent._limits import (
    CLI_OVERHEAD_TOKENS,
    CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS,
    DEFAULT_MODEL_MAX_INPUT_TOKENS,
    FULL_TOOLS_OVERHEAD_TOKENS,
    FULL_TOOLS_SYSTEM_PROMPT_OVERHEAD_TOKENS,
    check_input_limit,
    estimate_input_tokens,
    estimate_text_tokens,
    resolve_max_input_tokens,
)


def _write_config(home: Path, payload: object) -> Path:
    cfg_dir = home / ".agentkit"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_launch_config_max_input_tokens_validation() -> None:
    assert LaunchConfig(runner="claude", model="m").max_input_tokens is None
    assert (
        LaunchConfig(runner="claude", model="m", max_input_tokens=0).max_input_tokens
        == 0
    )
    assert (
        LaunchConfig(
            runner="claude", model="m", max_input_tokens=50_000
        ).max_input_tokens
        == 50_000
    )
    for bad in (-1, True, False, 1.5, "100", 2**63):
        bad_val: Any = bad
        with pytest.raises(ConfigError, match="max_input_tokens"):
            LaunchConfig(runner="claude", model="m", max_input_tokens=bad_val)


def test_resolution_precedence_explicit_host_default_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    assert DEFAULT_MODEL_MAX_INPUT_TOKENS == {"claude-haiku-*": 95_000}

    # No host config: built-in default applies to claude-haiku-* only.
    assert resolve_max_input_tokens("claude-haiku-4-5", None) == 95_000
    assert resolve_max_input_tokens("Claude-Haiku-5-5", None) == 95_000
    assert resolve_max_input_tokens("claude-sonnet-4-5", None) is None

    # Explicit overrides everything, and 0 disables.
    assert resolve_max_input_tokens("claude-haiku-4-5", 0) is None
    assert resolve_max_input_tokens("claude-haiku-4-5", 12_345) == 12_345
    assert resolve_max_input_tokens("claude-sonnet-4-5", 12_345) == 12_345

    # Host config overrides built-in defaults; more specific glob wins over broad glob.
    _write_config(
        tmp_path,
        {
            "sources": [],
            "modelMaxInputTokens": {
                "*": 180_000,
                "claude-haiku-*": 70_000,
                "claude-haiku-5-5": 80_000,
                "codex-mini-*": 0,
            },
        },
    )
    assert resolve_max_input_tokens("claude-haiku-5-5", None) == 80_000
    assert resolve_max_input_tokens("claude-haiku-4-5", None) == 70_000
    assert resolve_max_input_tokens("claude-sonnet-4-5", None) == 180_000
    assert resolve_max_input_tokens("codex-mini-1", None) is None
    # Explicit still wins over host config.
    assert resolve_max_input_tokens("claude-haiku-5-5", 0) is None
    assert resolve_max_input_tokens("claude-haiku-5-5", 25_000) == 25_000

    # Host config setting 0 disables built-in default for matching model.
    _write_config(tmp_path, {"modelMaxInputTokens": {"claude-haiku-*": 0}})
    assert resolve_max_input_tokens("claude-haiku-4-5", None) is None

    # Bracket character classes do not inflate literal count over narrower globs.
    _write_config(
        tmp_path,
        {
            "modelMaxInputTokens": {
                "claude-haiku-[0-9]*": 200_000,
                "claude-haiku-4-*": 80_000,
            }
        },
    )
    assert resolve_max_input_tokens("claude-haiku-4-5", None) == 80_000

    # Unmatched host config falls back to built-in default.
    _write_config(tmp_path, {"modelMaxInputTokens": {"claude-sonnet-*": 150_000}})
    assert resolve_max_input_tokens("claude-haiku-4-5", None) == 95_000
    assert resolve_max_input_tokens("claude-sonnet-4-5", None) == 150_000
    assert resolve_max_input_tokens("gpt-5", None) is None


def test_host_config_errors_and_missing_home_fall_back_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def no_home() -> Path:
        raise RuntimeError("no home")

    monkeypatch.setattr(Path, "home", staticmethod(no_home))
    assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000
    assert resolve_max_input_tokens("other-model", None) is None

    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    cfg = tmp_path / ".agentkit" / "config.json"
    cfg.parent.mkdir(parents=True)

    with caplog.at_level(logging.WARNING, logger="agentkit"):
        cfg.write_bytes(b"\xff\xfe")
        assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000

        cfg.write_text("{bad json", encoding="utf-8")
        assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000

        cfg.write_text("[]", encoding="utf-8")
        assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000

        cfg.write_text(json.dumps({"modelMaxInputTokens": "bad"}), encoding="utf-8")
        assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000

        cfg.write_text(
            json.dumps(
                {
                    "modelMaxInputTokens": {
                        "": 10,
                        "bad-neg": -1,
                        "bad-bool": True,
                        "bad-str": "100",
                        "good-*": 50_000,
                    }
                }
            ),
            encoding="utf-8",
        )
        assert resolve_max_input_tokens("good-1", None) == 50_000
        assert resolve_max_input_tokens("bad-neg", None) is None
        assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000
    assert "ignoring" in caplog.text


def test_estimate_tokens_ascii_non_ascii_and_overhead() -> None:
    no_tools = AllowlistTools(allow_readonly_builtins=False)
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("a" * 200) == 120
    # Non-ASCII (CJK 3-byte and emoji 4-byte) estimates strictly higher than ASCII.
    cjk = estimate_text_tokens("中" * 200)
    emoji = estimate_text_tokens("😀" * 200)
    latin = estimate_text_tokens("é" * 200)
    assert cjk == 400
    assert emoji == 534
    assert latin == 267
    assert estimate_text_tokens("a" * 200) < latin < cjk < emoji

    # Mixed ASCII + non-ASCII.
    assert estimate_text_tokens("a" * 200 + "中" * 200) == 520

    # Tool-aware overhead: FULL_TOOLS includes built-in tool schemas; empty allowlist stays lean.
    assert estimate_input_tokens("a" * 200) == 120 + FULL_TOOLS_OVERHEAD_TOKENS
    assert (
        estimate_input_tokens("a" * 200, system_prompt="s" * 400)
        == 120 + 240 + FULL_TOOLS_SYSTEM_PROMPT_OVERHEAD_TOKENS
    )
    assert estimate_input_tokens("a" * 200, tools=no_tools) == 120 + CLI_OVERHEAD_TOKENS
    assert (
        estimate_input_tokens("a" * 200, system_prompt="s" * 400, tools=no_tools)
        == 120 + 240 + CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS
    )
    # CustomRunner omits built-in CLI tool/prompt overhead (#204).
    assert estimate_input_tokens("", include_cli_overhead=False) == 0
    assert estimate_input_tokens("a" * 200, include_cli_overhead=False) == 120
    assert (
        estimate_input_tokens(
            "a" * 200, system_prompt="s" * 400, include_cli_overhead=False
        )
        == 360
    )
    assert check_input_limit("m", 10_000, "", include_cli_overhead=False) is None
    # Resumed turn uses prior context_tokens + new prompt (no double-counted overhead).
    assert (
        estimate_input_tokens(
            "a" * 200, system_prompt="s" * 400, prior_context_tokens=50_000
        )
        == 50_120
    )

    # Real catalog calibration: 110 KB shard + 10 KB prompt fits under 95k with empty allowlist;
    # 270 KB flat catalog and 170 KB FULL_TOOLS hex prompt are both refused.
    assert (
        check_input_limit(
            "claude-haiku-5-5",
            95_000,
            "u" * 10_000,
            system_prompt="c" * 110_000,
            tools=no_tools,
        )
        is None
    )
    oversized_catalog = check_input_limit(
        "claude-haiku-5-5", 95_000, "c" * 270_000, tools=no_tools
    )
    assert (
        oversized_catalog is not None
        and oversized_catalog.error_kind == "input_too_large"
    )
    oversized_full_tools = check_input_limit(
        "claude-haiku-5-5", 95_000, "f" * 170_000, system_prompt="You are terse."
    )
    assert (
        oversized_full_tools is not None
        and oversized_full_tools.error_kind == "input_too_large"
    )

    assert check_input_limit("m", 10_000, "hi", tools=no_tools) is None
    blocked = check_input_limit("m", 10_000, "a" * 20_000, tools=no_tools)
    assert blocked is not None and blocked.error_kind == "input_too_large"


def test_run_refuses_oversized_before_spawning_cli_and_records_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_cli: Callable[..., Path]
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    marker = tmp_path / "spawned"
    cli = fake_cli(tmp_path / "claude", reply="ok", touch=marker)
    ledger = tmp_path / "calls.sqlite"

    # Built-in claude-haiku-* default (95_000) blocks oversized non-ASCII prompt before spawn.
    haiku_cfg = LaunchConfig(runner="claude", model="claude-haiku-5-5", binary_path=cli)
    res = run(
        "中" * 50_000,
        config=haiku_cfg,
        workspace=HostWorkspace(work),
        ledger_path=ledger,
        store_prompt=False,
    )
    assert not marker.exists()
    rec = res.record
    assert not rec.ok and rec.status == "error" and rec.error_kind == "input_too_large"
    assert "95000" in rec.error_message and "claude-haiku-5-5" in rec.error_message
    assert rec.prompt == "中" * 50_000
    stored = read_call(rec.call_id, ledger_path=ledger)
    assert stored is not None
    assert stored.error_kind == "input_too_large" and stored.prompt is None

    # SandboxWorkspace refusal also skips spawn and sets home_isolated=True.
    sb_res = run(
        "a" * 300_000,
        config=haiku_cfg,
        workspace=SandboxWorkspace({}),
        ledger_path=ledger,
    )
    assert not marker.exists()
    assert sb_res.record.error_kind == "input_too_large"
    assert sb_res.record.home_isolated is True

    # max_input_tokens=0 disables the guard and allows spawning.
    unbounded = LaunchConfig(
        runner="claude", model="claude-haiku-5-5", binary_path=cli, max_input_tokens=0
    )
    ok_res = run(
        "a" * 300_000,
        config=unbounded,
        workspace=HostWorkspace(work),
        ledger_path=None,
    )
    assert marker.exists() and ok_res.record.ok


def test_session_turn_accumulates_prior_context_tokens_and_preserves_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    ledger = tmp_path / "calls.sqlite"
    calls: list[OneShotRequest] = []
    responses = iter(
        [
            RunnerResult(
                reply="t1",
                native_session_id="s-1",
                usage=TokenUsage(100, 0, 0, 8_005, context_tokens=90_000),
            ),
            RunnerResult(
                error_kind="model_busy",
                error_message="529 overloaded",
                native_session_id="s-1",
                usage=TokenUsage(0, 0, 0, 0, context_tokens=0),
            ),
            RunnerResult(
                reply="t2-small",
                native_session_id="s-1",
                usage=TokenUsage(50, 90_000, 0, 10, context_tokens=91_000),
            ),
            RunnerResult(
                error_kind="session_invalid",
                error_message="expired",
            ),
            RunnerResult(
                reply="fresh-after-reset",
                native_session_id="s-2",
                usage=TokenUsage(100, 0, 0, 10, context_tokens=10_000),
            ),
        ]
    )

    def fake_runner(req: OneShotRequest) -> RunnerResult:
        calls.append(req)
        return next(responses)

    cfg = LaunchConfig(
        runner=CustomRunner("fake", fake_runner),
        model="claude-haiku-5-5",
    )
    with pytest.raises(ConfigError, match="prior_context_tokens requires resume_id"):
        Session(cfg, ws, prior_context_tokens=1, ledger_path=None)

    session = Session(cfg, ws, ledger_path=ledger)

    # Turn 1 succeeds and records context_tokens = 90_000 (not double-counting multi-step output_tokens).
    r1 = session.turn("hello").record
    assert r1.ok and session.turns == 1 and session.session_id == "s-1"

    # Transient API error with zeroed context_tokens must NOT wipe _last_context_tokens.
    r_err = session.turn("ping").record
    assert r_err.error_kind == "model_busy" and session.session_id == "s-1"

    # Next oversized turn: 90_000 + 10_800 > 95_000 -> refused BEFORE runner is invoked.
    r2 = session.turn("a" * 18_000).record
    assert not r2.ok and r2.error_kind == "input_too_large"
    assert len(calls) == 2
    assert session.session_id == "s-1" and session.turns == 1
    stored = read_call(r2.call_id, ledger_path=ledger)
    assert stored is not None and stored.error_kind == "input_too_large"

    # Subsequent smaller prompt still fits (90_000 + 1_800 <= 95_000) and resumes s-1.
    r3 = session.turn("a" * 3_000).record
    assert r3.ok and len(calls) == 3 and calls[2].resume_id == "s-1"
    assert session.turns == 2

    # session_invalid resets session_id and prior context_tokens, so a medium prompt fits again.
    r4 = session.turn("trigger-invalid").record
    assert r4.error_kind == "session_invalid" and session.session_id != "s-1"
    assert not session.session_id
    r5 = session.turn("a" * 18_000).record
    assert r5.ok and calls[4].resume_id is None and session.session_id == "s-2"

    # Multi-process resume seeds prior_context_tokens and keeps it intact across repeated refusals.
    seeded = Session(
        cfg, ws, resume_id="s-2", prior_context_tokens=94_000, ledger_path=None
    )
    assert seeded.turn("a" * 5_000).record.error_kind == "input_too_large"
    assert seeded.turn("a" * 5_000).record.error_kind == "input_too_large"
    assert len(calls) == 5
