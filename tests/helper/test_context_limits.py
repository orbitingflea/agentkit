"""Tests for configurable max_context, Talk.context_tokens, and input_too_large reset."""

from __future__ import annotations

import json
import logging
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli, _config
from agentkit.helper._config import helper_max_context
from agentkit.helper._root import Root
from tests.helper._support import (
    fake_run_once,
    helper_conf,
    make_result,
    scripted_open_session,
)


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Any) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(**extra: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "launch": "interactive-cli",
        "session_id": "s-ctx",
        **extra,
    }


def _jsonl(text: str) -> str:
    return json.dumps({"role": "user", "content": text}) + "\n"


def test_configurable_max_context_talk_context_tokens_and_input_too_large_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = _reg(
        monkeypatch,
        "sf_ctx_mod",
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()),
    )
    opened: list[tuple[str | None, int]] = []
    script: list[dict[str, Any]] = [
        {"status": "ok", "ctx": 30_000, "sid": "sid-1"},
        {
            "status": "error",
            "error_kind": "model_busy",
            "ctx": 30,
            "sid": "sid-1",
        },
        {
            "status": "ok",
            "ctx": None,
            "cache_read_tokens": 12_000,
            "sid": "sid-1",
        },
        {
            "status": "error",
            "error_kind": "input_too_large",
            "ctx": None,
            "sid": "sid-1",
        },
        {"status": "ok", "ctx": 55_000, "sid": "sid-2"},
        {"status": "ok", "ctx": 10_000, "sid": "sid-3"},
    ]
    monkeypatch.setattr(
        _agent,
        "open_session",
        scripted_open_session(
            script, on_open=lambda _h, old, prior: opened.append((old, prior))
        ),
    )

    root = tmp_path / "state" / "agentkit-helper" / "637478" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"
    tx.write_text(_jsonl("L1") + _jsonl("L2"), encoding="utf-8")

    conf = helper_conf(
        {"p": mod}, workspace="transcript", read_files=False, max_context=50_000
    )

    # Turn 1: fresh -> commits with Talk.context_tokens == 30_000.
    (root / "queue" / "1.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    st1 = Root(root).load()
    assert st1["talk"] is not None
    assert st1["talk"]["resume_id"] == "sid-1"
    assert st1["talk"].get("context_tokens") == 30_000
    assert st1["mark"]["line"] == 2

    # Turn 2: resumed with prior_context_tokens=30_000, transient error preserves Talk.context_tokens.
    (root / "queue" / "2.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is False
    st2 = Root(root).load()
    assert st2["talk"] is not None
    assert st2["talk"].get("context_tokens") == 30_000

    # Turn 3: retry succeeds with context_tokens=None, cache_read_tokens=12_000 -> keeps 30_000 (never overwrites with summed cache_read_tokens).
    clock[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root, conf) is True
    st2b = Root(root).load()
    assert st2b["talk"] is not None
    assert st2b["talk"].get("context_tokens") == 30_000

    # Turn 4: next event sends prior_context_tokens=30_000, gets input_too_large -> clears talk & mark.line.
    (root / "queue" / "2b.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is False
    st3 = Root(root).load()
    assert st3["talk"] is None
    assert st3["mark"]["line"] == 0

    # Turn 5: fresh retry starts with (None, 0), hits max_context=50_000 (55k) -> talk rotated to None.
    clock[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root, conf) is True
    st4 = Root(root).load()
    assert st4["talk"] is None

    # Turn 6: starts fresh with (None, 0) and persists 10_000.
    (root / "queue" / "3.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    st5 = Root(root).load()
    assert st5["talk"] is not None
    assert st5["talk"].get("context_tokens") == 10_000

    assert opened == [
        (None, 0),
        ("sid-1", 30_000),
        ("sid-1", 30_000),
        ("sid-1", 30_000),
        (None, 0),
        (None, 0),
    ]

    # Invalid max_context warns and falls back to MAX_CONTEXT.
    with caplog.at_level(logging.WARNING):
        for bad in (0, -100, True, "50000", 10**5000):
            assert helper_max_context({"max_context": bad}) == _config.MAX_CONTEXT
    assert helper_max_context({}) == _config.MAX_CONTEXT
    assert helper_max_context({"max_context": 42_000}) == 42_000


def test_load_state_validates_talk_context_tokens(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    base_talk = {"fingerprint": "fp", "resume_id": "r1", "turns": 1, "at": 10.0}

    for bad in (-1, True, "100", 2**63, None):
        (root / "state.json").write_text(
            json.dumps({"talk": {**base_talk, "context_tokens": bad}}),
            encoding="utf-8",
        )
        st = Root(root).load()
        assert st["talk"] is not None
        assert "context_tokens" not in st["talk"]

    (root / "state.json").write_text(
        json.dumps({"talk": {**base_talk, "context_tokens": 12_345}}),
        encoding="utf-8",
    )
    st_ok = Root(root).load()
    assert st_ok["talk"] is not None
    assert st_ok["talk"].get("context_tokens") == 12_345


def test_stateless_codex_fallback_dropped_plugin_tools_and_error_record_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import NamedTuple

    from agentkit.helper import BatchRequest

    # 1. Codex stateless helper falls back to prepending system prompt into user prompt.
    codex_calls: list[dict[str, Any]] = []

    def _codex_reply(
        _h: Any, _m: Any, _c: Path, _t: Any, prompt: str, _s: str | None
    ) -> SimpleNamespace:
        if prompt == "boom":
            raise RuntimeError("transient boom")
        return make_result(ok=True)

    monkeypatch.setattr(
        _agent, "run_once", fake_run_once(_codex_reply, calls=codex_calls)
    )
    handled_ok_flags: list[list[bool]] = []
    mod_codex = _reg(
        monkeypatch,
        "sl_codex_fb",
        Plugin(
            preamble=lambda c: "SYS_PRE",
            prompt=lambda c: "USR_PROMPT",
            handle=lambda c, r: (
                (
                    handled_ok_flags.append([x.record.ok for x in r])
                    if isinstance(r, tuple)
                    else None
                ),
                (),
            )[1],
            requests=lambda c: [
                BatchRequest("a", "SYS_A", "P_A"),
                BatchRequest("b", "", "boom"),
            ],
        ),
    )
    root = tmp_path / "state" / "agentkit-helper" / "636f64" / "batch"
    (root / "queue").mkdir(parents=True)
    (root / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    conf = helper_conf(
        {"p": mod_codex},
        helper="batch",
        stateless=True,
        launch={"runner": "codex", "model": "m"},
    )
    assert _cli.batch(root, conf) is True
    assert [(c["system_prompt"], c["prompt"]) for c in codex_calls] == [
        (None, "SYS_A\n\nP_A"),
        (None, "boom"),
    ]
    assert handled_ok_flags == [[True, False]]

    # 2. Failed requests-only plugin in multi-plugin stateless helper does not leak mcp_tools.
    class _ReqOnly(NamedTuple):
        requests: Any
        handle: Any
        mcp_tools: tuple[str, ...]

    tool_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_agent, "run_once", fake_run_once(calls=tool_calls, ok=True))
    mod_bad = _reg(
        monkeypatch,
        "sl_bad_req_only",
        _ReqOnly(
            requests=lambda c: [], handle=lambda c, r: (), mcp_tools=("s/secret",)
        ),
    )
    mod_good = _reg(
        monkeypatch,
        "sl_good_sib",
        Plugin(lambda c: "PRE_G", lambda c: "ASK_G", lambda c, r: ()),
    )
    root2 = tmp_path / "state" / "agentkit-helper" / "636f65" / "batch"
    (root2 / "queue").mkdir(parents=True)
    (root2 / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    conf2 = helper_conf(
        {"bad": mod_bad, "good": mod_good},
        helper="batch",
        stateless=True,
        launch={"runner": "claude", "model": "m"},
    )
    # Partial sibling failure retains up to MAX_TRIES while skipping already-handled good, then commits.
    clock2 = [2_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock2[0])
    assert _cli.batch(root2, conf2) is False
    clock2[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root2, conf2) is False
    clock2[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root2, conf2) is True
    assert [c["tools"] for c in tool_calls] == [[]]
