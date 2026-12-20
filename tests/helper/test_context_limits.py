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
        # Turn 1: ok, 30k tokens (< 50k max_context) -> saved in Talk.context_tokens.
        {"status": "ok", "context_tokens": 30_000, "next_sid": "sid-1"},
        # Turn 2: transient error with small non-zero usage -> preserves 30k context_tokens.
        {
            "status": "error",
            "error_kind": "model_busy",
            "context_tokens": 30,
            "next_sid": "sid-1",
        },
        # Turn 3: ok turn with context_tokens=None and cache_read_tokens=12_000 -> does NOT save summed cache reads as context_tokens.
        {
            "status": "ok",
            "context_tokens": None,
            "cache_read_tokens": 12_000,
            "next_sid": "sid-1",
        },
        # Turn 4: resumed turn returns input_too_large -> clears state["talk"] & mark["line"].
        {
            "status": "error",
            "error_kind": "input_too_large",
            "context_tokens": None,
            "next_sid": "sid-1",
        },
        # Turn 5: fresh retry succeeds with 55k (>= 50k max_context) -> rotates Talk to None.
        {"status": "ok", "context_tokens": 55_000, "next_sid": "sid-2"},
        # Turn 6: starts fresh again (old=None, prior_ctx=0).
        {"status": "ok", "context_tokens": 10_000, "next_sid": "sid-3"},
    ]

    def _fake_open(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        old: str | None,
        *,
        prior_context_tokens: int = 0,
    ) -> Any:
        opened.append((old, prior_context_tokens))
        s = SimpleNamespace(session_id=old)

        def _turn(prompt: str) -> SimpleNamespace:
            item = script.pop(0)
            s.session_id = item["next_sid"]
            usage = SimpleNamespace(
                context_tokens=item["context_tokens"],
                cache_read_tokens=item.get("cache_read_tokens", 0),
            )
            rec = SimpleNamespace(
                status=item["status"],
                error_kind=item.get("error_kind"),
                reply="ok" if item["status"] == "ok" else None,
                usage=usage,
            )
            return SimpleNamespace(record=rec)

        s.turn = _turn
        return s

    monkeypatch.setattr(_agent, "open_session", _fake_open)

    root = tmp_path / "state" / "agentkit-helper" / "637478" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"
    tx.write_text(_jsonl("L1") + _jsonl("L2"), encoding="utf-8")

    conf: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "transcript",
                "read_files": False,
                "max_context": 50_000,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }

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
    seen_codex: list[tuple[str | None, str]] = []

    def _fake_codex(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        seen_codex.append((system_prompt, prompt))
        if prompt == "boom":
            raise RuntimeError("transient boom")
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", ok=True, reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _fake_codex)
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
    conf: dict[str, Any] = {
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"runner": "codex", "model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_codex, "helper": "batch"}},
    }
    assert _cli.batch(root, conf) is True
    assert seen_codex == [(None, "SYS_A\n\nP_A"), (None, "boom")]
    assert handled_ok_flags == [[True, False]]

    # 2. Failed requests-only plugin in multi-plugin stateless helper does not leak mcp_tools.
    class _ReqOnly(NamedTuple):
        requests: Any
        handle: Any
        mcp_tools: tuple[str, ...]

    seen_tools: list[list[str]] = []

    def _fake_tools(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: list[str],
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        seen_tools.append(list(tools))
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", ok=True, reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _fake_tools)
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
    conf2: dict[str, Any] = {
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"runner": "claude", "model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {
            "bad": {"entry": mod_bad, "helper": "batch"},
            "good": {"entry": mod_good, "helper": "batch"},
        },
    }
    # Partial sibling failure retains up to MAX_TRIES while skipping already-handled good, then commits.
    clock2 = [2_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock2[0])
    assert _cli.batch(root2, conf2) is False
    clock2[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root2, conf2) is False
    clock2[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root2, conf2) is True
    assert seen_tools == [[]]
