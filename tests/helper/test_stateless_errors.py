"""Permanent vs transient error handling tests for single-call stateless helpers."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _agent, _cli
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
        "session_id": "s-perm",
        **extra,
    }


def _jsonl(text: str) -> str:
    return json.dumps({"role": "user", "content": text}) + "\n"


def test_stateless_single_and_merged_permanent_input_too_large_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handled: list[str] = []
    deltas: list[str] = []
    outcomes = iter(
        [
            ("error", "input_too_large", None),
            ("ok", None, "ok-after-oversize"),
            ("error", "timed_out", None),
            ("error", "input_too_large", None),
        ]
    )

    def _prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        deltas.append(ctx.cursor.delta)
        return f"D:{ctx.cursor.delta}"

    def _handle(_ctx: Any, rec: Any) -> tuple[Post, ...]:
        handled.append(rec.reply)
        return ()

    mod_a = _reg(monkeypatch, "sl_perm_a", Plugin(lambda c: "PRE_A", _prompt, _handle))
    mod_b = _reg(
        monkeypatch, "sl_perm_b", Plugin(lambda c: "PRE_B", lambda c: "ASK_B", _handle)
    )

    def _fake_run_once(*_a: Any, **_kw: Any) -> SimpleNamespace:
        st, ek, rep = next(outcomes)
        return SimpleNamespace(
            record=SimpleNamespace(status=st, error_kind=ek, reply=rep)
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)
    tx = tmp_path / "tx.jsonl"
    tx.write_text(_jsonl("L1") + _jsonl("L2"), encoding="utf-8")

    h_cfg = {
        "batch": {
            "workspace": "transcript",
            "read_files": False,
            "stateless": True,
            "launch": {"model": "m"},
            "launches": ["interactive-cli"],
            "when": [{"events": ["Stop"]}],
        }
    }
    conf: dict[str, Any] = {
        "helper": h_cfg,
        "plugin": {"a": {"entry": mod_a, "helper": "batch"}},
    }
    root = tmp_path / "state" / "agentkit-helper" / "7065726d" / "batch"
    (root / "queue").mkdir(parents=True)

    def _enq(target: Path, name: str) -> None:
        (target / "queue" / name).write_text(
            json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
        )

    _enq(root, "1.json")
    assert _cli.batch(root, conf) is True
    assert handled == []
    assert list((root / "queue").glob("*.json")) == []
    st1 = Root(root).load()
    assert st1["retry_at"] == 0.0
    assert st1["mark"]["cursor"]["byte_offset"] == tx.stat().st_size
    assert st1["mark"]["ran_at"] > 0

    tx.write_text(tx.read_text("utf-8") + _jsonl("L3"), encoding="utf-8")
    _enq(root, "2.json")
    assert _cli.batch(root, conf) is True
    assert deltas[-1] == "User: L3"
    assert handled == ["ok-after-oversize"]

    tx.write_text(tx.read_text("utf-8") + _jsonl("L4"), encoding="utf-8")
    _enq(root, "3.json")
    assert _cli.batch(root, conf) is False
    assert [p.name for p in (root / "queue").glob("*.json")] == ["3.json"]
    assert Root(root).load()["retry_at"] > 0

    r_m = tmp_path / "state" / "agentkit-helper" / "6d706572" / "batch"
    (r_m / "queue").mkdir(parents=True)
    _enq(r_m, "1.json")
    merged_conf = {
        "helper": h_cfg,
        "plugin": {
            "a": {"entry": mod_a, "helper": "batch"},
            "b": {"entry": mod_b, "helper": "batch"},
        },
    }
    assert _cli.batch(r_m, merged_conf) is True
    assert handled == ["ok-after-oversize"]
    assert list((r_m / "queue").glob("*.json")) == []
    assert Root(r_m).load()["retry_at"] == 0.0


def test_stateless_multi_plugin_merge_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_sys: list[str | None] = []
    seen_prompts: list[str] = []
    handled_a: list[str] = []
    handled_b: list[str] = []

    mod_a = _reg(
        monkeypatch,
        "sl_merge_a",
        Plugin(
            lambda c: "PRE_A",
            lambda c: "ASK_A",
            lambda c, r: (handled_a.append(r.reply), ())[1],
        ),
    )
    mod_b = _reg(
        monkeypatch,
        "sl_merge_b",
        Plugin(
            lambda c: "PRE_B",
            lambda c: "ASK_B",
            lambda c, r: (handled_b.append(r.reply), ())[1],
        ),
    )

    def _fake_run_once(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        seen_sys.append(system_prompt)
        seen_prompts.append(prompt)
        return SimpleNamespace(
            record=SimpleNamespace(
                status="ok",
                reply=json.dumps({"a": "out-a", "b": "out-b"}),
                error_kind=None,
            )
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)
    root = tmp_path / "state" / "agentkit-helper" / "6d7267" / "batch"
    (root / "queue").mkdir(parents=True)
    (root / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    conf: dict[str, Any] = {
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {
            "a": {"entry": mod_a, "helper": "batch"},
            "b": {"entry": mod_b, "helper": "batch"},
        },
    }
    assert _cli.batch(root, conf) is True
    assert seen_sys[0] is not None and "[plugin:a]" in seen_sys[0]
    assert "[plugin:a]" in seen_prompts[0] and "[plugin:b]" in seen_prompts[0]
    assert handled_a == ["out-a"] and handled_b == ["out-b"]

    # Invalid requests() return value retains with clear_crashes=False (crash count stays).
    bad_mod = _reg(
        monkeypatch,
        "sl_bad_reqs",
        Plugin(
            preamble=lambda c: "",
            prompt=lambda c: None,
            handle=lambda c, r: (),
            requests=lambda c: "not-a-sequence-of-items",  # type: ignore[return-value]
        ),
    )
    r_bad = tmp_path / "state" / "agentkit-helper" / "626164" / "batch"
    (r_bad / "queue").mkdir(parents=True)
    (r_bad / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    bad_conf = {
        "helper": conf["helper"],
        "plugin": {"p": {"entry": bad_mod, "helper": "batch"}},
    }
    assert _cli.batch(r_bad, bad_conf) is False
    assert Root(r_bad).load()["retry_at"] > 0

    # Stateful helper ignores requests() and uses prompt() + open_session.
    sf_called: list[str] = []
    sf_mod = _reg(
        monkeypatch,
        "sf_ignores_reqs",
        Plugin(
            preamble=lambda c: "pre",
            prompt=lambda c: "from-prompt",
            handle=lambda c, r: (sf_called.append(r.reply), ())[1],
            requests=lambda c: (_ for _ in ()).throw(AssertionError("should not call")),
        ),
    )
    monkeypatch.setattr(
        _agent,
        "open_session",
        lambda *a, **kw: SimpleNamespace(
            session_id=None,
            turn=lambda p: SimpleNamespace(
                record=SimpleNamespace(
                    status="ok",
                    reply="sf-ok",
                    usage=SimpleNamespace(context_tokens=10, cache_read_tokens=0),
                )
            ),
        ),
    )
    r_sf = tmp_path / "state" / "agentkit-helper" / "7366" / "light"
    (r_sf / "queue").mkdir(parents=True)
    (r_sf / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    sf_conf = {
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": sf_mod, "helper": "light"}},
    }
    assert _cli.batch(r_sf, sf_conf) is True
    assert sf_called == ["sf-ok"]
