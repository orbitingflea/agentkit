"""Regression tests for merged-reply parsing and key-aware candidate selection."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli, _reply


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Plugin) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def test_parse_merged_reply_prose_and_key_ranking() -> None:
    assert _reply._parse_merged_reply(
        'Here is the result: {"a": "x", "b": "y"}', ("a", "b")
    ) == {"a": "x", "b": "y"}
    assert _reply._parse_merged_reply(
        '{"a": "partial"} then {"a": "x", "b": "y"}', ("a", "b")
    ) == {"a": "x", "b": "y"}
    assert _reply._parse_merged_reply(
        '```json\n{"a": "x", "b": "y"}\n```\n```bash\necho \'{"a": "bad"}\'\n```',
        ("a", "b"),
    ) == {"a": "x", "b": "y"}
    assert (
        _reply._parse_merged_reply('Result list: [{"a": "x", "b": "y"}]', ("a", "b"))
        is None
    )
    assert _reply._parse_merged_reply(
        '[plugin:a] Result: {"a": "x", "b": "y"}', ("a", "b")
    ) == {"a": "x", "b": "y"}


def test_merged_batch_delivers_prose_prefixed_and_prefers_full_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_a: list[str] = []
    seen_b: list[str] = []
    ma = _reg(
        monkeypatch,
        "rp_a",
        Plugin(
            lambda c: "PRE_A",
            lambda c: "ASK_A",
            lambda c, r: (seen_a.append(r.reply), ())[1],
        ),
    )
    mb = _reg(
        monkeypatch,
        "rp_b",
        Plugin(
            lambda c: "PRE_B",
            lambda c: "ASK_B",
            lambda c, r: (seen_b.append(r.reply), ())[1],
        ),
    )
    replies = iter(
        [
            'Here is the result: {"a": "a1", "b": "b1"}',
            '{"a": "partial"}\nFinal: {"a": "a2", "b": "b2"}',
        ]
    )
    monkeypatch.setattr(
        _agent,
        "run_once",
        lambda *_a, **_kw: SimpleNamespace(
            record=SimpleNamespace(status="ok", reply=next(replies), error_kind=None)
        ),
    )
    conf: dict[str, Any] = {
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {
            "a": {"entry": ma, "helper": "batch"},
            "b": {"entry": mb, "helper": "batch"},
        },
    }
    root = tmp_path / "state" / "agentkit-helper" / "7270" / "batch"
    (root / "queue").mkdir(parents=True)
    ev = json.dumps({"event": "Stop", "launch": "t3-thread", "session_id": "s-rp"})

    (root / "queue" / "1.json").write_text(ev, encoding="utf-8")
    assert _cli.batch(root, conf) is True
    (root / "queue" / "2.json").write_text(ev, encoding="utf-8")
    assert _cli.batch(root, conf) is True

    assert seen_a == ["a1", "a2"]
    assert seen_b == ["b1", "b2"]
