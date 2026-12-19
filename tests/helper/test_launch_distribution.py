"""Unit tests for weighted launch parsing, sampling, resumption, and open_session."""

from __future__ import annotations

import json
import math
import random
import sys
import time
import tomllib
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli, _launch
from agentkit.helper._root import Root


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Any) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(sid: str = "s-dist", **extra: Any) -> dict[str, Any]:
    return {"event": "Stop", "launch": "t3-thread", "session_id": sid, **extra}


def _queue(root: Path, name: str, ev: dict[str, Any]) -> None:
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / name).write_text(json.dumps(ev), encoding="utf-8")


def test_parse_and_sample_launch_distribution_weights_and_validation() -> None:
    single = _launch.parse_launch_distribution(
        {"runner": "claude", "model": "m-one", "effort": "high", "weight": 3}
    )
    assert len(single.options) == 1
    assert single.options[0].weight == 3.0
    assert single.options[0].config == {
        "runner": "claude",
        "model": "m-one",
        "effort": "high",
    }
    assert _launch.sample_launch(single) == {
        "runner": "claude",
        "model": "m-one",
        "effort": "high",
    }

    parsed_toml = tomllib.loads(
        "[helper.h]\n"
        "[[helper.h.launch]]\n"
        'runner = "claude"\nmodel = "m-a"\neffort = "high"\nweight = 1\n'
        "[[helper.h.launch]]\n"
        'runner = "agy"\nmodel = "m-b"\neffort = "high"\nweight = 2\n'
        "[[helper.h.launch]]\n"
        'runner = "codex"\nmodel = "m-c"\neffort = "high"\nweight = 3\n'
        "[[helper.h.launch]]\n"
        'runner = "agy"\nmodel = "m-zero"\neffort = "high"\nweight = 0\n'
    )
    dist = _launch.parse_launch_distribution(parsed_toml["helper"]["h"]["launch"])
    rng = random.Random(42)
    counts = Counter(_launch.sample_launch(dist, rng=rng)["model"] for _ in range(6000))
    assert "m-zero" not in counts
    assert abs(counts["m-a"] / 6000 - (1 / 6)) < 0.02
    assert abs(counts["m-b"] / 6000 - (2 / 6)) < 0.02
    assert abs(counts["m-c"] / 6000 - (3 / 6)) < 0.02

    equal = _launch.parse_launch_distribution(
        [
            {"runner": "claude", "model": "eq-1"},
            {"runner": "agy", "model": "eq-2"},
        ]
    )
    assert [opt.weight for opt in equal.options] == [1.0, 1.0]
    eq_rng = random.Random(7)
    eq_counts = Counter(
        _launch.sample_launch(equal, rng=eq_rng)["model"] for _ in range(2000)
    )
    assert abs(eq_counts["eq-1"] / 2000 - 0.5) < 0.03

    assert _launch.launch_telemetry(
        {"runner": SimpleNamespace(name="custom-r"), "model": "m-custom"}
    ) == {"runner": "custom-r", "model": "m-custom"}
    assert _launch.launch_telemetry({"model": "only-m"}) == {"model": "only-m"}

    bad_types: list[Any] = [
        None,
        "claude",
        ["not-a-table"],
        [{1: "bad-key"}],
        [{"runner": "claude", "model": "m", "weight": True}],
        [{"runner": "claude", "model": "m", "weight": "1"}],
    ]
    for bad in bad_types:
        with pytest.raises(TypeError):
            _launch.parse_launch_distribution(bad)

    bad_values: list[Any] = [
        [],
        {},
        {"weight": 1},
        [{"runner": "claude", "model": "m", "weight": -1}],
        [{"runner": "claude", "model": "m", "weight": math.nan}],
        [{"runner": "claude", "model": "m", "weight": math.inf}],
        [{"runner": "claude", "model": "m", "weight": 0}],
        [
            {"runner": "claude", "model": "m1", "weight": 1e308},
            {"runner": "agy", "model": "m2", "weight": 1e308},
        ],
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            _launch.parse_launch_distribution(bad)


def test_legacy_and_corrupted_talk_launch_and_invalid_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = _reg(
        monkeypatch,
        "dist_legacy_mod",
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()),
    )
    opened: list[tuple[str | None, dict[str, Any]]] = []

    def _fake_open(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        old: str | None,
        *,
        prior_context_tokens: int = 0,
    ) -> Any:
        opened.append((old, dict(h["launch"])))
        usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
        rec = SimpleNamespace(status="ok", reply="ok", usage=usage)
        return SimpleNamespace(
            session_id=old or "fresh-sid", turn=lambda _p: SimpleNamespace(record=rec)
        )

    monkeypatch.setattr(_agent, "open_session", _fake_open)

    # 1. Single-table helper resumes legacy Talk without `launch`.
    state_root = tmp_path / "state" / "agentkit-helper"
    r_single = state_root / "31" / "light"
    conf_single: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"runner": "claude", "model": "legacy-m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    _queue(r_single, "1.json", _ev("s-leg"))
    assert _cli.batch(r_single, conf_single) is True
    raw_st = json.loads((r_single / "state.json").read_text("utf-8"))
    raw_st["talk"].pop("launch", None)
    (r_single / "state.json").write_text(json.dumps(raw_st), encoding="utf-8")
    _queue(r_single, "2.json", _ev("s-leg"))
    assert _cli.batch(r_single, conf_single) is True
    assert opened[-1] == ("fresh-sid", {"runner": "claude", "model": "legacy-m"})

    # 2. Multi-launch helper resets Talk if `launch` is missing or tampered.
    r_multi = state_root / "32" / "multi"
    conf_multi: dict[str, Any] = {
        "helper": {
            "multi": {
                "workspace": "empty",
                "launch": [
                    {"runner": "claude", "model": "m-1", "timeout_seconds": 1},
                    {"runner": "agy", "model": "m-2", "timeout_seconds": 1},
                ],
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "multi"}},
    }
    _queue(r_multi, "1.json", _ev("s-mul"))
    assert _cli.batch(r_multi, conf_multi) is True
    for mutated_launch in (
        None,
        {"runner": "codex", "model": "rogue"},
        {"runner": "claude", "model": "m-1", "timeout_seconds": True},
    ):
        raw = json.loads((r_multi / "state.json").read_text("utf-8"))
        if mutated_launch is None:
            raw["talk"].pop("launch", None)
        else:
            raw["talk"]["launch"] = mutated_launch
        (r_multi / "state.json").write_text(json.dumps(raw), encoding="utf-8")
        _queue(r_multi, "2.json", _ev("s-mul"))
        assert _cli.batch(r_multi, conf_multi) is True
        assert opened[-1][0] is None
        assert opened[-1][1]["model"] in {"m-1", "m-2"}

    # 3. load_state ignores invalid talk.launch shapes.
    raw_dir = tmp_path / "validate_state"
    raw_dir.mkdir()
    base_talk = {"fingerprint": "fp", "resume_id": "r1", "turns": 1, "at": 10.0}
    for bad_launch in ({}, [], "claude", 123, None):
        (raw_dir / "state.json").write_text(
            json.dumps({"talk": {**base_talk, "launch": bad_launch}}),
            encoding="utf-8",
        )
        loaded = Root(raw_dir).load()
        assert loaded["talk"] is not None
        assert "launch" not in loaded["talk"]

    # 4. Invalid launch config retains batch cleanly without crashing.
    r_bad = state_root / "33" / "broken"
    _queue(r_bad, "1.json", _ev("s-bad"))
    conf_bad: dict[str, Any] = {
        "helper": {
            "broken": {
                "workspace": "empty",
                "launch": [],
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "broken"}},
    }
    assert _cli.batch(r_bad, conf_bad) is False
    assert Root(r_bad).load()["retry_at"] > 0


def test_open_session_and_run_once_strip_weight_and_sample_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_lc: list[dict[str, Any]] = []

    class _Obj:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

    class _LaunchConfig:
        def __init__(self, **kw: Any) -> None:
            seen_lc.append(kw)

    class _Session:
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
            pass

    def _run(
        prompt: str,
        *,
        config: Any,
        workspace: Any,
        tools: Any,
        source: str = "",
        store_prompt: bool = True,
        system_prompt: str | None = None,
    ) -> None:
        return None

    fake_aa: Any = types.ModuleType("agentkit.agent")
    fake_aa.HostWorkspace = _Obj
    fake_aa.McpServer = _Obj
    fake_aa.AllowlistTools = _Obj
    fake_aa.LaunchConfig = _LaunchConfig
    fake_aa.Session = _Session
    fake_aa.run = _run
    monkeypatch.setattr("agentkit.agent", fake_aa, raising=False)

    helper = {
        "workspace": "empty",
        "launch": [
            {"runner": "claude", "model": "only-positive", "weight": 2},
            {"runner": "agy", "model": "disabled", "weight": 0},
        ],
    }
    _agent.open_session(helper, {}, tmp_path, [], None)
    _agent.run_once(helper, {}, tmp_path, [], "hi")
    assert seen_lc == [
        {"runner": "claude", "model": "only-positive"},
        {"runner": "claude", "model": "only-positive"},
    ]


def test_launch_distribution_file_under_20kib_cap() -> None:
    assert Path(__file__).stat().st_size <= 20_480
