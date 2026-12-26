"""Unit tests for weighted launch parsing, sampling, resumption, and open_session."""

from __future__ import annotations

import json
import math
import random
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli, _config, _launch
from agentkit.helper._root import Root
from tests.helper._support import fake_open_session, helper_conf


def _ev(sid: str = "s-dist", **extra: Any) -> dict[str, Any]:
    return {"event": "Stop", "launch": "t3-thread", "session_id": sid, **extra}


def _queue(root: Path, name: str, ev: dict[str, Any]) -> None:
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / name).write_text(json.dumps(ev), encoding="utf-8")


def test_parse_and_sample_launch_distribution_weights_and_validation() -> None:
    single = _launch.parse_launch_distribution(
        {"runner": "claude", "model": "m-one", "effort": "high", "weight": 3}
    )
    assert len(single) == 1
    assert single[0].weight == 3.0
    assert single[0].config == {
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
    random.seed(42)
    counts = Counter(_launch.sample_launch(dist)["model"] for _ in range(600))
    assert "m-zero" not in counts
    assert abs(counts["m-a"] / 600 - (1 / 6)) < 0.04
    assert abs(counts["m-b"] / 600 - (2 / 6)) < 0.04
    assert abs(counts["m-c"] / 600 - (3 / 6)) < 0.04

    equal = _launch.parse_launch_distribution(
        [
            {"runner": "claude", "model": "eq-1"},
            {"runner": "agy", "model": "eq-2"},
        ]
    )
    assert [opt.weight for opt in equal] == [1.0, 1.0]
    random.seed(7)
    eq_counts = Counter(_launch.sample_launch(equal)["model"] for _ in range(300))
    assert abs(eq_counts["eq-1"] / 300 - 0.5) < 0.07

    assert _launch.launch_telemetry({"model": "only-m"}) == {"model": "only-m"}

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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = plugin.register(
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()),
        name="dist_legacy_mod",
    )
    opened: list[tuple[str | None, dict[str, Any]]] = []
    monkeypatch.setattr(
        _agent,
        "open_session",
        fake_open_session(
            session_id="fresh-sid",
            on_open=lambda h, old: opened.append((old, dict(h["launch"]))),
        ),
    )

    state_root = tmp_path / "state" / "agentkit-helper"
    r_multi = state_root / "32" / "multi"
    conf_multi = helper_conf(
        {"p": mod},
        helper="multi",
        launch=[
            {"runner": "claude", "model": "m-1", "timeout_seconds": 1},
            {"runner": "agy", "model": "m-2", "timeout_seconds": 1},
        ],
    )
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

    r_bad = state_root / "33" / "broken"
    _queue(r_bad, "1.json", _ev("s-bad"))
    conf_bad = helper_conf({"p": mod}, helper="broken", launch=[])
    assert _cli.batch(r_bad, conf_bad) is False
    assert Root(r_bad).load()["retry_at"] > 0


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
