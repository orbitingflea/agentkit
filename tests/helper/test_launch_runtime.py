"""End-to-end stateful and stateless runtime tests for launch distributions."""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import (
    BatchRequest,
    Plugin,
    _agent,
    _cli,
    _config,
    _launch,
    _stateful,
    _stateless,
)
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


def _telemetry(state_root: Path) -> list[dict[str, Any]]:
    assert not (state_root / "concurrency.jsonl").exists()
    return [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line
    ]


def test_stateful_reuses_launch_on_resume_and_resamples_on_fresh_contexts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = _reg(
        monkeypatch,
        "dist_stateful_mod",
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()),
    )
    launches = [
        {"runner": "claude", "model": "m-a", "effort": "high", "weight": 1},
        {"runner": "agy", "model": "m-b", "effort": "high", "weight": 1},
        {"runner": "codex", "model": "m-c", "effort": "high", "weight": 1},
    ]
    sample_order = iter(["m-a", "m-b", "m-c", "m-a", "m-b", "m-c", "m-a", "m-b"])
    sample_calls = 0

    def _scripted_sample(dist: _launch.LaunchDistribution) -> dict[str, Any]:
        nonlocal sample_calls
        sample_calls += 1
        want = next(sample_order)
        for opt in dist.options:
            if opt.config["model"] == want:
                return dict(opt.config)
        raise AssertionError(f"missing model {want}")

    monkeypatch.setattr(_stateful, "sample_launch", _scripted_sample)

    opened: list[tuple[str | None, dict[str, Any]]] = []
    turn_script: list[dict[str, Any]] = [
        # 1. Initial fresh turn -> chooses m-a, opens sid-1.
        {"status": "ok", "sid": "sid-1", "ctx": 100},
        # 2. Resumed turn -> reuses m-a without sampling.
        {"status": "ok", "sid": "sid-1", "ctx": 200},
        # 3. Idle timeout -> fresh sample m-b, rotates on max_context=50k.
        {"status": "ok", "sid": "sid-2", "ctx": 55_000},
        # 4. After max_context -> fresh sample m-c, returns input_too_large.
        {
            "status": "error",
            "error_kind": "input_too_large",
            "sid": "sid-3",
            "ctx": None,
        },
        # 5. Retry after input_too_large -> fresh sample m-a, opens sid-4.
        {"status": "ok", "sid": "sid-4", "ctx": 100},
        # 6. Prior crash reset -> fresh sample m-b, hits MAX_TURNS=1.
        {"status": "ok", "sid": "sid-5", "ctx": 100},
        # 7. After MAX_TURNS rotation -> fresh sample m-c, opens sid-6.
        {"status": "ok", "sid": "sid-6", "ctx": 100},
        # 8. Config fingerprint change -> fresh sample m-a, raises during turn.
        {"raise": True},
        # 9. Retry after exception -> fresh sample m-b succeeds.
        {"status": "ok", "sid": "sid-7", "ctx": 100},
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
        opened.append((old, dict(h["launch"])))
        s = SimpleNamespace(session_id=old)

        def _turn(prompt: str) -> SimpleNamespace:
            item = turn_script.pop(0)
            if item.get("raise"):
                raise RuntimeError("transport boom")
            s.session_id = item["sid"]
            usage = SimpleNamespace(context_tokens=item["ctx"], cache_read_tokens=0)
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

    state_root = tmp_path / "state" / "agentkit-helper"
    root = state_root / "7366" / "review"
    conf: dict[str, Any] = {
        "helper": {
            "review": {
                "workspace": "empty",
                "max_context": 50_000,
                "launch": launches,
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "review"}},
    }

    # Turn 1: fresh -> m-a, persisted without weight.
    _queue(root, "1.json", _ev("s1"))
    assert _cli.batch(root, conf) is True
    st1 = Root(root).load()
    assert st1["talk"] is not None
    assert st1["talk"].get("launch") == {
        "runner": "claude",
        "model": "m-a",
        "effort": "high",
    }
    assert sample_calls == 1

    # Turn 2: resumed -> reuses m-a, no new sample.
    _queue(root, "2.json", _ev("s1"))
    assert _cli.batch(root, conf) is True
    assert sample_calls == 1

    # Turn 3: idle timeout -> fresh sample m-b, rotates on max_context=50k.
    clock[0] += _config.IDLE_S + 5.0
    _queue(root, "3.json", _ev("s1"))
    assert _cli.batch(root, conf) is True
    assert Root(root).load()["talk"] is None
    assert sample_calls == 2

    # Turn 4: fresh after max_context -> m-c, fails with input_too_large -> talk cleared.
    _queue(root, "4.json", _ev("s1"))
    assert _cli.batch(root, conf) is False
    assert Root(root).load()["talk"] is None
    assert sample_calls == 3

    # Turn 5: retry after input_too_large -> fresh sample m-a.
    clock[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root, conf) is True
    assert Root(root).load()["talk"] is not None
    assert sample_calls == 4

    # Turn 6: crash reset -> fresh sample m-b; MAX_TURNS=1 rotates talk to None.
    monkeypatch.setattr(_config, "MAX_TURNS", 1)
    st_crash = Root(root).load()
    st_crash["crashes"] = {"5.json": 1}
    Root(root).save(st_crash)
    _queue(root, "5.json", _ev("s1"))
    assert _cli.batch(root, conf) is True
    assert Root(root).load()["talk"] is None
    assert sample_calls == 5

    # Turn 7: fresh after MAX_TURNS rotation -> m-c.
    monkeypatch.setattr(_config, "MAX_TURNS", 20)
    _queue(root, "6.json", _ev("s1"))
    assert _cli.batch(root, conf) is True
    assert sample_calls == 6

    # Turn 8: config/fingerprint change -> invalidates talk, samples m-a, turn raises.
    conf_v2 = {
        **conf,
        "helper": {
            "review": {
                **conf["helper"]["review"],
                "max_context": 60_000,
            }
        },
    }
    _queue(root, "7.json", _ev("s1"))
    assert _cli.batch(root, conf_v2) is False
    assert Root(root).load()["talk"] is None
    assert sample_calls == 7

    # Turn 9: retry after exception -> fresh sample m-b succeeds.
    clock[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root, conf_v2) is True
    assert sample_calls == 8

    assert [(old, cfg["runner"], cfg["model"]) for old, cfg in opened] == [
        (None, "claude", "m-a"),
        ("sid-1", "claude", "m-a"),
        (None, "agy", "m-b"),
        (None, "codex", "m-c"),
        (None, "claude", "m-a"),
        (None, "agy", "m-b"),
        (None, "codex", "m-c"),
        (None, "claude", "m-a"),
        (None, "agy", "m-b"),
    ]
    assert all("weight" not in cfg for _, cfg in opened)

    rows = _telemetry(state_root)
    assert [(r["runner"], r["model"], r["status"]) for r in rows] == [
        ("claude", "m-a", "ok"),
        ("claude", "m-a", "ok"),
        ("agy", "m-b", "ok"),
        ("codex", "m-c", "error"),
        ("claude", "m-a", "ok"),
        ("agy", "m-b", "ok"),
        ("codex", "m-c", "ok"),
        ("claude", "m-a", "error"),
        ("agy", "m-b", "ok"),
    ]


def test_stateless_single_and_batch_sample_per_call_adapt_system_prompt_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picks = iter(
        [
            {"runner": "agy", "model": "m-agy"},
            {"runner": "claude", "model": "m-claude"},
            {"runner": "codex", "model": "m-codex"},
            {"runner": "codex", "model": "m-codex"},
            {"runner": "claude", "model": "m-claude"},
        ]
    )
    monkeypatch.setattr(_stateless, "sample_launch", lambda _dist: next(picks))

    seen: list[tuple[dict[str, Any], str | None, str]] = []
    fail_next_single = [False]

    def _fake_run_once(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        seen.append((dict(h["launch"]), system_prompt, prompt))
        if prompt == "boom" or fail_next_single[0]:
            fail_next_single[0] = False
            raise RuntimeError("transient")
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)

    launch_list = [
        {"runner": "claude", "model": "m-claude", "weight": 1},
        {"runner": "agy", "model": "m-agy", "weight": 1},
        {"runner": "codex", "model": "m-codex", "weight": 1},
    ]

    # Single-call stateless: agy (folds sys), claude (native sys), codex (raises).
    mod_single = _reg(
        monkeypatch,
        "dist_sl_single",
        Plugin(lambda c: "SYS", lambda c: "ASK", lambda c, r: ()),
    )
    state_root = tmp_path / "state" / "agentkit-helper"
    r_single = state_root / "7331" / "sl"
    conf_single: dict[str, Any] = {
        "helper": {
            "sl": {
                "workspace": "empty",
                "stateless": True,
                "launch": launch_list,
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_single, "helper": "sl"}},
    }
    _queue(r_single, "1.json", _ev("s-sl"))
    assert _cli.batch(r_single, conf_single) is True
    _queue(r_single, "2.json", _ev("s-sl"))
    assert _cli.batch(r_single, conf_single) is True
    fail_next_single[0] = True
    _queue(r_single, "3.json", _ev("s-sl"))
    assert _cli.batch(r_single, conf_single) is False

    # Multi-request batch: req 1 picks codex (folds sys), req 2 picks claude and raises.
    mod_batch = _reg(
        monkeypatch,
        "dist_sl_batch",
        Plugin(
            preamble=lambda c: "",
            prompt=lambda c: None,
            handle=lambda c, res: (),
            requests=lambda c: [
                BatchRequest("r1", "BSYS", "P1"),
                BatchRequest("r2", "BSYS2", "boom"),
            ],
        ),
    )
    r_batch = state_root / "7332" / "slb"
    conf_batch: dict[str, Any] = {
        "helper": {
            "slb": {
                "workspace": "empty",
                "stateless": True,
                "launch": launch_list,
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_batch, "helper": "slb"}},
    }
    _queue(r_batch, "1.json", _ev("s-slb"))
    assert _cli.batch(r_batch, conf_batch) is True

    assert seen == [
        ({"runner": "agy", "model": "m-agy"}, None, "SYS\n\nASK"),
        ({"runner": "claude", "model": "m-claude"}, "SYS", "ASK"),
        ({"runner": "codex", "model": "m-codex"}, None, "SYS\n\nASK"),
        ({"runner": "codex", "model": "m-codex"}, None, "BSYS\n\nP1"),
        ({"runner": "claude", "model": "m-claude"}, "BSYS2", "boom"),
    ]
    rows = _telemetry(state_root)
    assert [
        (r["runner"], r["model"], r["status"], r.get("request_key")) for r in rows
    ] == [
        ("agy", "m-agy", "ok", None),
        ("claude", "m-claude", "ok", None),
        ("codex", "m-codex", "error", None),
        ("codex", "m-codex", "ok", "r1"),
        ("claude", "m-claude", "error", "r2"),
    ]


def test_launch_runtime_file_under_20kib_cap() -> None:
    assert Path(__file__).stat().st_size <= 20_480
