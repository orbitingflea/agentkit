"""Tests for multi-round stateless batching, agentkit_helper_control, max_rounds, and max_input_tokens."""

from __future__ import annotations

import json
import logging
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.helper import (
    BatchRequest,
    BatchResult,
    Ctx,
    Plugin,
    Post,
    _agent,
    _cli,
    _config,
    _deliver,
    _launch,
)
from agentkit.helper._root import Root


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Any) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(sid: str = "s-mr", **extra: Any) -> dict[str, Any]:
    return {"event": "Stop", "launch": "t3-thread", "session_id": sid, **extra}


def _queue(root: Path, name: str, ev: dict[str, Any]) -> None:
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / name).write_text(json.dumps(ev), encoding="utf-8")


def _make_inbox(tmp_path: Path) -> tuple[Path, list[str]]:
    log = tmp_path / "inbox.jsonl"
    script = tmp_path / "inbox.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(log)!r}, 'a', encoding='utf-8').write(json.dumps(sys.stdin.read()) + '\\n')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return log, [str(script)]


def _read_telemetry(state_root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line
    ]


class _MoreRequests(NamedTuple):
    requests: tuple[Any, ...]
    agentkit_helper_control: str = "more_requests"


class _SendPosts(NamedTuple):
    posts: tuple[Any, ...]
    agentkit_helper_control: str = "send_posts"


class _RetryBatch(NamedTuple):
    reason: str
    agentkit_helper_control: str = "retry_batch"


def test_config_validation_max_rounds_parallelism_and_max_input_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert _config.helper_max_rounds({}) == 1
    assert _config.helper_max_rounds({"max_rounds": 3}) == 3
    assert _config.helper_request_parallelism({}) == 1
    assert _config.helper_request_parallelism({"request_parallelism": 4}) == 4

    for field, fn in (
        ("max_rounds", _config.helper_max_rounds),
        ("request_parallelism", _config.helper_request_parallelism),
    ):
        for bad in (True, False, 0, -2, "2", 1.5, 2**63):
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                assert fn({field: bad}) == 1
            assert any(f"invalid {field}" in r.getMessage() for r in caplog.records)

    dist_single = _launch.parse_launch_distribution(
        {"runner": "claude", "model": "m", "max_input_tokens": 95_000}
    )
    assert _agent.resolve_max_input_tokens(dist_single, {}) == 95_000

    dist_zero = _launch.parse_launch_distribution(
        {"runner": "claude", "model": "claude-haiku-5-5", "max_input_tokens": 0}
    )
    assert (
        _agent.resolve_max_input_tokens(dist_zero, {"max_input_tokens": 95000}) is None
    )

    dist_multi = _launch.parse_launch_distribution(
        [
            {"runner": "claude", "model": "m1", "max_input_tokens": 120_000},
            {"runner": "agy", "model": "m2", "max_input_tokens": 64_000},
            {"runner": "codex", "model": "m3", "max_input_tokens": 8_000, "weight": 0},
        ]
    )
    assert _agent.resolve_max_input_tokens(dist_multi, {}) == 64_000

    dist_none = _launch.parse_launch_distribution({"runner": "claude", "model": "m"})
    assert _agent.resolve_max_input_tokens(dist_none, {}) is None
    assert (
        _agent.resolve_max_input_tokens(dist_none, {"max_input_tokens": 50_000})
        == 50_000
    )
    assert _config.helper_max_input_tokens({"max_input_tokens": True}) is None


def test_multi_round_stateless_batch_two_waves_and_max_input_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_ctx: list[Ctx] = []
    seen_waves: list[tuple[str, ...]] = []

    class _DuckPlugin(NamedTuple):
        requests: Any
        handle: Any

    def _requests(ctx: Ctx) -> tuple[BatchRequest, ...]:
        seen_ctx.append(ctx)
        return (
            BatchRequest("w0-root", "SYS_ROOT", "P_ROOT"),
            BatchRequest("w0-global", "SYS_GLOBAL", "P_GLOBAL"),
        )

    def _handle(ctx: Ctx, results: tuple[BatchResult, ...]) -> Any:
        keys = tuple(r.key for r in results)
        seen_waves.append(keys)
        if keys[0].startswith("w0-"):
            assert ctx.final_round is False
            return _MoreRequests((BatchRequest("w1-ch1", "SYS_CH1", "P_CH1"),))
        assert ctx.final_round is True
        return (Post(f"done:{','.join(r.record.reply for r in results)}", "tok1"),)

    mod = _reg(monkeypatch, "mr_two_wave", _DuckPlugin(_requests, _handle))

    def _fake_run_once(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            record=SimpleNamespace(
                call_id=f"c-{prompt}",
                status="ok",
                reply=f"reply:{prompt}",
                error_kind=None,
            )
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)
    inbox_log, inbox_cmd = _make_inbox(tmp_path)
    state_root = tmp_path / "state" / "agentkit-helper"
    root = state_root / "7732" / "batch"
    _queue(root, "1.json", _ev("s-two-wave"))
    conf: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "max_rounds": 2,
                "launch": {
                    "runner": "claude",
                    "model": "m",
                    "max_input_tokens": 95_000,
                },
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }

    assert _cli.batch(root, conf) is True
    assert len(seen_ctx) == 1
    assert seen_ctx[0].max_input_tokens == 95_000
    assert seen_ctx[0].delivered_receipts == ()
    assert seen_ctx[0].final_round is False
    assert seen_waves == [("w0-root", "w0-global"), ("w1-ch1",)]
    assert inbox_log.read_text("utf-8").splitlines() == ['"done:reply:P_CH1"']

    rows = _read_telemetry(state_root)
    assert [r["request_key"] for r in rows] == ["w0-root", "w0-global", "w1-ch1"]
    assert rows[1]["slot_wait_ms"] == 0
    assert rows[2]["slot_wait_ms"] == 0


def test_max_rounds_exceeded_final_round_fallback_and_retain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _ok_run(*_a: Any, **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _ok_run)
    inbox_log, inbox_cmd = _make_inbox(tmp_path)

    seen_final: list[bool] = []

    def _deliver_on_final(ctx: Ctx, _results: Any) -> Any:
        seen_final.append(ctx.final_round)
        if not ctx.final_round:
            return _MoreRequests((BatchRequest("w1", None, "P1"),))
        return (Post("delivered-on-final", "fb1"),)

    mod_deliver = _reg(
        monkeypatch,
        "mr_final_deliver",
        Plugin(
            lambda c: "",
            lambda c: None,
            _deliver_on_final,
            requests=lambda c: (BatchRequest("w0", None, "P0"),),
        ),
    )
    state_root = tmp_path / "state" / "agentkit-helper"
    r1 = state_root / "6631" / "batch"
    _queue(r1, "1.json", _ev("s-f1"))
    conf1: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "max_rounds": 2,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_deliver, "helper": "batch"}},
    }
    assert _cli.batch(r1, conf1) is True
    assert seen_final == [False, True]
    assert inbox_log.read_text("utf-8").splitlines() == ['"delivered-on-final"']

    loop_calls: list[bool] = []

    def _always_more(ctx: Ctx, _results: Any) -> Any:
        loop_calls.append(ctx.final_round)
        return _MoreRequests((BatchRequest("next", None, "P"),))

    mod_loop = _reg(
        monkeypatch,
        "mr_final_loop",
        Plugin(
            lambda c: "",
            lambda c: None,
            _always_more,
            requests=lambda c: (BatchRequest("w0", None, "P0"),),
        ),
    )
    r2 = state_root / "6632" / "batch"
    _queue(r2, "1.json", _ev("s-f2"))
    conf2 = {**conf1, "plugin": {"p": {"entry": mod_loop, "helper": "batch"}}}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(r2, conf2) is False
    assert loop_calls == [False, True]
    assert any("max_rounds_exceeded" in r.getMessage() for r in caplog.records)
    st2 = Root(r2).load()
    assert st2["retry_at"] > 0 and st2["crashes"] == {}


def test_retry_batch_control_in_batch_and_single_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _ok_run(*_a: Any, **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _ok_run)
    state_root = tmp_path / "state" / "agentkit-helper"

    mod_b = _reg(
        monkeypatch,
        "mr_retry_batch",
        Plugin(
            lambda c: "",
            lambda c: None,
            lambda c, r: _RetryBatch("partial_scan"),
            requests=lambda c: (BatchRequest("w0", None, "P0"),),
        ),
    )
    rb = state_root / "7262" / "batch"
    _queue(rb, "1.json", _ev("s-rb"))
    conf_b: dict[str, Any] = {
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_b, "helper": "batch"}},
    }
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(rb, conf_b) is False
    assert any("partial_scan" in r.getMessage() for r in caplog.records)
    st_b = Root(rb).load()
    assert st_b["retry_at"] > 0 and st_b["crashes"] == {}

    mod_s = _reg(
        monkeypatch,
        "mr_retry_single",
        Plugin(lambda c: "pre", lambda c: "ask", lambda c, r: _RetryBatch("try_again")),
    )
    rs = state_root / "7273" / "batch"
    _queue(rs, "1.json", _ev("s-rs"))
    conf_s = {**conf_b, "plugin": {"p": {"entry": mod_s, "helper": "batch"}}}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(rs, conf_s) is False
    assert any("try_again" in r.getMessage() for r in caplog.records)
    assert Root(rs).load()["crashes"] == {}

    mod_u = _reg(
        monkeypatch,
        "mr_unsup_single",
        Plugin(
            lambda c: "pre",
            lambda c: "ask",
            lambda c, r: _MoreRequests((BatchRequest("k", None, "p"),)),
        ),
    )
    ru = state_root / "7275" / "batch"
    _queue(ru, "1.json", _ev("s-ru"))
    conf_u = {**conf_b, "plugin": {"p": {"entry": mod_u, "helper": "batch"}}}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(ru, conf_u) is False
    assert any("unsupported control" in r.getMessage() for r in caplog.records)


def test_requests_can_send_saved_posts_without_a_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("no model call is needed to send saved posts")

    monkeypatch.setattr(_agent, "run_once", _no_run)
    seen_receipts: list[tuple[str, ...]] = []
    confirmed: list[str] = []

    def _requests(ctx: Ctx) -> Any:
        seen_receipts.append(ctx.delivered_receipts)
        left = [k for k in ("a", "b") if k not in ctx.delivered_receipts]
        return _SendPosts(
            tuple(
                Post(f"post {k}", key=k, on_delivered=lambda k=k: confirmed.append(k))
                for k in left
            )
        )

    mod = _reg(
        monkeypatch,
        "mr_send_posts",
        Plugin(lambda c: "", lambda c: None, lambda c, r: (), requests=_requests),
    )
    log, inbox = _make_inbox(tmp_path)
    root = tmp_path / "state" / "agentkit-helper" / "7276" / "batch"
    _queue(root, "1.json", _ev("s-sp"))
    conf: dict[str, Any] = {
        "inbox_cmd": inbox,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }

    real_send = _deliver.send

    def _fail_on_b(post: Post, *args: Any, **kwargs: Any) -> Any:
        if post.key == "b":
            raise OSError("inbox is down")
        return real_send(post, *args, **kwargs)

    monkeypatch.setattr(_config, "RETRY_S", 0.0)
    with monkeypatch.context() as broken:
        broken.setattr(_deliver, "send", _fail_on_b)
        assert _cli.batch(root, conf) is False
    assert confirmed == ["a"] and Root(root).queued()

    assert _cli.batch(root, conf) is True
    assert confirmed == ["a", "b"] and not Root(root).queued()
    assert "ran_at" not in Root(root).load()["mark"]
    assert seen_receipts == [(), ("a",)]
    sent = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    assert ["post a" in sent[0], "post b" in sent[1], len(sent)] == [True, True, 2]


def test_saved_posts_keep_the_time_of_the_model_run_that_made_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = SimpleNamespace(call_id="c", status="ok", reply="r", error_kind=None)
    monkeypatch.setattr(
        _agent, "run_once", lambda *a, **k: SimpleNamespace(record=record)
    )
    saved: list[Post] = []

    def _handle(_ctx: Ctx, _results: Any) -> tuple[Post, ...]:
        saved.append(Post("post a", key="a"))
        return tuple(saved)

    mod = _reg(
        monkeypatch,
        "mr_send_after_run",
        Plugin(
            lambda c: "",
            lambda c: None,
            _handle,
            requests=lambda c: (
                _SendPosts(tuple(saved)) if saved else (BatchRequest("q", "s", "p"),)
            ),
        ),
    )
    log, inbox = _make_inbox(tmp_path)
    root = tmp_path / "state" / "agentkit-helper" / "7276" / "batch"
    _queue(root, "1.json", _ev("s-time"))
    conf: dict[str, Any] = {
        "inbox_cmd": inbox,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }
    monkeypatch.setattr(_config, "RETRY_S", 0.0)
    before = time.time()
    with monkeypatch.context() as broken:
        broken.setitem(conf, "inbox_cmd", [sys.executable, "-c", "raise SystemExit(1)"])
        assert _cli.batch(root, conf) is False
    failed = time.time()

    assert _cli.batch(root, conf) is True
    assert len(log.read_text("utf-8").splitlines()) == 1
    assert before <= Root(root).load()["mark"]["ran_at"] <= failed


def test_send_posts_without_posts_keeps_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    malformed: Any = SimpleNamespace(agentkit_helper_control="send_posts")
    mod = _reg(
        monkeypatch,
        "mr_send_nothing",
        Plugin(
            lambda c: "",
            lambda c: None,
            lambda c, r: (),
            requests=lambda c: malformed,
        ),
    )
    root = tmp_path / "state" / "agentkit-helper" / "7277" / "batch"
    _queue(root, "1.json", _ev("s-sn"))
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
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }
    assert _cli.batch(root, conf) is False
    assert "requests failed" in caplog.text and Root(root).queued()
