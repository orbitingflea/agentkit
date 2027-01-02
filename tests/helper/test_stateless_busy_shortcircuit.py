"""Tests for same-launch wave short-circuiting after launch-hook pool exhaustion."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import BatchRequest, BatchResult, Plugin, _agent, _cli, _slots
from agentkit.helper._root import Root
from tests.helper._support import fake_run_once, helper_conf, make_result


def _ev(sid: str = "s-busy") -> dict[str, Any]:
    return {"event": "Stop", "launch": "t3-thread", "session_id": sid}


def _queue(root: Path, ev: dict[str, Any], name: str = "1.json") -> None:
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / name).write_text(json.dumps(ev), encoding="utf-8")


def test_sequential_wave_short_circuits_same_launch_and_preserves_retry_after(
    tree: Any,
    monkeypatch: pytest.MonkeyPatch,
    plugin: Any,
) -> None:
    busy_msg = "launch hook: no_available_account (retry_after_s=45)"
    calls: list[dict[str, Any]] = []
    handled: list[tuple[BatchResult, ...]] = []

    def _reply(
        _h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any
    ) -> SimpleNamespace:
        if prompt == "p0":
            return make_result(call_id="c0", reply="ok-0")
        if prompt == "p1":
            return make_result(
                status="error",
                reply=None,
                error_kind="model_busy",
                error_message=busy_msg,
                call_id="c1",
            )
        raise AssertionError(f"unexpected call after pool exhaustion: {prompt}")

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply, calls=calls))
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: tuple(
                BatchRequest(f"k{i}", None, f"p{i}") for i in range(4)
            ),
        ),
        name="sc_seq_pool_busy",
    )
    root = tree.state_root / "seq-pool-busy" / "batch"
    _queue(root, _ev("s-seq-pool-busy"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=1,
        max_concurrency=1,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
    )

    assert _cli.batch(root, conf) is True
    assert [c["prompt"] for c in calls] == ["p0", "p1"]
    assert len(handled) == 1
    results = handled[0]
    assert [r.key for r in results] == ["k0", "k1", "k2", "k3"]
    assert results[0].record.status == "ok"
    for r in results[1:]:
        assert r.record.status == "error"
        assert r.record.error_kind == "model_busy"
        assert r.record.error_message == busy_msg
    for r in results[2:]:
        assert r.record.ok is False
        assert r.record.duration_ms == 0
        assert r.record.usage is None

    tel = tree.read_telemetry()
    assert [row["request_key"] for row in tel] == ["k0", "k1"]


def test_sequential_all_busy_retains_batch_after_first_busy_call(
    tree: Any, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    calls: list[dict[str, Any]] = []
    handled: list[Any] = []

    def _reply(
        _h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any
    ) -> SimpleNamespace:
        return make_result(
            status="error",
            reply=None,
            error_kind="model_busy",
            error_message="launch hook: no_available_account (retry_after_s=30)",
            call_id=f"c-{prompt}",
        )

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply, calls=calls))
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: tuple(
                BatchRequest(f"k{i}", None, f"p{i}") for i in range(4)
            ),
        ),
        name="sc_seq_all_busy",
    )
    root = tree.state_root / "seq-all-busy" / "batch"
    _queue(root, _ev("s-seq-all-busy"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=1,
        max_concurrency=1,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
    )

    assert _cli.batch(root, conf) is False
    assert [c["prompt"] for c in calls] == ["p0"]
    assert handled == []
    assert Root(root).queued()
    assert [row["request_key"] for row in tree.read_telemetry()] == ["k0"]


def test_parallel_wave_short_circuits_preserves_inflight_and_skips_slot_reacquire(
    tree: Any, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    state_root = tree.state_root
    slots_dir = state_root / "slots"
    busy_msg = "launch hook: no_available_account (retry_after_s=37.5)"
    barrier = threading.Barrier(2, timeout=2.0)
    spare_released_before_inflight_done = [False]
    calls: list[str] = []
    calls_lock = threading.Lock()
    handled: list[tuple[BatchResult, ...]] = []

    orig_try_acquire = _slots.try_acquire_slot
    wave_acquire_count = [0]

    def _counting_try_acquire(d: Path, cap: int) -> Any:
        wave_acquire_count[0] += 1
        return orig_try_acquire(d, cap)

    monkeypatch.setattr(_slots, "try_acquire_slot", _counting_try_acquire)

    def _parallel_run(
        _h: Any,
        _mcp: Any,
        _cwd: Path,
        _tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        with calls_lock:
            calls.append(prompt)
        if prompt not in ("p0", "p1"):
            raise AssertionError(
                f"unstarted request should have short-circuited: {prompt}"
            )
        barrier.wait()
        if prompt == "p1":
            return make_result(
                status="error",
                reply=None,
                error_kind="model_busy",
                error_message=busy_msg,
                call_id="c1",
            )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            probe = orig_try_acquire(slots_dir, 2)
            if probe is not None:
                spare_released_before_inflight_done[0] = True
                probe.release()
                break
            time.sleep(0.01)
        return make_result(call_id="c0", reply="inflight-ok")

    monkeypatch.setattr(_agent, "run_once", _parallel_run)
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: tuple(
                BatchRequest(f"k{i}", None, f"p{i}") for i in range(5)
            ),
        ),
        name="sc_parallel_inflight",
    )
    root = state_root / "par-sc" / "batch"
    _queue(root, _ev("s-par-sc"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=2,
        max_concurrency=2,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
    )

    assert _cli.batch(root, conf) is True
    assert spare_released_before_inflight_done[0] is True
    assert set(calls) == {"p0", "p1"}
    assert wave_acquire_count[0] == 1
    assert len(handled) == 1
    results = handled[0]
    assert [r.key for r in results] == ["k0", "k1", "k2", "k3", "k4"]
    assert results[0].record.status == "ok"
    assert results[0].record.reply == "inflight-ok"
    for r in results[1:]:
        assert r.record.status == "error"
        assert r.record.error_kind == "model_busy"
        assert r.record.error_message == busy_msg
    assert {row["request_key"] for row in tree.read_telemetry()} == {"k0", "k1"}


@pytest.mark.parametrize("parallelism", [1, 2])
def test_mixed_model_runner_and_lane_do_not_short_circuit_other_launches(
    tree: Any,
    monkeypatch: pytest.MonkeyPatch,
    plugin: Any,
    parallelism: int,
) -> None:
    busy_msg = "launch hook: no_available_account (retry_after_s=42)"
    calls: list[str] = []
    calls_lock = threading.Lock()
    handled: list[tuple[BatchResult, ...]] = []
    c0_started = threading.Event()

    def _reply(
        _h: Any,
        _mcp: Any,
        _cwd: Path,
        _tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        with calls_lock:
            calls.append(prompt)
        if prompt == "a0":
            return make_result(
                status="error",
                reply=None,
                error_kind="model_busy",
                error_message=busy_msg,
                call_id="c-a0",
            )
        if prompt == "c0":
            c0_started.set()
        elif prompt == "b0" and parallelism > 1:
            assert c0_started.wait(timeout=2.0)
        return make_result(call_id=f"c-{prompt}", reply=f"ok:{prompt}")

    monkeypatch.setattr(_agent, "run_once", _reply)
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: (
                BatchRequest("a0", None, "a0"),
                BatchRequest("b0", None, "b0", launch="opus"),
                BatchRequest("a1", None, "a1"),
                BatchRequest("c0", None, "c0", launch="codex"),
                BatchRequest("d0", None, "d0", launch="long_lane"),
            ),
        ),
        name=f"sc_mixed_{parallelism}",
    )
    root = tree.state_root / f"mixed-{parallelism}" / "batch"
    _queue(root, _ev(f"s-mixed-{parallelism}"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=parallelism,
        max_concurrency=parallelism,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
        request_launches={
            "opus": {"runner": "claude", "model": "claude-opus-5-6"},
            "codex": {"runner": "codex", "model": "claude-haiku-5-5"},
            "long_lane": {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "lane": "long",
            },
        },
    )

    assert _cli.batch(root, conf) is True
    assert "a1" not in calls
    assert set(calls) == {"a0", "b0", "c0", "d0"}
    by_key = {r.key: r.record for r in handled[0]}
    assert [r.key for r in handled[0]] == ["a0", "b0", "a1", "c0", "d0"]
    assert by_key["b0"].status == "ok" and by_key["b0"].reply == "ok:b0"
    assert by_key["c0"].status == "ok" and by_key["c0"].reply == "ok:c0"
    assert by_key["d0"].status == "ok" and by_key["d0"].reply == "ok:d0"
    assert by_key["a1"].status == "error"
    assert by_key["a1"].error_kind == "model_busy"
    assert by_key["a1"].error_message == busy_msg


@pytest.mark.parametrize(
    ("launch", "first_error", "first_msg"),
    [
        ({"model": "m"}, "model_busy", "launch hook: no_available_account"),
        (
            {"runner": "", "model": "m"},
            "model_busy",
            "launch hook: no_available_account",
        ),
        (
            {"runner": "claude", "model": "claude-haiku-5-5", "lane": ""},
            "model_busy",
            "launch hook: no_available_account",
        ),
        (
            {"runner": "claude", "model": "claude-haiku-5-5"},
            "model_busy",
            "529 overloaded_error",
        ),
        (
            {"runner": "claude", "model": "claude-haiku-5-5"},
            "quota_exhausted",
            "usage limit reached for account",
        ),
        ({"runner": "claude", "model": "claude-haiku-5-5"}, "timed_out", "timed_out"),
        (
            {"runner": "claude", "model": "claude-haiku-5-5"},
            "input_too_large",
            "input_too_large",
        ),
    ],
)
def test_non_pool_errors_and_invalid_launches_do_not_short_circuit(
    tree: Any,
    monkeypatch: pytest.MonkeyPatch,
    plugin: Any,
    launch: dict[str, Any],
    first_error: str,
    first_msg: str,
) -> None:
    calls: list[dict[str, Any]] = []
    handled: list[tuple[BatchResult, ...]] = []

    def _reply(
        _h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any
    ) -> SimpleNamespace:
        if prompt == "p0":
            return make_result(
                status="error",
                reply=None,
                error_kind=first_error,
                error_message=first_msg,
                call_id="c0",
            )
        return make_result(call_id="c1", reply="ok-1")

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply, calls=calls))
    slug = f"{launch.get('runner', 'none')}_{launch.get('lane', 'd')}_{first_error}_{len(first_msg)}"
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: (
                BatchRequest("k0", None, "p0"),
                BatchRequest("k1", None, "p1"),
            ),
        ),
        name=f"sc_no_{slug}",
    )
    root = tree.state_root / f"no-{slug}" / "batch"
    _queue(root, _ev(f"s-no-{slug}"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=1,
        max_concurrency=1,
        launch=launch,
    )

    assert _cli.batch(root, conf) is True
    assert [c["prompt"] for c in calls] == ["p0", "p1"]
    assert handled[0][1].record.status == "ok"


def test_default_lane_matches_explicit_call_lane_and_env_overrides_opt_out(
    tree: Any, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    busy_msg = "launch hook: no_available_account (retry_after_s=45)"
    calls: list[str] = []
    handled: list[tuple[BatchResult, ...]] = []

    def _reply(
        _h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any
    ) -> SimpleNamespace:
        calls.append(prompt)
        if prompt == "default_busy":
            return make_result(
                status="error",
                reply=None,
                error_kind="model_busy",
                error_message=busy_msg,
                call_id="c0",
            )
        return make_result(call_id=f"c-{prompt}", reply=f"ok:{prompt}")

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply))
    mod = plugin.register(
        Plugin(
            lambda _c: "",
            lambda _c: None,
            lambda _c, res: (handled.append(res), ())[1],
            requests=lambda _c: (
                BatchRequest("k0", None, "default_busy"),
                BatchRequest("k1", None, "explicit_call", launch="explicit_call"),
                BatchRequest("k2", None, "custom_env", launch="custom_env"),
                BatchRequest("k3", None, "custom_secret", launch="custom_secret"),
                BatchRequest("k4", None, "custom_bin", launch="custom_bin"),
            ),
        ),
        name="sc_lane_and_env_opt_out",
    )
    root = tree.state_root / "lane-env" / "batch"
    _queue(root, _ev("s-lane-env"))
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        request_parallelism=1,
        max_concurrency=1,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
        request_launches={
            "explicit_call": {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "lane": "call",
            },
            "custom_env": {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "extra_env": {"AGENT_LAUNCH_HOOK": "/alt/hook"},
            },
            "custom_secret": {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "secret_env": ["ALT_API_KEY"],
            },
            "custom_bin": {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "binary_path": "/opt/alt/claude",
            },
        },
    )

    assert _cli.batch(root, conf) is True
    assert calls == ["default_busy", "custom_env", "custom_secret", "custom_bin"]
    by_key = {r.key: r.record for r in handled[0]}
    assert by_key["k1"].status == "error"
    assert by_key["k1"].error_kind == "model_busy"
    assert by_key["k1"].error_message == busy_msg
    for key in ("k2", "k3", "k4"):
        assert by_key[key].status == "ok"
