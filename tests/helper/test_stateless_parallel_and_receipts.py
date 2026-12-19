"""Tests for try-only request_parallelism, spare slot release, and delivered_receipts reconciliation."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import (
    BatchRequest,
    Ctx,
    Plugin,
    Post,
    _agent,
    _cli,
    _config,
    _slots,
)
from agentkit.helper._reply import delivered_receipts_for
from agentkit.helper._root import Root


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Any) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(sid: str = "s-pr", **extra: Any) -> dict[str, Any]:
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


def test_try_acquire_slot_nonblocking_and_unlimited(tmp_path: Path) -> None:
    unlimited_dir = tmp_path / "unlimited"
    lease_u = _slots.try_acquire_slot(unlimited_dir, 0)
    assert lease_u is not None and lease_u.slot == -1 and lease_u.cap == 0
    assert not unlimited_dir.exists()

    slots_dir = tmp_path / "slots"
    l0 = _slots.try_acquire_slot(slots_dir, 2)
    l1 = _slots.try_acquire_slot(slots_dir, 2)
    assert l0 is not None and l1 is not None
    assert {l0.slot, l1.slot} == {0, 1}

    t0 = time.monotonic()
    l2 = _slots.try_acquire_slot(slots_dir, 2)
    assert l2 is None
    assert time.monotonic() - t0 < 0.2

    l1.release()
    l3 = _slots.try_acquire_slot(slots_dir, 2)
    assert l3 is not None and l3.slot == l1.slot
    l3.release()
    l0.release()

    bad_dir = tmp_path / "not_a_dir"
    bad_dir.write_text("x", encoding="utf-8")
    assert _slots.try_acquire_slot(bad_dir, 2) is None


def test_request_parallelism_try_only_slots_early_release_and_busy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    slots_dir = state_root / "slots"

    barrier = threading.Barrier(2, timeout=2.0)
    spare_released_before_slow_done = [False]
    handled_keys: list[tuple[str, ...]] = []

    mod_par = _reg(
        monkeypatch,
        "mr_parallel",
        Plugin(
            lambda c: "",
            lambda c: None,
            lambda c, res: (handled_keys.append(tuple(r.key for r in res)), ())[1],
            requests=lambda c: (
                BatchRequest("slow", None, "slow"),
                BatchRequest("fast", None, "fast"),
            ),
        ),
    )

    def _parallel_run(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        barrier.wait()
        if prompt == "fast":
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="fast", error_kind=None)
            )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            probe = _slots.try_acquire_slot(slots_dir, 2)
            if probe is not None:
                spare_released_before_slow_done[0] = True
                probe.release()
                break
            time.sleep(0.01)
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="slow", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _parallel_run)
    r_par = state_root / "706172" / "batch"
    _queue(r_par, "1.json", _ev("s-par"))
    conf_par: dict[str, Any] = {
        "max_concurrency": 2,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "request_parallelism": 2,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod_par, "helper": "batch"}},
    }
    assert _cli.batch(r_par, conf_par) is True
    assert spare_released_before_slow_done[0] is True
    assert handled_keys == [("slow", "fast")]
    tel = _read_telemetry(state_root)
    assert {r["slot"] for r in tel} == {0, 1}

    seq_order: list[str] = []

    def _seq_run(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        seq_order.append(prompt)
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply=prompt, error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _seq_run)
    r_busy = state_root / "627573" / "batch"
    _queue(r_busy, "1.json", _ev("s-busy"))
    conf_busy = {**conf_par, "max_concurrency": 1}
    assert _cli.batch(r_busy, conf_busy) is True
    assert seq_order == ["slow", "fast"]


def test_delivered_receipts_reconciliation_and_bounded_recent_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    inbox_log, inbox_cmd = _make_inbox(tmp_path)

    llm_calls = 0
    seen_receipts: list[tuple[str, ...]] = []
    reconciled: list[str] = []
    pending: set[str] = set()
    fail_cb_once = [True]

    def _requests(ctx: Ctx) -> tuple[BatchRequest, ...]:
        seen_receipts.append(ctx.delivered_receipts)
        for tok in list(pending):
            if tok in ctx.delivered_receipts:
                pending.remove(tok)
                reconciled.append(tok)
                return ()
        return (BatchRequest("w0", None, "run"),)

    def _handle(ctx: Ctx, _results: Any) -> tuple[Post, ...]:
        tok = f"tok-{ctx.events[-1]['turn']}"
        pending.add(tok)

        def _on_delivered() -> None:
            if fail_cb_once[0]:
                fail_cb_once[0] = False
                raise RuntimeError("crash before on_delivered")
            pending.discard(tok)

        return (Post(f"body:{tok}", key=tok, on_delivered=_on_delivered),)

    def _fake_run(*_a: Any, **_kw: Any) -> SimpleNamespace:
        nonlocal llm_calls
        llm_calls += 1
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="ok", error_kind=None)
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run)
    mod = _reg(
        monkeypatch,
        "mr_receipt_plugin",
        Plugin(lambda c: "", lambda c: None, _handle, requests=_requests),
    )
    state_root = tmp_path / "state" / "agentkit-helper"
    root = state_root / "726563" / "batch"
    conf: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"mem": {"entry": mod, "helper": "batch"}},
    }

    _queue(root, "1.json", _ev("s-rec", turn=1))
    assert _cli.batch(root, conf) is False
    assert llm_calls == 1
    assert inbox_log.read_text("utf-8").splitlines() == ['"body:tok-1"']
    st_mid = Root(root).load()
    assert "mem:tok-1" in st_mid["delivered"]
    assert "mem:tok-1" in st_mid["posted"]
    assert "recent_receipts" not in st_mid

    clock[0] += _config.RETRY_S + 1.0
    assert _cli.batch(root, conf) is True
    assert llm_calls == 1
    assert reconciled == ["tok-1"]
    assert inbox_log.read_text("utf-8").splitlines() == ['"body:tok-1"']

    st_committed = Root(root).load()
    assert st_committed["delivered"] == []
    assert "mem:tok-1" in st_committed["posted"]

    _queue(root, "2.json", _ev("s-rec", turn=2))
    assert _cli.batch(root, conf) is True
    assert seen_receipts[-1] == ("tok-1",)

    for i in range(3, 43):
        clock[0] += 1.0
        _queue(root, f"{i:03d}.json", _ev("s-rec", turn=i))
        assert _cli.batch(root, conf) is True
    st_ring = Root(root).load()
    recent = delivered_receipts_for(st_ring, "mem")
    assert len(recent) == 32
    assert recent[0] == "tok-11"
    assert recent[-1] == "tok-42"

    raw = json.loads((root / "state.json").read_text("utf-8"))
    raw["posted"] = {
        **{f"other:x{i}": clock[0] - 100 + i for i in range(40)},
        "mem:k1": clock[0] - 20,
        "mem:k2": clock[0] - 10,
    }
    raw["delivered"] = ["mem:k3", "mem:#0", "mem:#12", "other:z1"]
    (root / "state.json").write_text(json.dumps(raw), encoding="utf-8")
    loaded = Root(root).load()
    assert delivered_receipts_for(loaded, "mem") == ("k1", "k2", "k3")
    assert all(not k.startswith("k") for k in delivered_receipts_for(loaded, "other"))


def test_retry_batch_control_and_explicit_zero_token_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from dataclasses import dataclass
    from types import SimpleNamespace

    from agentkit.helper import Ctx, Plugin, _agent, _reply
    from agentkit.helper._launch import parse_launch_distribution

    @dataclass(frozen=True)
    class _Retry:
        reason: str = "upstream busy"
        agentkit_helper_control: str = "retry_batch"

    p_retry = Plugin(lambda _c: "", lambda _c: "go", lambda _c, _r: _Retry())
    p_ok = Plugin(lambda _c: "", lambda _c: "go", lambda _c, _r: ())
    p_fail = Plugin(
        lambda _c: "",
        lambda _c: "go",
        lambda _c, _r: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    ctx = Ctx((), None, {})
    handled = ["sibling"]
    failed: list[str] = []
    log = logging.getLogger("test_retry_ctrl")
    with caplog.at_level(logging.INFO, logger="test_retry_ctrl"):
        err, is_retry = _reply.route_reply(
            [("p1", {}, p_retry, "", "go", ctx)],
            SimpleNamespace(reply="ok"),
            lambda _n, _p: None,
            handled,
            failed,
            log,
        )
    assert err == "upstream busy" and is_retry is True
    assert failed == []

    handled_m: list[str] = []
    failed_m: list[str] = []
    with caplog.at_level(logging.INFO, logger="test_retry_ctrl"):
        err_m, is_retry_m = _reply.route_reply(
            [
                ("p1", {}, p_retry, "", "go", ctx),
                ("p2", {}, p_ok, "", "go", ctx),
                ("p3", {}, p_fail, "", "go", ctx),
            ],
            SimpleNamespace(reply='{"p1": "x", "p2": "y", "p3": "z"}'),
            lambda _n, _p: None,
            handled_m,
            failed_m,
            log,
        )
    assert err_m == "upstream busy" and is_retry_m is True
    assert failed_m == ["p3"]
    assert handled_m == ["p2"]
    assert "upstream busy" in caplog.text

    dist = parse_launch_distribution(
        {"runner": "claude", "model": "claude-haiku-5-5", "max_input_tokens": 0}
    )
    assert _agent.resolve_max_input_tokens(dist, {"max_input_tokens": 95000}) is None


def test_retry_batch_preserves_handled_siblings_without_burning_max_tries(
    tmp_path: Path,
) -> None:
    import logging
    from dataclasses import dataclass
    from types import SimpleNamespace

    from agentkit.helper import Ctx, Plugin, _batch, _config
    from agentkit.helper._launch import parse_launch_distribution
    from agentkit.helper._root import Root

    @dataclass(frozen=True)
    class _Retry:
        reason: str = "upstream busy"
        agentkit_helper_control: str = "retry_batch"

    root_dir = tmp_path / "r"
    (root_dir / "queue").mkdir(parents=True)
    qfile = root_dir / "queue" / "1.json"
    qfile.write_text("{}", encoding="utf-8")
    root = Root(root_dir)
    dist = parse_launch_distribution({"runner": "claude", "model": "claude-haiku-5-5"})
    lease: Any = SimpleNamespace(slot=None, wait_ms=0)
    state = root.load()
    state["partial_tries"] = _config.MAX_TRIES - 1
    root.save(state)
    batch = _batch.Batch(
        root=root,
        conf={},
        helper={"stateless": True},
        dist=dist,
        mcp={},
        cwd=tmp_path,
        files=[qfile],
        events=({"session_id": "s1"},),
        transcript=None,
        committed_seen=0,
        continuing=False,
        plugins=[],
        bound_count=3,
        failed_plugins=[],
        handled_plugins=[],
        partial_tries=_config.MAX_TRIES - 1,
        lease=lease,
        turns=[],
        now=100.0,
        log=logging.getLogger("test_retry_batch_partial"),
        _state=root.load(),
        _prior_crashes={},
        _partial_turn=None,
    )
    p_retry = Plugin(lambda _c: "", lambda _c: "go", lambda _c, _r: _Retry())
    p_ok = Plugin(lambda _c: "", lambda _c: "go", lambda _c, _r: ())
    p_fail = Plugin(
        lambda _c: "",
        lambda _c: "go",
        lambda _c, _r: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    ctx = Ctx((), None, {})
    ok = batch.finish_turn(
        [
            ("p1", {}, p_retry, "", "go", ctx),
            ("p2", {}, p_ok, "", "go", ctx),
            ("p3", {}, p_fail, "", "go", ctx),
        ],
        SimpleNamespace(reply='{"p1": "x", "p2": "y", "p3": "z"}'),
        cur_val=None,
        talk=None,
        ran_at=100.0,
    )
    assert ok is False
    assert qfile.is_file()
    saved = root.load()
    assert saved["handled_plugins"] == ["p2"]
    assert saved["handled_for"] == ["1.json"]
    assert saved["partial_tries"] == _config.MAX_TRIES - 1

    # Single active retry_batch with an already-handled sibling preserves partial state.
    batch2 = _batch.Batch(
        root=root,
        conf={},
        helper={"stateless": True},
        dist=dist,
        mcp={},
        cwd=tmp_path,
        files=[qfile],
        events=({"session_id": "s1"},),
        transcript=None,
        committed_seen=0,
        continuing=False,
        plugins=[],
        bound_count=2,
        failed_plugins=[],
        handled_plugins=["p2"],
        partial_tries=0,
        lease=lease,
        turns=[],
        now=101.0,
        log=logging.getLogger("test_retry_batch_single"),
        _state=root.load(),
        _prior_crashes={},
        _partial_turn=None,
    )
    ok2 = batch2.finish_turn(
        [("p1", {}, p_retry, "", "go", ctx)],
        SimpleNamespace(reply="x"),
        cur_val=None,
        talk=None,
        ran_at=101.0,
    )
    assert ok2 is False
    saved2 = root.load()
    assert saved2["handled_plugins"] == ["p2"]
    assert saved2["handled_for"] == ["1.json"]
    assert saved2.get("partial_tries", 0) == 0
