"""Tests for two-state post-slot coalescing in batch() (agentkit-helper#103, #91)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import BatchRequest, Plugin, _agent, _cli, _slots
from agentkit.helper._root import Root


def _event(
    *,
    session_id: str = "s1",
    event: str = "Stop",
    launch: str = "interactive-cli",
    transcript_path: str | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "event": event,
        "launch": launch,
        "transcript_path": transcript_path,
    }


def _register_plugin(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Plugin) -> str:
    mod = ModuleType(name)
    mod.PLUGIN = plugin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _conf(
    mod: str,
    *,
    workspace: str = "empty",
    stateless: bool = False,
    max_concurrency: int = 1,
) -> dict[str, Any]:
    helper: dict[str, Any] = {
        "workspace": workspace,
        "launch": {"model": "m"},
        "launches": ["interactive-cli"],
        "when": [{"events": ["Stop", "UserPromptSubmit"]}],
    }
    if stateless:
        helper["stateless"] = True
    return {
        "max_concurrency": max_concurrency,
        "helper": {"light": helper},
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }


def _queue_file(
    state_root: Path,
    sid: str,
    name: str,
    payload: dict[str, Any] | str,
    helper: str = "light",
) -> Path:
    root = state_root / sid.encode().hex() / helper
    (root / "queue").mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (root / "queue" / name).write_text(text, encoding="utf-8")
    return root


def _read_telemetry(state_root: Path) -> list[dict[str, Any]]:
    assert not (state_root / "concurrency.jsonl").exists()
    return [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line
    ]


def test_event_arriving_during_slot_wait_coalesces_into_single_turn_and_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    tr = tmp_path / "session.jsonl"
    tr.write_text('{"role":"user","content":"line-one"}\n', encoding="utf-8")

    seen_events: list[tuple[str, ...]] = []
    seen_deltas: list[str] = []

    def _prompt(ctx: Any) -> str:
        seen_events.append(tuple(ev["event"] for ev in ctx.events))
        seen_deltas.append(ctx.cursor.delta if ctx.cursor is not None else "")
        return "go"

    mod = _register_plugin(
        monkeypatch,
        "fake_coalesce_stateful",
        Plugin(lambda _ctx: "pre", _prompt, lambda _ctx, _rec: ()),
    )
    conf = _conf(mod, workspace="transcript", max_concurrency=1)
    root = _queue_file(
        state_root,
        "s-coalesce",
        "1.1.aaaaaaaa.json",
        _event(session_id="s-coalesce", event="Stop", transcript_path=str(tr)),
    )

    turn_calls: list[int] = []

    def _open(*_a: Any, **_kw: Any) -> Any:
        def _turn(_prompt_text: str) -> SimpleNamespace:
            turn_calls.append(1)
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

        return SimpleNamespace(session_id="llm-1", turn=_turn)

    monkeypatch.setattr(_agent, "open_session", _open)

    held = _slots.acquire_slot_blocking(state_root / "slots", 1, poll_interval=0.01)
    waiting = threading.Event()
    real_acquire = _slots.acquire_slot_blocking

    def _signaling_acquire(
        slots_dir: Path, cap: int, *, poll_interval: float = 0.25
    ) -> _slots.SlotLease:
        waiting.set()
        return real_acquire(slots_dir, cap, poll_interval=0.02)

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _signaling_acquire)

    t = threading.Thread(target=_cli.run, args=(root, conf))
    t.start()
    try:
        assert waiting.wait(timeout=5.0)
        time.sleep(0.05)
        with open(tr, "a", encoding="utf-8") as fh:
            fh.write('{"role":"user","content":"line-two"}\n')
        _queue_file(
            state_root,
            "s-coalesce",
            "2.1.bbbbbbbb.json",
            _event(
                session_id="s-coalesce",
                event="UserPromptSubmit",
                transcript_path=str(tr),
            ),
        )
    finally:
        held.release()
    t.join(timeout=5.0)

    assert len(turn_calls) == 1
    assert seen_events == [("Stop", "UserPromptSubmit")]
    assert len(seen_deltas) == 1
    assert "line-one" in seen_deltas[0] and "line-two" in seen_deltas[0]
    assert list((root / "queue").glob("*.json")) == []
    assert Root(root).load()["mark"]["cursor"]["byte_offset"] == tr.stat().st_size
    rows = _read_telemetry(state_root)
    assert len(rows) == 1
    assert rows[0]["slot"] == 0
    assert rows[0]["slot_wait_ms"] > 0


def test_stateless_batch_coalesces_events_arriving_during_slot_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    seen_events: list[tuple[str, ...]] = []

    def _requests(ctx: Any) -> tuple[BatchRequest, ...]:
        seen_events.append(tuple(ev["event"] for ev in ctx.events))
        return (BatchRequest(key="k1", system_prompt="sys", prompt="go"),)

    mod = _register_plugin(
        monkeypatch,
        "fake_coalesce_stateless",
        Plugin(
            lambda _ctx: "pre",
            lambda _ctx: None,
            lambda _ctx, _rec: (),
            requests=_requests,
        ),
    )
    conf = _conf(mod, workspace="empty", stateless=True, max_concurrency=1)
    root = _queue_file(
        state_root,
        "s-stateless",
        "1.1.aaaaaaaa.json",
        _event(session_id="s-stateless", event="Stop"),
    )

    run_once_calls: list[int] = []

    def _run_once(*_a: Any, **_kw: Any) -> SimpleNamespace:
        run_once_calls.append(1)
        return SimpleNamespace(record=SimpleNamespace(status="ok", reply="ok"))

    monkeypatch.setattr(_agent, "run_once", _run_once)

    real_acquire = _slots.acquire_slot_blocking

    def _inject_during_wait(
        slots_dir: Path, cap: int, *, poll_interval: float = 0.25
    ) -> _slots.SlotLease:
        _queue_file(
            state_root,
            "s-stateless",
            "2.1.bbbbbbbb.json",
            _event(session_id="s-stateless", event="UserPromptSubmit"),
        )
        return real_acquire(slots_dir, cap, poll_interval=poll_interval)

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _inject_during_wait)

    assert _cli.batch(root, conf, slot_poll_interval=0.02) is True
    assert len(run_once_calls) == 1
    assert seen_events == [("Stop", "UserPromptSubmit")]
    assert list((root / "queue").glob("*.json")) == []


def test_empty_queue_after_slot_wait_releases_slot_without_telemetry_or_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    mod = _register_plugin(
        monkeypatch,
        "fake_empty_post",
        Plugin(lambda _ctx: "pre", lambda _ctx: "go", lambda _ctx, _rec: ()),
    )
    conf = _conf(mod, max_concurrency=1)
    root = _queue_file(
        state_root,
        "s-empty-post",
        "1.1.aaaaaaaa.json",
        _event(session_id="s-empty-post"),
    )
    real_acquire = _slots.acquire_slot_blocking

    def _delete_during_wait(
        slots_dir: Path, cap: int, *, poll_interval: float = 0.25
    ) -> _slots.SlotLease:
        (root / "queue" / "1.1.aaaaaaaa.json").unlink()
        return real_acquire(slots_dir, cap, poll_interval=poll_interval)

    open_called: list[int] = []
    monkeypatch.setattr(_slots, "acquire_slot_blocking", _delete_during_wait)
    monkeypatch.setattr(
        _agent,
        "open_session",
        lambda *_a, **_kw: open_called.append(1),
    )

    assert _cli.batch(root, conf, slot_poll_interval=0.02) is False
    assert open_called == []
    assert _read_telemetry(state_root) == []
    assert Root(root).load()["crashes"] == {}
    probe = real_acquire(state_root / "slots", 1, poll_interval=0.01)
    probe.release()


def test_retry_at_and_malformed_post_slot_handling_and_crash_counters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = _register_plugin(
        monkeypatch,
        "fake_post_checks",
        Plugin(lambda _ctx: "pre", lambda _ctx: "go", lambda _ctx, _rec: ()),
    )
    conf = _conf(mod, max_concurrency=1)

    # 1. retry_at > now after slot wait -> releases slot without running or bumping crashes.
    r_retry = _queue_file(
        state_root,
        "s-retry-post",
        "1.1.aaaaaaaa.json",
        _event(session_id="s-retry-post"),
    )
    st = Root(r_retry).load()
    st["retry_at"] = clock[0] - 1.0
    Root(r_retry).save(st)

    real_acquire = _slots.acquire_slot_blocking

    def _rewind_clock(
        slots_dir: Path, cap: int, *, poll_interval: float = 0.25
    ) -> _slots.SlotLease:
        clock[0] -= 10.0
        return real_acquire(slots_dir, cap, poll_interval=poll_interval)

    retry_open_called: list[int] = []
    monkeypatch.setattr(_slots, "acquire_slot_blocking", _rewind_clock)
    monkeypatch.setattr(
        _agent, "open_session", lambda *_a, **_kw: retry_open_called.append(1)
    )
    assert _cli.batch(r_retry, conf, slot_poll_interval=0.02) is False
    assert retry_open_called == []
    assert Root(r_retry).load()["crashes"] == {}
    assert _read_telemetry(state_root) == []
    probe = real_acquire(state_root / "slots", 1, poll_interval=0.01)
    probe.release()

    # 2. Newly arrived malformed file is quarantined; valid arrival gets crash counter bumped.
    clock[0] = 1_000_100.0
    r_mix = _queue_file(
        state_root,
        "s-mix-post",
        "1.1.aaaaaaaa.json",
        _event(session_id="s-mix-post", event="Stop"),
    )
    observed_crashes: list[dict[str, int]] = []

    def _inject_mix(
        slots_dir: Path, cap: int, *, poll_interval: float = 0.25
    ) -> _slots.SlotLease:
        _queue_file(state_root, "s-mix-post", "2.1.bad00000.json", "{not-json")
        _queue_file(
            state_root,
            "s-mix-post",
            "3.1.cccccccc.json",
            _event(session_id="s-mix-post", event="UserPromptSubmit"),
        )
        return real_acquire(slots_dir, cap, poll_interval=poll_interval)

    def _open_capture(*_a: Any, **_kw: Any) -> Any:
        observed_crashes.append(dict(Root(r_mix).load()["crashes"]))

        def _turn(_prompt: str) -> SimpleNamespace:
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

        return SimpleNamespace(session_id="llm-mix", turn=_turn)

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _inject_mix)
    monkeypatch.setattr(_agent, "open_session", _open_capture)
    assert _cli.batch(r_mix, conf, slot_poll_interval=0.02) is True
    assert [p.name for p in (r_mix / "queue").glob("*.dead")] == ["2.1.bad00000.dead"]
    assert observed_crashes == [{"1.1.aaaaaaaa.json": 1, "3.1.cccccccc.json": 1}]
    assert list((r_mix / "queue").glob("*.json")) == []


def test_pre_slot_ineligible_paths_do_not_call_batch_acquire_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    mod = _register_plugin(
        monkeypatch,
        "fake_preslot_direct",
        Plugin(lambda _ctx: "pre", lambda _ctx: "go", lambda _ctx, _rec: ()),
    )
    conf = _conf(mod, max_concurrency=1)
    slot_calls: list[int] = []

    def _fail_acquire(*_a: Any, **_kw: Any) -> _slots.SlotLease:
        slot_calls.append(1)
        raise AssertionError("acquire_slot_blocking must not be called")

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _fail_acquire)

    r_bad = _queue_file(state_root, "s-pre-bad", "1.1.aaaaaaaa.json", "{bad")
    assert _cli.batch(r_bad, conf) is False
    assert [p.name for p in (r_bad / "queue").glob("*.dead")] == ["1.1.aaaaaaaa.dead"]

    r_empty = state_root / b"s-pre-empty".hex() / "light"
    (r_empty / "queue").mkdir(parents=True)
    assert _cli.batch(r_empty, conf) is False

    r_retry = _queue_file(
        state_root, "s-pre-retry", "1.1.aaaaaaaa.json", _event(session_id="s-pre-retry")
    )
    st = Root(r_retry).load()
    st["retry_at"] = time.time() + 30.0
    Root(r_retry).save(st)
    assert _cli.batch(r_retry, conf) is False

    assert slot_calls == []
