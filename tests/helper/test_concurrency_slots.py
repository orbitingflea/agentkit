"""End-to-end tests for global concurrency slots and telemetry in agentkit-helper."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli, _config, _slots
from agentkit.helper._root import Root

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _empty_conf(
    mod: str,
    *,
    max_concurrency: int | None = None,
    extra_plugins: dict[str, str] | None = None,
) -> dict[str, Any]:
    plugins = {"p": {"entry": mod, "helper": "light"}}
    if extra_plugins:
        for pname, pmod in extra_plugins.items():
            plugins[pname] = {"entry": pmod, "helper": "light"}
    conf: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": plugins,
    }
    if max_concurrency is not None:
        conf["max_concurrency"] = max_concurrency
    return conf


def _queue_one(
    state_root: Path,
    sid: str,
    helper: str = "light",
    *,
    payload: str | None = None,
    name: str = "1.1.aaaaaaaa.json",
) -> Path:
    root = state_root / sid.encode().hex() / helper
    (root / "queue").mkdir(parents=True, exist_ok=True)
    text = payload if payload is not None else json.dumps(_event(session_id=sid))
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


def test_pre_slot_paths_do_not_wait_on_full_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    lease = _slots.acquire_slot_blocking(state_root / "slots", 1)
    real_acquire = _slots.acquire_slot_blocking
    slot_calls: list[int] = []

    def _spy_acquire(*args: Any, **kwargs: Any) -> _slots.SlotLease:
        slot_calls.append(1)
        return real_acquire(*args, **kwargs)

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _spy_acquire)
    try:
        mod = _register_plugin(
            monkeypatch,
            "fake_preslot",
            Plugin(lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()),
        )
        conf = _empty_conf(mod, max_concurrency=1)

        # 1. Malformed queue file quarantined without waiting on slot.
        r_bad = _queue_one(state_root, "s-bad", payload="{not-json")
        assert _cli.batch(r_bad, conf, slot_poll_interval=0.5) is False
        assert [p.name for p in (r_bad / "queue").glob("*.dead")] == [
            "1.1.aaaaaaaa.dead"
        ]

        # 2. Empty queue returns immediately without waiting on slot.
        r_empty = state_root / b"s-empty".hex() / "light"
        (r_empty / "queue").mkdir(parents=True)
        assert _cli.batch(r_empty, conf, slot_poll_interval=0.5) is False

        # 3. Backoff retry_at > now returns immediately without waiting on slot.
        r_retry = _queue_one(state_root, "s-retry")
        st = Root(r_retry).load()
        st["retry_at"] = time.time() + 30.0
        Root(r_retry).save(st)
        assert _cli.batch(r_retry, conf, slot_poll_interval=0.5) is False
        assert slot_calls == []
        assert _read_telemetry(state_root) == []
    finally:
        lease.release()


def test_no_llm_turn_paths_release_slot_and_write_no_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    mod_quiet = _register_plugin(
        monkeypatch,
        "fake_quiet",
        Plugin(lambda ctx: "pre", lambda ctx: None, lambda ctx, rec: ()),
    )

    # Missing helper.
    r_miss = _queue_one(state_root, "s-miss", helper="missing")
    assert _cli.batch(r_miss, {"max_concurrency": 1}) is False

    # Zero active plugin prompt.
    r_quiet = _queue_one(state_root, "s-quiet")
    assert _cli.batch(r_quiet, _empty_conf(mod_quiet, max_concurrency=1)) is True

    # Missing transcript for transcript helper.
    r_tx = _queue_one(
        state_root,
        "s-tx",
        payload=json.dumps(
            _event(session_id="s-tx", transcript_path=str(tmp_path / "missing.jsonl"))
        ),
    )
    tx_conf = _empty_conf(mod_quiet, max_concurrency=1)
    tx_conf["helper"]["light"]["workspace"] = "transcript"
    assert _cli.batch(r_tx, tx_conf) is False

    # Slot is free and zero telemetry rows were written.
    assert _read_telemetry(state_root) == []
    probe = _slots.acquire_slot_blocking(state_root / "slots", 1)
    assert probe.slot == 0
    probe.release()


def test_telemetry_recorded_across_all_turn_outcomes_and_unlimited_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    mod_ok = _register_plugin(
        monkeypatch,
        "fake_tel_a",
        Plugin(lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()),
    )
    mod_b = _register_plugin(
        monkeypatch,
        "fake_tel_b",
        Plugin(lambda ctx: "pre-b", lambda ctx: "go-b", lambda ctx, rec: ()),
    )

    def _make_open(mode: str) -> Any:
        def _open(*_args: Any, **_kw: Any) -> Any:
            def _turn(_prompt: str) -> SimpleNamespace:
                if mode == "raise":
                    raise RuntimeError("boom")
                usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
                if mode == "post_exc":
                    rec = SimpleNamespace(status="ok", reply="hi", usage=None)
                    return SimpleNamespace(record=rec)
                rec = SimpleNamespace(
                    call_id="" if mode == "bad_merge" else f"call-{mode}",
                    status="timeout" if mode == "timeout" else "ok",
                    reply="not-json" if mode == "bad_merge" else "hi",
                    usage=usage,
                )
                return SimpleNamespace(record=rec)

            return SimpleNamespace(session_id="llm-1", turn=_turn)

        return _open

    # 1. ok turn with cap=2
    monkeypatch.setattr(_agent, "open_session", _make_open("ok"))
    r1 = _queue_one(state_root, "s-ok")
    assert _cli.batch(r1, _empty_conf(mod_ok, max_concurrency=2)) is True

    # 2. non-ok turn status ("timeout")
    monkeypatch.setattr(_agent, "open_session", _make_open("timeout"))
    r2 = _queue_one(state_root, "s-to")
    assert _cli.batch(r2, _empty_conf(mod_ok, max_concurrency=2)) is False

    # 3. raised exception from s.turn -> status="error"
    monkeypatch.setattr(_agent, "open_session", _make_open("raise"))
    r3 = _queue_one(state_root, "s-exc")
    assert _cli.batch(r3, _empty_conf(mod_ok, max_concurrency=2)) is False

    # 4. unparseable merged reply -> status="ok" still logged
    monkeypatch.setattr(_agent, "open_session", _make_open("bad_merge"))
    r4 = _queue_one(state_root, "s-merge")
    assert (
        _cli.batch(
            r4, _empty_conf(mod_ok, max_concurrency=2, extra_plugins={"p2": mod_b})
        )
        is False
    )

    # 5. post-runner unexpected exception (rec.usage is None -> AttributeError)
    monkeypatch.setattr(_agent, "open_session", _make_open("post_exc"))
    r5 = _queue_one(state_root, "s-post")
    with pytest.raises(AttributeError):
        _cli.batch(r5, _empty_conf(mod_ok, max_concurrency=2))

    # 6. unlimited mode (max_concurrency=0)
    unlim_root = tmp_path / "unlim_state" / "agentkit-helper"
    monkeypatch.setattr(_agent, "open_session", _make_open("ok"))
    r6 = _queue_one(unlim_root, "s-unlim")
    assert _cli.batch(r6, _empty_conf(mod_ok, max_concurrency=0)) is True
    assert not (unlim_root / "slots").exists()
    unlim_rows = _read_telemetry(unlim_root)
    assert len(unlim_rows) == 1
    assert unlim_rows[0]["slot"] == -1
    assert unlim_rows[0]["max_concurrency"] == 0
    assert unlim_rows[0]["slot_wait_ms"] == 0

    rows = _read_telemetry(state_root)
    assert [(r["session"], r["status"], r["max_concurrency"]) for r in rows] == [
        ("s-ok", "ok", 2),
        ("s-to", "timeout", 2),
        ("s-exc", "error", 2),
        ("s-merge", "ok", 2),
        ("s-post", "ok", 2),
    ]
    assert rows[0]["call_id"] == "call-ok"
    assert rows[0]["ts"] == Root(r1).load()["mark"]["ran_at"]
    assert rows[1]["call_id"] == "call-timeout"
    assert all("call_id" not in row for row in rows[2:])
    for row in rows:
        assert "prompt" not in row and "reply" not in row
        assert row["helper"] == "light"
        assert 0 <= row["slot"] < 2
        assert row["slot_wait_ms"] >= 0
        assert row["duration_ms"] >= 0
        assert isinstance(row["ts"], float)


def test_slot_released_before_post_release_logging_and_log_lock_does_not_fail_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    mod = _register_plugin(
        monkeypatch,
        "fake_release_order",
        Plugin(lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()),
    )

    def _open(*_args: Any, **_kw: Any) -> Any:
        def _turn(_prompt: str) -> SimpleNamespace:
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

        return SimpleNamespace(session_id="llm-rel", turn=_turn)

    monkeypatch.setattr(_agent, "open_session", _open)

    slot_free_at_log: list[bool] = []
    real_append = _slots.append_concurrency_log

    def _spy_append(sr: Path, rec: dict[str, Any]) -> bool:
        # Must be able to acquire slot-0 immediately (slot already released!).
        fd = os.open(sr / "slots" / "slot-0.lock", os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            slot_free_at_log.append(True)
            fcntl.flock(fd, fcntl.LOCK_UN | fcntl.LOCK_NB)
        except BlockingIOError:
            slot_free_at_log.append(False)
        finally:
            os.close(fd)
        return real_append(sr, rec, lock_timeout_s=0.05)

    monkeypatch.setattr(_slots, "append_concurrency_log", _spy_append)

    # Hold .concurrency.jsonl.lock so log append times out; turn still commits cleanly!
    state_root.mkdir(parents=True, exist_ok=True)
    with open(state_root / ".concurrency.jsonl.lock", "a", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = _queue_one(state_root, "s-order")
        assert _cli.batch(r, _empty_conf(mod, max_concurrency=1)) is True
        fcntl.flock(lk, fcntl.LOCK_UN | fcntl.LOCK_NB)

    assert slot_free_at_log == [True]
    assert list((r / "queue").glob("*.json")) == []


def test_post_wait_clock_refresh_rotates_idle_talk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state" / "agentkit-helper"
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    mod = _register_plugin(
        monkeypatch,
        "fake_idle_wait",
        Plugin(lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()),
    )
    conf = _empty_conf(mod, max_concurrency=1)
    seen_old_sids: list[str | None] = []

    def _open(_h: Any, _mcp: Any, _cwd: Any, _tools: Any, old: Any, **_kw: Any) -> Any:
        seen_old_sids.append(old)

        def _turn(_prompt: str) -> SimpleNamespace:
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

        return SimpleNamespace(session_id="fresh-sid", turn=_turn)

    monkeypatch.setattr(_agent, "open_session", _open)

    # First batch establishes talk at clock=1_000_000.0.
    r = _queue_one(state_root, "s-idle")
    assert _cli.batch(r, conf) is True
    assert Root(r).load()["talk"] is not None

    # Second batch waits in acquire_slot_blocking past IDLE_S before admission.
    real_acq = _slots.acquire_slot_blocking

    def _slow_acq(slots_dir: Path, cap: int, *, poll_interval: float = 0.25) -> Any:
        clock[0] += _config.IDLE_S + 5.0
        return real_acq(slots_dir, cap, poll_interval=poll_interval)

    monkeypatch.setattr(_slots, "acquire_slot_blocking", _slow_acq)
    _queue_one(state_root, "s-idle", name="2.1.bbbbbbbb.json")
    assert _cli.batch(r, conf) is True
    assert seen_old_sids == [None, None]


def test_src_and_new_test_files_under_20kib_cap() -> None:
    targets = [
        *sorted((REPO_ROOT / "src" / "agentkit" / "helper").glob("*.py")),
        REPO_ROOT / "tests" / "helper" / "test_slots.py",
        REPO_ROOT / "tests" / "helper" / "test_concurrency_slots.py",
        REPO_ROOT / "tests" / "helper" / "test_concurrency_subproc.py",
    ]
    for path in targets:
        assert path.stat().st_size <= 20_480, f"{path.name} exceeds 20,480 bytes"
