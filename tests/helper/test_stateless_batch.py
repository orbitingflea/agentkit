"""Tests for stateless helpers and multi-request batching."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.helper import BatchRequest, BatchResult, Plugin, Post, _agent, _cli
from agentkit.helper._root import Root


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Any) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(**extra: Any) -> dict[str, Any]:
    return {"event": "Stop", "launch": "interactive-cli", "session_id": "s-sl", **extra}


def _jsonl(text: str) -> str:
    return json.dumps({"role": "user", "content": text}) + "\n"


def _make_inbox(tmp_path: Path) -> tuple[Path, list[str]]:
    log = tmp_path / "inbox.jsonl"
    script = tmp_path / "inbox.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.stdin.read()) + '\\n')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return log, [str(script)]


def _read_telemetry(state_root: Path) -> list[dict[str, Any]]:
    assert not (state_root / "concurrency.jsonl").exists()
    return [
        json.loads(line)
        for p in sorted(state_root.glob("concurrency-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line
    ]


def test_stateless_single_call_system_prompt_and_committed_line_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    seen_cursors: list[tuple[int, int, str]] = []
    emit = [True]
    pre_val = ["STATIC\x00RULES"]

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        seen_cursors.append(
            (ctx.cursor.last_seen_line, ctx.cursor.committed_line, ctx.cursor.delta)
        )
        return f"DELTA:\x00{ctx.cursor.delta}" if emit[0] else None

    mod = _reg(
        monkeypatch,
        "sl_single",
        Plugin(lambda c: pre_val[0], _prompt, lambda c, r: (Post(r.reply, "k"),)),
    )

    def _fail_open(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("open_session must not be called in stateless mode")

    def _fake_run_once(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        calls.append({"prompt": prompt, "system_prompt": system_prompt})
        return SimpleNamespace(
            record=SimpleNamespace(
                call_id=f"single-{len(calls)}",
                status="ok",
                reply="ok-reply",
                error_kind=None,
            )
        )

    monkeypatch.setattr(_agent, "open_session", _fail_open)
    monkeypatch.setattr(_agent, "run_once", _fake_run_once)

    inbox_log, inbox_cmd = _make_inbox(tmp_path)
    state_root = tmp_path / "state" / "agentkit-helper"
    root = state_root / "736c" / "batch"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"

    # Pre-seed a stale stateful Talk to verify stateless mode clears it.
    Root(root).save(
        {
            "talk": {
                "fingerprint": "old",
                "resume_id": "stale-sid",
                "turns": 3,
                "at": 1.0,
            },
            "mark": {},
            "posted": {},
            "delivered": [],
            "crashes": {},
            "first_fail": {},
            "retry_at": 0.0,
        },
    )

    conf: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "batch": {
                "workspace": "transcript",
                "read_files": False,
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }

    # Turn 1: lines 1..2 -> system_prompt passed (sanitized), prompt sanitized, talk=None.
    tx.write_text(_jsonl("L1") + _jsonl("L2"), encoding="utf-8")
    (root / "queue" / "1.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    assert calls[-1] == {
        "system_prompt": "STATIC\ufffdRULES",
        "prompt": "DELTA:\ufffdUser: L1\nUser: L2",
    }
    st1 = Root(root).load()
    assert st1["talk"] is None
    assert st1["mark"]["cursor"]["byte_offset"] == tx.stat().st_size
    assert st1["mark"]["line"] == 0
    ran_at_1 = st1["mark"]["ran_at"]
    assert inbox_log.read_text("utf-8").splitlines() == ['"ok-reply"']

    # Turn 2: lines 3..4 -> advances from committed_line=2 (NOT reset to 0), empty preamble -> system_prompt=None.
    pre_val[0] = ""
    tx.write_text(tx.read_text("utf-8") + _jsonl("L3") + _jsonl("L4"), encoding="utf-8")
    (root / "queue" / "2.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    assert seen_cursors[-1] == (2, 2, "User: L3\nUser: L4")
    assert calls[-1] == {
        "system_prompt": None,
        "prompt": "DELTA:\ufffdUser: L3\nUser: L4",
    }
    assert Root(root).load()["talk"] is None
    assert Root(root).load()["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # Turn 3: skip (prompt returns None) -> zero cost, commits committed_line=5, preserves ran_at.
    ran_at_2 = Root(root).load()["mark"]["ran_at"]
    assert ran_at_2 >= ran_at_1
    emit[0] = False
    tx.write_text(tx.read_text("utf-8") + _jsonl("L5"), encoding="utf-8")
    (root / "queue" / "3.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    before_calls = len(calls)
    assert _cli.batch(root, conf) is True
    assert len(calls) == before_calls
    st3 = Root(root).load()
    assert st3["mark"]["cursor"]["byte_offset"] == tx.stat().st_size
    assert st3["mark"]["ran_at"] == ran_at_2
    rows = _read_telemetry(state_root)
    assert [(r["call_id"], r["ts"]) for r in rows] == [
        ("single-1", ran_at_1),
        ("single-2", ran_at_2),
    ]

    # Turn 4: crash recovery preserves committed_line=5 (no reset to line 0).
    emit[0] = True
    tx.write_text(tx.read_text("utf-8") + _jsonl("L6"), encoding="utf-8")
    st_crash = Root(root).load()
    st_crash["crashes"] = {"4.json": 1}
    Root(root).save(st_crash)
    (root / "queue" / "4.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    assert seen_cursors[-1] == (5, 5, "User: L6")


def test_stateless_multi_request_batching_duck_typed_slot_and_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single bound duck-typed plugin with requests(ctx) runs sequentially in one slot."""
    import fcntl
    import os

    class _DuckReq:
        def __init__(self, key: str, system_prompt: str | None, prompt: str) -> None:
            self.key = key
            self.system_prompt = system_prompt
            self.prompt = prompt

    class _DuckPlugin(NamedTuple):
        # Intentionally omits preamble and prompt to verify zero-import duck typing.
        requests: Any
        handle: Any
        mcp_tools: tuple[str, ...] = ("srv/tool",)

    handled: list[tuple[BatchResult, ...]] = []
    req_items: list[Any] = [
        BatchRequest("k1", "SYS1", "P1"),
        ("k2", "", "P2"),
        _DuckReq("k3", None, "P3\x00"),
    ]

    mod = _reg(
        monkeypatch,
        "sl_duck_batch",
        _DuckPlugin(
            requests=lambda ctx: list(req_items),
            handle=lambda ctx, results: (
                handled.append(results),
                (Post(f"got:{len(results)}", "batch"),),
            )[1],
        ),
    )

    state_root = tmp_path / "state" / "agentkit-helper"
    root = state_root / "6475636b" / "batch"
    (root / "queue").mkdir(parents=True)
    inbox_log, inbox_cmd = _make_inbox(tmp_path)

    seen_calls: list[tuple[str | None, str, bool]] = []

    def _fake_run_once(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        # Verify slot-0 is held for EVERY item in the sequential batch.
        fd = os.open(state_root / "slots" / "slot-0.lock", os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                slot_held = False
                fcntl.flock(fd, fcntl.LOCK_UN | fcntl.LOCK_NB)
            except BlockingIOError:
                slot_held = True
        finally:
            os.close(fd)
        seen_calls.append((system_prompt, prompt, slot_held))
        return SimpleNamespace(
            record=SimpleNamespace(
                call_id=f"batch-{len(seen_calls)}",
                status="ok",
                reply=f"r:{prompt}",
                error_kind=None,
            )
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)
    conf: dict[str, Any] = {
        "max_concurrency": 1,
        "inbox_cmd": inbox_cmd,
        "helper": {
            "batch": {
                "workspace": "empty",
                "stateless": True,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }

    (root / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    assert _cli.batch(root, conf) is True

    assert seen_calls == [
        ("SYS1", "P1", True),
        ("", "P2", True),
        (None, "P3\ufffd", True),
    ]
    assert len(handled) == 1
    results = handled[0]
    assert isinstance(results, tuple)
    assert [r.key for r in results] == ["k1", "k2", "k3"]
    assert [(k, rec.reply) for k, rec in results] == [
        ("k1", "r:P1"),
        ("k2", "r:P2"),
        ("k3", "r:P3\ufffd"),
    ]
    assert inbox_log.read_text("utf-8").splitlines() == ['"got:3"']

    rows = _read_telemetry(state_root)
    assert [r["call_id"] for r in rows] == ["batch-1", "batch-2", "batch-3"]
    assert [(r["request_key"], r["status"]) for r in rows] == [
        ("k1", "ok"),
        ("k2", "ok"),
        ("k3", "ok"),
    ]
    assert rows[1]["slot_wait_ms"] == 0
    assert rows[2]["slot_wait_ms"] == 0

    # Empty sequence skips at zero cost and commits mark without updating ran_at.
    ran_at_prev = Root(root).load()["mark"]["ran_at"]
    req_items.clear()
    (root / "queue" / "2.json").write_text(json.dumps(_ev()), encoding="utf-8")
    assert _cli.batch(root, conf) is True
    assert len(seen_calls) == 3
    assert len(handled) == 1
    assert len(_read_telemetry(state_root)) == 3
    assert Root(root).load()["mark"]["ran_at"] == ran_at_prev


@pytest.mark.parametrize(
    ("outcomes", "expect_commit", "expect_handle"),
    [
        # Partial success: 1 ok + 1 transient + 1 permanent -> handle & commit.
        (
            [
                ("ok", None),
                ("error", "timed_out"),
                ("error", "input_too_large"),
            ],
            True,
            True,
        ),
        # All permanent input_too_large failures -> handle & commit.
        (
            [
                ("error", "input_too_large"),
                ("error", "input_too_large"),
            ],
            True,
            True,
        ),
        # Recoverable setup_failed / sandbox_failed stay queued for retry.
        (
            [
                ("error", "setup_failed"),
                ("error", "sandbox_failed"),
            ],
            False,
            False,
        ),
        # Zero ok + mix of permanent and transient -> retain without handle.
        (
            [("error", "input_too_large"), ("error", "timed_out")],
            False,
            False,
        ),
        # Zero ok + raised exception (transient) -> retain without handle.
        (
            [("raise", None), ("error", "model_busy")],
            False,
            False,
        ),
    ],
)
def test_stateless_batch_commit_vs_retain_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[tuple[str, str | None]],
    expect_commit: bool,
    expect_handle: bool,
) -> None:
    handled: list[tuple[BatchResult, ...]] = []
    mod = _reg(
        monkeypatch,
        f"sl_rules_{len(outcomes)}_{expect_commit}",
        Plugin(
            preamble=lambda ctx: "",
            prompt=lambda ctx: None,
            handle=lambda ctx, res: (handled.append(res), ())[1],
            requests=lambda ctx: [
                BatchRequest(f"item-{i}", "sys", f"p-{i}") for i in range(len(outcomes))
            ],
        ),
    )

    it = iter(outcomes)

    def _fake_run_once(*_a: Any, **_kw: Any) -> SimpleNamespace:
        st, ek = next(it)
        if st == "raise":
            raise RuntimeError("transient runner boom")
        return SimpleNamespace(
            record=SimpleNamespace(
                status=st,
                error_kind=ek,
                error_message="" if st == "ok" else str(ek),
                reply="ok" if st == "ok" else None,
            )
        )

    monkeypatch.setattr(_agent, "run_once", _fake_run_once)
    root = tmp_path / "state" / "agentkit-helper" / "72756c" / "batch"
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
        "plugin": {"p": {"entry": mod, "helper": "batch"}},
    }

    assert _cli.batch(root, conf) is expect_commit
    assert bool(handled) is expect_handle
    if expect_commit:
        assert list((root / "queue").glob("*.json")) == []
        assert len(handled[0]) == len(outcomes)
    else:
        assert len(list((root / "queue").glob("*.json"))) == 1
        assert Root(root).load()["retry_at"] > 0
