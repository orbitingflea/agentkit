"""Integration tests for bounded transcript delta, read_files control, and watermarks."""

from __future__ import annotations

import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, State, _agent, _batch, _cli, _config
from agentkit.helper._root import Root


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Plugin) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _ev(**extra: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "launch": "interactive-cli",
        "session_id": "s-delta",
        **extra,
    }


def _jsonl_line(obj: dict[str, Any]) -> str:
    return json.dumps(obj) + "\n"


def _make_fake_open(
    calls: list[dict[str, Any]],
) -> Any:
    counter = [0]

    def _open(h: Any, m: Any, cwd: Path, tools: Any, old: Any, **_kw: Any) -> Any:
        s = SimpleNamespace(session_id=old)

        def _turn(prompt: str) -> SimpleNamespace:
            counter[0] += 1
            calls.append(
                {
                    "h": dict(h),
                    "cwd": cwd,
                    "allow_read_files": _config.allow_read_files(h),
                    "old": old,
                    "prompt": prompt,
                }
            )
            s.session_id = old or f"sid-{counter[0]}"
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

        s.turn = _turn
        return s

    return _open


def test_read_files_false_uses_empty_cwd_rotates_on_toggle_and_keeps_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    pre_deltas: list[str] = []
    prompt_deltas: list[str] = []

    def _pre(ctx: Any) -> str:
        pre_deltas.append("" if ctx.cursor is None else ctx.cursor.delta)
        return "pre"

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        prompt_deltas.append(ctx.cursor.delta)
        return f"delta={ctx.cursor.delta}"

    mod = _reg(monkeypatch, "bd_read_files", Plugin(_pre, _prompt, lambda c, r: ()))
    monkeypatch.setattr(_agent, "open_session", _make_fake_open(calls))

    root = tmp_path / "state" / "sess" / "light"
    (root / "queue").mkdir(parents=True)
    tx_dir = tmp_path / "tx_dir"
    tx_dir.mkdir()
    tx = tx_dir / "tx.jsonl"

    conf: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "transcript",
                "read_files": False,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }

    # I2: missing transcript_path commits as no-op even when read_files=False.
    (root / "queue" / "1.json").write_text(json.dumps(_ev()), encoding="utf-8")
    assert _cli.batch(root, conf) is True
    assert calls == []

    # I2: missing transcript file retains for retry even when read_files=False.
    (root / "queue" / "2.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is False
    assert list((root / "queue").glob("*.json")) == [root / "queue" / "2.json"]

    # Create transcript and clear backoff; verify empty cwd, preamble delta=="", prompt delta set.
    tx.write_text(_jsonl_line({"role": "user", "content": "Hello"}), encoding="utf-8")
    st = Root(root).load()
    st["retry_at"] = 0.0
    Root(root).save(st)
    assert _cli.batch(root, conf) is True
    assert pre_deltas == [""]
    assert prompt_deltas == ["User: Hello"]
    assert calls[0]["cwd"] == root.parents[1] / "empty"
    assert calls[0]["allow_read_files"] is False

    # I5: changing transcript content does NOT rotate Talk session (delta excluded from fp).
    tx.write_text(
        _jsonl_line({"role": "user", "content": "Hello"})
        + _jsonl_line({"role": "user", "content": "Next"}),
        encoding="utf-8",
    )
    (root / "queue" / "3.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    assert pre_deltas[-1] == ""
    assert prompt_deltas[-1] == "User: Next"
    assert calls[1]["old"] == "sid-1"

    # I1: toggling read_files -> True mutates fp + cwd and discards stale Talk session.
    conf["helper"]["light"]["read_files"] = True
    (root / "queue" / "4.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf) is True
    assert calls[2]["old"] is None
    assert calls[2]["cwd"] == tx_dir
    assert calls[2]["allow_read_files"] is True


@pytest.mark.parametrize("work_cadence", [False, True])
def test_watermarks_skipped_commits_shrink_and_no_loaded_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, work_cadence: bool
) -> None:
    calls: list[dict[str, Any]] = []
    seen: list[tuple[int, int, str]] = []
    emit = [True]

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        seen.append(
            (ctx.cursor.last_seen_line, ctx.cursor.committed_line, ctx.cursor.delta)
        )
        return "go" if emit[0] else None

    mod = _reg(monkeypatch, "bd_wm", Plugin(lambda c: "pre", _prompt, lambda c, r: ()))
    monkeypatch.setattr(_agent, "open_session", _make_fake_open(calls))
    conf: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "transcript",
                "read_files": False,
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }

    if work_cadence:
        conf["helper"]["light"].update(work_tokens=100, idle_s=600)

    root = tmp_path / "state" / "sess" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"

    def step(n: int, cfg: dict[str, Any] = conf) -> State:
        (root / "queue" / f"{n}.json").write_text(
            json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
        )
        if work_cadence:
            os.utime(tx, (1, 1))
            os.utime(root / "queue" / f"{n}.json", (1, 1))
        assert _cli.batch(root, cfg) is True
        return Root(root).load()

    # Turn 1: 2 lines -> mark["line"] = 2, committed_line = 2.
    tx.write_text(
        _jsonl_line({"role": "user", "content": "L1"})
        + _jsonl_line({"role": "user", "content": "L2"}),
        encoding="utf-8",
    )
    st1 = step(1)
    assert seen[-1] == (0, 0, "User: L1\nUser: L2")
    assert st1["mark"]["line"] == 2
    assert st1["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # Turn 2 (skipped, prompt=None): 4 lines -> mark["line"] stays 2, committed_line = 4.
    tx.write_text(
        tx.read_text("utf-8")
        + _jsonl_line({"role": "user", "content": "L3"})
        + _jsonl_line({"role": "user", "content": "L4"}),
        encoding="utf-8",
    )
    emit[0] = False
    st2 = step(2)
    assert seen[-1] == (2, 2, "User: L3\nUser: L4")
    assert st2["mark"]["line"] == 2
    assert st2["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # Turn 3 (active): 5 lines -> starts from line 3 (no blind spot over L3/L4!).
    tx.write_text(
        tx.read_text("utf-8") + _jsonl_line({"role": "user", "content": "L5"}),
        encoding="utf-8",
    )
    emit[0] = True
    st3 = step(3)
    assert seen[-1] == (2, 4, "User: L3\nUser: L4\nUser: L5")
    assert st3["mark"]["line"] == 5
    assert st3["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # In-place shrink (same inode, fewer lines than committed_line=5) resets BOTH watermarks to 0.
    tx.write_text(_jsonl_line({"role": "user", "content": "Shrunk"}), encoding="utf-8")
    st4 = step(4)
    assert seen[-1] == (0, 0, "User: Shrunk")
    assert st4["mark"]["line"] == 1
    assert st4["mark"]["cursor"]["byte_offset"] == tx.stat().st_size

    # No loaded plugins clears state["talk"] and sets mark["line"]=0 while advancing committed_line.
    tx.write_text(
        tx.read_text("utf-8") + _jsonl_line({"role": "user", "content": "AfterUnbind"}),
        encoding="utf-8",
    )
    conf_no_plugins = {"helper": conf["helper"], "plugin": {}}
    st5 = step(5, conf_no_plugins)
    assert st5["talk"] is None
    assert st5["mark"]["line"] == 0
    assert st5["mark"]["cursor"]["byte_offset"] == tx.stat().st_size


def test_fail_open_delta_prompt_sanitization_empty_workspace_and_nonregular_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[dict[str, Any]] = []
    seen_deltas: list[str] = []

    def _prompt(ctx: Any) -> str:
        seen_deltas.append("" if ctx.cursor is None else ctx.cursor.delta)
        return "raw \x00 \ud800 end"

    mod = _reg(
        monkeypatch, "bd_safe", Plugin(lambda c: "pre\x00", _prompt, lambda c, r: ())
    )
    monkeypatch.setattr(_agent, "open_session", _make_fake_open(calls))
    conf_empty: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    root = tmp_path / "state" / "sess" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"
    tx.write_text(_jsonl_line({"role": "user", "content": "EmptyWS"}), encoding="utf-8")

    # I2: workspace="empty" still populates Cursor.delta when a regular file exists;
    # I6: NUL and UTF-16 surrogates are sanitized before s.turn.
    (root / "queue" / "1.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    assert _cli.batch(root, conf_empty) is True
    assert seen_deltas[-1] == "User: EmptyWS"
    assert calls[-1]["prompt"] == "pre\ufffd\n\nraw \ufffd \ufffd end"

    # I6: render_delta exception fails open to delta="".
    def _boom(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError("extractor boom")

    with monkeypatch.context() as mp:
        mp.setattr(_batch.StreamRead, "render_delta", _boom)
        (root / "queue" / "2.json").write_text(
            json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
        )
        with caplog.at_level(logging.ERROR):
            assert _cli.batch(root, conf_empty) is True
    assert seen_deltas[-1] == ""
    assert any("session delta rendering failed" in r.message for r in caplog.records)

    # I2 / migrated from slot hardening: FIFO and directory do not block or leak FDs.
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)
    sub_dir = tmp_path / "adir.jsonl"
    sub_dir.mkdir()
    proc_fd = Path("/proc/self/fd")
    before_fds = len(os.listdir(proc_fd)) if proc_fd.is_dir() else None
    for idx, bad_path in enumerate((fifo, sub_dir, fifo, sub_dir), start=3):
        (root / "queue" / f"{idx}.json").write_text(
            json.dumps(_ev(transcript_path=str(bad_path))), encoding="utf-8"
        )
        assert _cli.batch(root, conf_empty) is True
        assert seen_deltas[-1] == ""
    if before_fds is not None:
        assert len(os.listdir(proc_fd)) == before_fds

    compact_agy = tmp_path / "transcript.jsonl"
    compact_agy.write_text(
        _jsonl_line({"type": "USER_INPUT", "content": "compact preview"}),
        encoding="utf-8",
    )
    (root / "queue" / "7.json").write_text(
        json.dumps(_ev(transcript_path=str(compact_agy))), encoding="utf-8"
    )
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert _cli.batch(root, conf_empty) is True
    assert seen_deltas[-1] == ""
    assert any(
        "session stream read failed" in r.message
        and isinstance(r.exc_info, tuple)
        and "transcript_full.jsonl" in str(r.exc_info[1])
        for r in caplog.records
    )
