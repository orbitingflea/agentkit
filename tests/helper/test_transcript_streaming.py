"""Behavioral tests for streaming transcript tail reads (defect D1d)."""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.agent import (
    DEFAULT_TAIL_MAX_ITEMS,
    FileSessionTarget,
    resolve_hook_session_target,
)
from agentkit.helper import Plugin, _agent, _cli
from agentkit.helper._root import Root
from agentkit.helper._transcript import StreamSnapshot, read_snapshot


def _line(role: str, content: str) -> bytes:
    return (json.dumps({"role": role, "content": content}) + "\n").encode("utf-8")


def test_tail_caps_file_bytes_and_does_not_advance_over_an_unfinished_record(
    tmp_path: Path,
) -> None:
    path = tmp_path / "t.jsonl"
    rows = [_line("user", f"{i}:" + "x" * 100000) for i in range(60)]
    path.write_bytes(b"".join(rows) + b"partial")
    tail = FileSessionTarget.from_input(path).read_tail()
    assert tail.has_pending
    assert tail.file_size == path.stat().st_size
    assert tail.end_seq == len(rows)
    assert [event.line for event in tail.events] == list(range(41, 61))


def test_a_linked_transcript_has_the_size_of_the_real_file(tmp_path: Path) -> None:
    real, link = tmp_path / "real.jsonl", tmp_path / "link.jsonl"
    real.write_bytes(_line("user", "x" * 5000))
    link.symlink_to(real)
    event: Any = {"transcript_path": str(link)}
    target = resolve_hook_session_target(event)
    assert target is not None
    snapshot = read_snapshot(target, {}, {}, real, event, now=0)
    assert isinstance(snapshot, StreamSnapshot)
    assert snapshot.growth_size == real.stat().st_size


def test_read_transcript_bounded_peak_memory_on_large_file(tmp_path: Path) -> None:
    p = tmp_path / "large_12mib.jsonl"
    chunk_line = _line("user", "p" * 4000)
    n_lines = 3000  # ~12 MiB
    with p.open("wb") as fh:
        for _ in range(n_lines):
            fh.write(chunk_line)
    expected_size = p.stat().st_size
    assert expected_size > 10 * 1024 * 1024

    tracemalloc.start()
    try:
        tail = FileSessionTarget.from_input(p).read_tail()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert tail.file_size == expected_size
    assert tail.end_seq == n_lines
    assert len(tail.events) == DEFAULT_TAIL_MAX_ITEMS
    assert tail.events[0].line == n_lines - DEFAULT_TAIL_MAX_ITEMS + 1
    assert peak < 8 * 1024 * 1024


def test_batch_streaming_transcript_incremental_watermark_beyond_500_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    seen: list[tuple[int, int, int, str]] = []

    def _prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        seen.append(
            (
                ctx.cursor.total_lines,
                ctx.cursor.size_bytes,
                ctx.cursor.last_seen_line,
                ctx.cursor.delta,
            )
        )
        return "go"

    mod = plugin.register(
        Plugin(lambda c: "pre", _prompt, lambda c, r: ()), name="stream_batch_p"
    )

    def _open(h: Any, m: Any, cwd: Path, tools: Any, old: Any, **_kw: Any) -> Any:
        s = SimpleNamespace(session_id=old or "sid-stream")
        usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
        s.turn = lambda prompt: SimpleNamespace(
            record=SimpleNamespace(status="ok", reply="ok", usage=usage)
        )
        return s

    monkeypatch.setattr(_agent, "open_session", _open)

    tx = tmp_path / "big_session.jsonl"
    pad = "q" * 4500
    with tx.open("wb") as fh:
        for i in range(1, 651):
            fh.write(_line("user", f"turn-{i:04d} {pad}"))
    size1 = tx.stat().st_size
    assert size1 > 2_500_000

    root = tmp_path / "state" / "sess" / "light"
    (root / "queue").mkdir(parents=True)
    conf: dict[str, Any] = {
        "helper": {
            "light": {
                "workspace": "transcript",
                "read_files": False,
                "launch": {"model": "m"},
                "launches": ["t3-thread"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    ev = {
        "event": "Stop",
        "launch": "interactive-cli",
        "session_id": "s-stream",
        "transcript_path": str(tx),
    }
    (root / "queue" / "1.json").write_text(json.dumps(ev), encoding="utf-8")
    assert _cli.batch(root, conf) is True
    assert seen[-1][0] == 650
    assert seen[-1][1] == size1
    assert seen[-1][2] == 0
    assert "turn-0650" in seen[-1][3]
    st1 = Root(root).load()
    assert st1["mark"]["committed_line"] == 650
    assert st1["mark"]["line"] == 650
    assert st1["mark"]["size_bytes"] == size1

    # Append 2 lines (651, 652); Turn 2 must deliver ONLY lines 651..652.
    with tx.open("ab") as fh:
        fh.write(_line("user", "fresh-651"))
        fh.write(_line("assistant", "fresh-652"))
    size2 = tx.stat().st_size
    (root / "queue" / "2.json").write_text(json.dumps(ev), encoding="utf-8")
    assert _cli.batch(root, conf) is True
    assert seen[-1] == (652, size2, 650, "User: fresh-651\nAssistant: fresh-652")
