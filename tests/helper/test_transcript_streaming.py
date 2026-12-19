"""Behavioral tests for streaming transcript tail reads (defect D1d)."""

from __future__ import annotations

import json
import os
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _agent, _cli
from agentkit.helper._root import Root
from agentkit.helper._transcript import (
    CHUNK_BYTES,
    TAIL_MAX_BYTES,
    TAIL_MAX_LINES,
    Transcript,
    extract_delta_bytes,
    read_transcript,
)


def _line(role: str, content: str) -> bytes:
    return (json.dumps({"role": role, "content": content}) + "\n").encode("utf-8")


def test_read_transcript_constants_and_namedtuple_contract(tmp_path: Path) -> None:
    assert CHUNK_BYTES == 64 * 1024
    assert TAIL_MAX_BYTES == 2 * 1024 * 1024
    assert TAIL_MAX_LINES == 500

    p = tmp_path / "small.jsonl"
    raw = _line("user", "hello") + _line("assistant", "world")
    p.write_bytes(raw)

    tx, err = read_transcript(p)
    assert err is None
    assert isinstance(tx, Transcript)
    assert tx.path == p
    assert tx.canon_path == str(p.resolve())
    assert tx.st_ino == p.stat().st_ino
    assert tx.size_bytes == len(raw)
    assert tx.total_lines == 2
    assert tx.tail == raw
    assert tx.tail_start_line == 1


def test_read_transcript_enforces_500_line_tail_and_matches_full_extract(
    tmp_path: Path,
) -> None:
    p = tmp_path / "many_lines.jsonl"
    pad = "x" * 3500
    lines = [_line("user", f"msg-{i:04d} {pad}") for i in range(1, 1201)]
    trailing = b'{"role":"user","content":"incomplete trailing'
    full = b"".join(lines) + trailing
    p.write_bytes(full)

    tx, err = read_transcript(p)
    assert err is None
    assert tx is not None
    assert tx.size_bytes == len(full)
    assert tx.total_lines == 1200
    assert len(tx.tail) <= TAIL_MAX_BYTES
    assert tx.tail.count(b"\n") == TAIL_MAX_LINES
    assert tx.tail_start_line == 1200 - TAIL_MAX_LINES + 1

    for start_line in (1, 500, 701, 1198, 1200, 1201):
        got = extract_delta_bytes(
            tx.tail, start_line=start_line, tail_start_line=tx.tail_start_line
        )
        want = extract_delta_bytes(full, start_line=start_line)
        assert got == want, f"mismatch at start_line={start_line}"

    # Incremental read near EOF includes only the new lines.
    inc = extract_delta_bytes(
        tx.tail, start_line=1199, tail_start_line=tx.tail_start_line
    )
    assert "msg-1199" in inc and "msg-1200" in inc
    assert "msg-1198" not in inc


def test_read_transcript_enforces_2mib_byte_window_on_line_boundary(
    tmp_path: Path,
) -> None:
    p = tmp_path / "fat_lines.jsonl"
    # 60 lines * ~64 KiB = ~3.8 MiB (< 500 lines, so the 2 MiB byte cap binds).
    lines = [_line("user", f"fat-{i:02d}-" + ("a" * 64_000)) for i in range(1, 61)]
    full = b"".join(lines)
    p.write_bytes(full)

    tx, err = read_transcript(p)
    assert err is None
    assert tx is not None
    assert tx.size_bytes == len(full)
    assert tx.total_lines == 60
    assert 0 < len(tx.tail) <= TAIL_MAX_BYTES
    assert tx.tail.endswith(b"\n")
    # Every line in tx.tail must be a complete JSON object (no partial leading line).
    tail_lines = tx.tail.splitlines()
    assert tx.tail_start_line == 60 - len(tail_lines) + 1
    first_obj = json.loads(tail_lines[0].decode("utf-8"))
    assert first_obj["content"].startswith(f"fat-{tx.tail_start_line:02d}-")

    for start_line in (1, tx.tail_start_line, 58, 60, 61):
        assert extract_delta_bytes(
            tx.tail, start_line=start_line, tail_start_line=tx.tail_start_line
        ) == extract_delta_bytes(full, start_line=start_line)


def test_read_transcript_chunk_boundaries_oversized_and_incomplete_trailing(
    tmp_path: Path,
) -> None:
    # Tiny chunk_bytes exercises lines split across many chunks and exact boundary newlines.
    p_tiny = tmp_path / "tiny_chunks.jsonl"
    raw = (
        _line("user", "alpha")
        + b"\n"
        + _line("assistant", "beta-spanning-multiple-chunks")
        + _line("user", "gamma")
        + b"unfinished"
    )
    p_tiny.write_bytes(raw)
    for chunk_sz in (1, 7, 16, 64, 65_536):
        tx, err = read_transcript(p_tiny, chunk_bytes=chunk_sz)
        assert err is None and tx is not None
        assert tx.size_bytes == len(raw)
        assert tx.total_lines == 4
        assert tx.tail_start_line == 1
        assert extract_delta_bytes(
            tx.tail, start_line=1, tail_start_line=tx.tail_start_line
        ) == extract_delta_bytes(raw, start_line=1)

    # Oversized line (2.5 MiB) and 2.5 MiB incomplete trailing line do not evict normal lines.
    p_huge = tmp_path / "oversized.jsonl"
    first = _line("user", "before-blob")
    blob = _line("user", "B" * 2_600_000)
    after = _line("assistant", "after-blob")
    incomplete_blob = b'{"role":"user","content":"' + (b"Z" * 2_600_000)
    with p_huge.open("wb") as fh:
        fh.write(first)
        fh.write(blob)
        fh.write(after)
        fh.write(incomplete_blob)

    tx_h, err_h = read_transcript(p_huge)
    assert err_h is None and tx_h is not None
    assert tx_h.size_bytes == len(first) + len(blob) + len(after) + len(incomplete_blob)
    assert tx_h.total_lines == 3
    assert len(tx_h.tail) < 1024
    assert tx_h.tail_start_line == 1
    assert (
        extract_delta_bytes(
            tx_h.tail, start_line=1, tail_start_line=tx_h.tail_start_line
        )
        == "User: before-blob\nAssistant: after-blob"
    )


def test_read_transcript_bounded_peak_memory_on_large_file(tmp_path: Path) -> None:
    p = tmp_path / "large_12mib.jsonl"
    chunk_line = _line("user", "p" * 4000)
    n_lines = 3000  # ~12 MiB
    with p.open("wb") as fh:
        for _ in range(n_lines):
            fh.write(chunk_line)
    expected_size = p.stat().st_size
    assert expected_size > 11 * 1024 * 1024

    tracemalloc.start()
    try:
        tx, err = read_transcript(p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert err is None and tx is not None
    assert tx.size_bytes == expected_size
    assert tx.total_lines == n_lines
    assert len(tx.tail) <= TAIL_MAX_BYTES
    assert tx.tail.count(b"\n") == TAIL_MAX_LINES
    assert tx.tail_start_line == n_lines - TAIL_MAX_LINES + 1
    # Peak traced allocation stays strictly bounded well below full 12 MiB file size.
    assert peak < 5 * 1024 * 1024


def test_read_transcript_edge_files_and_no_fd_leak(tmp_path: Path) -> None:
    # Missing file -> (None, None).
    assert read_transcript(tmp_path / "missing.jsonl") == (None, None)

    # Empty file and no-newline file -> valid Transcript with 0 complete lines.
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    tx_e, err_e = read_transcript(empty)
    assert err_e is None and tx_e is not None
    assert tx_e.size_bytes == 0 and tx_e.total_lines == 0 and tx_e.tail == b""

    no_nl = tmp_path / "no_nl.jsonl"
    no_nl.write_bytes(b'{"role":"user","content":"partial"}')
    tx_n, err_n = read_transcript(no_nl)
    assert err_n is None and tx_n is not None
    assert tx_n.size_bytes == 35 and tx_n.total_lines == 0 and tx_n.tail == b""

    with pytest.raises(ValueError, match="chunk_bytes"):
        read_transcript(empty, chunk_bytes=0)

    # Tiny/zero tail caps still count total_lines and size_bytes accurately.
    two = tmp_path / "two.jsonl"
    l1 = _line("user", "a" * 60)
    l2 = _line("user", "b" * 10)
    two.write_bytes(l1 + l2)
    tx_cap, err_cap = read_transcript(two, max_tail_bytes=len(l2))
    assert err_cap is None and tx_cap is not None
    assert tx_cap.total_lines == 2 and tx_cap.size_bytes == len(l1) + len(l2)
    assert tx_cap.tail == l2 and tx_cap.tail_start_line == 2
    tx_tiny_cap, _ = read_transcript(two, max_tail_bytes=5)
    assert (
        tx_tiny_cap is not None
        and tx_tiny_cap.tail == b""
        and tx_tiny_cap.total_lines == 2
    )
    tx_zero, _ = read_transcript(two, max_tail_lines=0)
    assert tx_zero is not None and tx_zero.tail == b"" and tx_zero.total_lines == 2

    # Non-regular files (FIFO and directory) reject without blocking or leaking FDs.
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)
    sub_dir = tmp_path / "dir.jsonl"
    sub_dir.mkdir()
    proc_fd = Path("/proc/self/fd")
    before_fds = len(os.listdir(proc_fd)) if proc_fd.is_dir() else None
    for bad in (fifo, sub_dir, fifo, sub_dir):
        tx_b, err_b = read_transcript(bad)
        assert tx_b is None
        assert err_b is not None and "not a regular file" in err_b
    if before_fds is not None:
        assert len(os.listdir(proc_fd)) == before_fds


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
        "launch": "t3-thread",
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
