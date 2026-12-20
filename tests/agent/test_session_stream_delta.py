from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    ConfigError,
    FileSessionCursor,
    FileSessionTarget,
    StreamTail,
    T3SessionTarget,
    resolve_hook_session_target,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX


def _t3_token(base_dir: Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode()
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{T3_TOKEN_PREFIX}{enc}"


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _mock_t3_show(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]
) -> list[list[str]]:
    cmds: list[list[str]] = []

    def _fake_run(
        cmd: list[str],
        *,
        stdin: bytes = b"",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 0.0,
    ) -> ProcOutcome:
        cmds.append(list(cmd))
        items = list(state["items"])
        if "--after-position" in cmd:
            after = int(cmd[cmd.index("--after-position") + 1])
            items = [it for it in items if int(it["position"]) > after]
        elif "--messages" in cmd:
            limit = int(cmd[cmd.index("--messages") + 1])
            items = items[-limit:] if limit > 0 else []
        return ProcOutcome(
            returncode=0,
            stdout=json.dumps({"items": items}).encode("utf-8"),
            stderr=b"",
            timed_out=False,
            memory_exceeded=False,
        )

    monkeypatch.setattr("agentkit.agent._view.run_process", _fake_run)
    return cmds


def test_file_target_read_render_delta_work_chunks_and_metadata(tmp_path: Path) -> None:
    tx = tmp_path / "session.jsonl"
    tx.write_text(
        _jsonl(
            [
                {"role": "user", "content": "a" * 120_000},
                {"role": "assistant", "content": "b" * 120_004},
                {"role": "user", "content": "final voice-free ask"},
            ]
        ),
        encoding="utf-8",
    )
    target = FileSessionTarget.from_input(tx)
    assert target.local_dir == tx.resolve().parent

    b1 = target.read_delta(max_work_tokens=30_000)
    assert b1 is not None
    assert b1.end_seq == 1
    assert b1.through_seq == 0
    assert b1.unread_work_tokens == 30_000
    assert b1.tail is StreamTail.MORE
    assert isinstance(b1.end_cursor, FileSessionCursor)
    assert b1.end_cursor.byte_offset > 0
    assert b1.last_activity_at == pytest.approx(tx.stat().st_mtime)
    clipped = b1.render_delta(
        after_seq=0,
        max_chars=200,
        user_max_chars=40,
        assistant_max_chars=40,
        preserve_last_user=True,
    )
    assert clipped.startswith("User: ") and len(clipped) <= 60

    b2 = target.read_delta(cursor=b1.end_cursor, max_work_tokens=30_000)
    assert b2 is not None
    assert b2.through_seq == 1
    assert b2.end_seq == 2
    assert b2.unread_work_tokens == 30_001
    assert b2.tail is StreamTail.MORE

    b3 = target.read_delta(cursor=b2.end_cursor, max_work_tokens=30_000)
    assert b3 is not None
    assert b3.through_seq == 2
    assert b3.end_seq == 3
    assert b3.tail is StreamTail.COMPLETE
    assert b3.render_delta(after_seq=2) == "User: final voice-free ask"

    for bad in (0, -1, True):
        with pytest.raises(ConfigError):
            target.read_delta(max_work_tokens=bad)


def test_t3_target_read_render_delta_work_chunks_and_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "m0",
                "kind": "user",
                "text": "x" * 120_000,
                "ts": "2026-12-20T10:00:00Z",
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 1,
                "itemId": "m1",
                "kind": "user",
                "text": "transcribed voice note",
                "ts": "2026-12-20T10:01:00Z",
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 2,
                "itemId": "m2",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-20T10:02:00Z",
                "status": "completed",
                "finalized": False,
            },
        ]
    }
    cmds = _mock_t3_show(monkeypatch, state)

    target = T3SessionTarget(thread_id="thr-1", base_dir=str(t3_dir))
    assert target.local_dir is None
    assert target.stream_authoritative is True

    b0 = target.read_delta()
    assert "--messages" in cmds[-1] and "--all" not in cmds[-1]
    assert b0.tail is StreamTail.PENDING

    b1 = target.read_delta(max_work_tokens=30_000)
    assert "--after-position" in cmds[-1] and "-1" in cmds[-1]
    assert "--all" not in cmds[-1]
    assert b1.end_seq == 1
    assert b1.through_seq == 0
    assert b1.unread_work_tokens == 30_000
    assert b1.tail is StreamTail.MORE
    assert b1.last_activity_at is not None

    b2 = target.read_delta(cursor=b1.end_cursor, max_work_tokens=30_000)
    assert "--after-position" in cmds[-1] and "0" in cmds[-1]
    assert "--all" not in cmds[-1]
    assert b2.through_seq == 1
    assert b2.end_seq == 2
    assert b2.tail is StreamTail.PENDING
    assert b2.render_delta(after_seq=1) == "User: transcribed voice note"

    for bad in (0, -5, False):
        with pytest.raises(ConfigError):
            target.read_delta(max_work_tokens=bad)


def test_resolve_hook_session_target_parses_missing_file_symmetrically(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.jsonl"
    existing = tmp_path / "existing.jsonl"
    existing.write_text("{}\n", encoding="utf-8")
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()

    ev_missing = {
        "event": "Stop",
        "launch": "interactive-cli",
        "transcript_path": str(missing),
    }
    assert resolve_hook_session_target(ev_missing) == FileSessionTarget.from_input(
        missing
    )

    t3_tok = _t3_token(t3_dir, "thr-voice")
    ev_t3 = {
        "event": "PromptSubmit",
        "launch": "t3-thread",
        "inbox_target": t3_tok,
        "transcript_path": str(existing),
    }
    assert resolve_hook_session_target(ev_t3) == T3SessionTarget(
        thread_id="thr-voice", base_dir=str(t3_dir)
    )
    assert (
        resolve_hook_session_target(
            {"event": "Stop", "launch": "t3-thread", "transcript_path": str(existing)},
            fallback_target=FileSessionTarget.from_input(existing),
        )
        is None
    )


def test_file_work_chunk_preserves_progress_over_tool_result_only_chunk(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "tool_only.jsonl"
    tool_line = json.dumps(
        {
            "type": "response_item",
            "payload": {"type": "function_call_output", "output": "x" * 120_000},
        }
    )
    user_line = json.dumps({"role": "user", "content": "after big tool output"})
    tr.write_text(tool_line + "\n" + user_line + "\n", encoding="utf-8")

    target = FileSessionTarget.from_input(tr)

    b1 = target.read_delta(max_work_tokens=30_000)
    assert b1 is not None
    assert b1.end_seq == 1
    assert b1.tail is StreamTail.MORE
    assert b1.unread_work_tokens == 30_000

    b2 = target.read_delta(cursor=b1.end_cursor, max_work_tokens=30_000)
    assert b2 is not None
    assert b2.through_seq == 1
    assert b2.end_seq == 2
    assert b2.tail is StreamTail.COMPLETE
    assert b2.render_delta(after_seq=1) == "User: after big tool output"


def test_file_read_delta_bounds_tail_and_preserves_cursor(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "large.jsonl"
    pad = "p" * 4000
    with tr.open("w", encoding="utf-8") as fh:
        for idx in range(1, 701):
            fh.write(
                json.dumps({"role": "user", "content": f"msg-{idx:04d} {pad}"}) + "\n"
            )
    target = FileSessionTarget.from_input(tr)

    b1 = target.read_delta()
    assert b1 is not None
    assert b1.end_seq == 700
    assert b1.through_seq == 0
    assert len(b1.events) <= 500
    assert "msg-0700" in b1.render_delta(
        after_seq=0, max_chars=2000, user_max_chars=200, preserve_last_user=True
    )

    b2 = target.read_delta(cursor=b1.end_cursor)
    assert b2 is not None
    assert b2.through_seq == 700
    assert b2.end_seq == 700
    assert b2.render_delta(after_seq=700) == ""

    b3 = target.read_delta(max_work_tokens=30_000)
    assert b3 is not None
    assert b3.tail is StreamTail.MORE
    assert b3.end_seq < 50
