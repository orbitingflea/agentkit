from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import T3_PREFIX, t3_fixture, t3_write
from fake_t3 import serve_t3
from fakes import write_config

from agentkit._source_hash import parse_source_locator
from agentkit.agent import (
    FileSessionTarget,
    T3SessionTarget,
    _session_reader,
    decode_t3_session_view,
    excerpt_exported_session,
    render_session_view,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import ARCHIVE_INDEX_ENV


def test_resolve_session_source_excerpt_file_live_t3_and_cold_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr = tmp_path / "sess-abc.jsonl"
    tr.write_text('{"role":"user","content":"hello file"}\n', encoding="utf-8")
    file_batch = FileSessionTarget.from_input(tr).read()
    assert file_batch is not None
    excerpt = file_batch.source_excerpt(1, 1)
    assert excerpt is not None
    file_loc = file_batch.source_locator(1, 1, excerpt, session_id="sess-abc")
    file_ok = resolve_session_source_excerpt(
        parse_source_locator(file_loc), transcript_roots=(tmp_path,)
    )
    assert file_ok.found is True
    assert file_ok.excerpt == excerpt
    assert file_ok.resolved_path == str(tr)

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps(
                {
                    "thread": {"threadId": "thr-live"},
                    "items": [
                        {
                            "position": 0,
                            "itemId": "i-0",
                            "kind": "user",
                            "text": "Finalized voice note.",
                            "status": "completed",
                            "finalized": True,
                        },
                        {
                            "position": 1,
                            "itemId": "i-1",
                            "kind": "user",
                            "text": "[Voice transcribing...]",
                            "status": "completed",
                            "finalized": False,
                        },
                    ],
                }
            ).encode("utf-8"),
            b"",
            False,
            False,
        ),
    )
    monkeypatch.setattr(
        "agentkit.agent._session_stream_t3.resolve_archive_config",
        lambda **_kw: type("_Cfg", (), {"enabled": False})(),
    )

    sha = "#sha:000000000000"
    live_ok = resolve_session_source_excerpt(
        parse_source_locator(f"t3:thr-live#item:i-0{sha}")
    )
    assert live_ok.found is True
    assert live_ok.excerpt == "User: Finalized voice note."
    assert (
        resolve_session_source_excerpt(
            parse_source_locator(f"t3:thr-live#item:i-1{sha}")
        ).reason
        == "source_unfinalized"
    )
    assert (
        resolve_session_source_excerpt(
            parse_source_locator(f"t3:thr-live#pos:0-5{sha}")
        ).reason
        == "line_range_out_of_bounds"
    )

    uid = "thr-arch"
    data = t3_fixture(uid=uid)
    data["tables"][T3_PREFIX + "messages"] = []
    data["tables"][T3_PREFIX + "turn_items"] = [
        {
            "thread_id": uid,
            "ordinal": 1,
            "turn_item_id": "t0",
            "type": "user_message",
            "payload_json": json.dumps(
                {
                    "type": "user_message",
                    "threadId": uid,
                    "messageId": "m0",
                    "text": "Note:[Voice](t3-context://v1/file/file_v0)",
                    "attachments": [{"id": "att-v0", "type": "file"}],
                    "context": {
                        "records": [
                            {
                                "kind": "file",
                                "contextId": "file_v0",
                                "attachmentId": "att-v0",
                            }
                        ]
                    },
                    "voiceTranscripts": {
                        "att-v0": {
                            "status": "completed",
                            "transcript": "T3_VOICE_TEXT",
                            "updatedAt": "2026-12-20T00:00:00Z",
                        }
                    },
                }
            ),
        },
        {
            "thread_id": uid,
            "ordinal": 2,
            "turn_item_id": "t1",
            "type": "reasoning",
            "payload_json": json.dumps(
                {"type": "reasoning", "threadId": uid, "text": "HIDDEN_THINKING"}
            ),
        },
        {
            "thread_id": uid,
            "ordinal": 3,
            "turn_item_id": "t2",
            "type": "command_execution",
            "status": "completed",
            "payload_json": json.dumps(
                {
                    "type": "command_execution",
                    "threadId": uid,
                    "input": "pwd",
                    "output": "/tmp",
                    "exitCode": 0,
                }
            ),
        },
        {
            "thread_id": uid,
            "ordinal": 4,
            "turn_item_id": "t_err",
            "type": "error",
            "status": "failed",
            "payload_json": json.dumps(
                {"type": "error", "threadId": uid, "failure": {"message": "boom"}}
            ),
        },
        {
            "thread_id": uid,
            "ordinal": 5,
            "turn_item_id": "t3",
            "type": "assistant_message",
            "payload_json": json.dumps(
                {
                    "type": "assistant_message",
                    "threadId": uid,
                    "messageId": "m3",
                    "text": "T3_REPLY",
                }
            ),
        },
        {
            "thread_id": uid,
            "ordinal": 6,
            "turn_item_id": "t4",
            "type": "proposed_plan",
            "payload_json": json.dumps(
                {"type": "proposed_plan", "threadId": uid, "markdown": "T3_PLAN"}
            ),
        },
    ]
    data["tables"][T3_PREFIX + "run_attempts"][0]["status"] = "failed"
    t3_write(tmp_path, data)
    write_config(
        tmp_path, {"transcriptArchive": {"index": "~/index.tsv", "packDir": "~"}}
    )

    live_cmd_items: list[dict[str, Any]] = [
        {
            "position": 0,
            "itemId": "t0",
            "kind": "user",
            "text": "Note:\n\nT3_VOICE_TEXT",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 2,
            "itemId": "t2",
            "kind": "tool_call",
            "toolName": "command_execution",
            "args": {"command": "pwd"},
            "text": "$ pwd",
            "isError": False,
            "output": None,
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 4,
            "itemId": "t3",
            "kind": "assistant",
            "text": "T3_REPLY",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 5,
            "itemId": "t4",
            "kind": "assistant",
            "text": "T3_PLAN",
            "status": "completed",
            "finalized": True,
        },
    ]
    monkeypatch.undo()
    monkeypatch.setenv("HOME", str(tmp_path))
    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": uid}, "items": live_cmd_items}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        ),
    )
    live_batch = T3SessionTarget(thread_id=uid).read()
    assert live_batch is not None
    live_cmd_excerpt = live_batch.source_excerpt(3, 3)
    live_plan_excerpt = live_batch.source_excerpt(6, 6)
    live_combo_excerpt = live_batch.source_excerpt(1, 5)
    assert live_cmd_excerpt is not None
    assert live_plan_excerpt is not None
    assert live_combo_excerpt is not None
    live_cmd_loc = live_batch.source_locator(3, 3, live_cmd_excerpt)
    live_plan_loc = live_batch.source_locator(6, 6, live_plan_excerpt)
    live_combo_loc = live_batch.source_locator(1, 5, live_combo_excerpt)

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(1, b"", b"thread not found", False, False),
    )

    by_item = resolve_session_source_excerpt(
        parse_source_locator(f"t3:{uid}#item:t0{sha}")
    )
    assert by_item.found is True
    assert by_item.excerpt == "User: Note:\n\nT3_VOICE_TEXT"
    assert by_item.resolved_path == f"archive:t3:{uid}"

    by_cmd = resolve_session_source_excerpt(parse_source_locator(live_cmd_loc))
    assert by_cmd.found is True
    assert by_cmd.excerpt == "Tool: command_execution(command=pwd)"
    assert by_cmd.excerpt == live_batch.source_excerpt(3, 3)

    by_plan = resolve_session_source_excerpt(parse_source_locator(live_plan_loc))
    assert by_plan.found is True
    assert by_plan.excerpt == "Assistant: T3_PLAN"
    assert by_plan.excerpt == live_plan_excerpt

    by_pos = resolve_session_source_excerpt(parse_source_locator(live_combo_loc))
    assert by_pos.found is True
    assert by_pos.excerpt == (
        "User: Note:\n\nT3_VOICE_TEXT\nTool: command_execution(command=pwd)\nAssistant: T3_REPLY"
    )
    assert by_pos.excerpt == live_batch.source_excerpt(1, 5)

    broken_index = tmp_path / "missing-index.tsv"
    with monkeypatch.context() as patch:
        patch.setenv(ARCHIVE_INDEX_ENV, str(broken_index))
        assert (
            resolve_session_source_excerpt(
                parse_source_locator(f"t3:{uid}#item:t0{sha}")
            ).found
            is False
        )

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "wrong-thr"}, "items": []}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        ),
    )
    mismatch = resolve_session_source_excerpt(
        parse_source_locator(f"t3:{uid}#item:t0{sha}")
    )
    assert mismatch.found is False and mismatch.reason == "source_error"


def test_excerpt_exported_session_projects_trace_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items: list[dict[str, Any]] = [
        {
            "position": 0,
            "itemId": "u0",
            "kind": "user",
            "text": "check status",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 1,
            "itemId": "th1",
            "kind": "thinking",
            "text": "hidden thought",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 2,
            "itemId": "tc2",
            "kind": "tool_call",
            "toolName": "bash",
            "args": {"cmd": "ls"},
            "isError": False,
            "text": '{"output":"secret-call-output"}',
            "output": "secret-call-output",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 3,
            "itemId": "tr3",
            "kind": "tool_result",
            "isError": False,
            "text": "secret-result-output",
            "output": "secret-result-output",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 4,
            "itemId": "tc4",
            "kind": "tool_call",
            "toolName": "bash",
            "args": {"cmd": "false"},
            "status": "failed",
            "output": "call-boom",
            "finalized": True,
        },
        {
            "position": 5,
            "itemId": "tr5",
            "kind": "tool_result",
            "isError": True,
            "text": "result-boom",
            "output": "result-boom",
            "status": "failed",
            "finalized": True,
        },
        {
            "position": 6,
            "itemId": "n6",
            "kind": "notice",
            "isError": False,
            "text": "hidden background note",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 7,
            "itemId": "n7",
            "kind": "notice",
            "isError": True,
            "text": "disk full",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 8,
            "itemId": "c8",
            "kind": "control",
            "text": "hidden control",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 9,
            "itemId": "a9",
            "kind": "assistant",
            "text": "done",
            "status": "completed",
            "finalized": True,
        },
    ]
    payload = json.dumps({"thread": {"threadId": "thr-exp"}, "items": items}).encode(
        "utf-8"
    )
    expected = render_session_view(
        decode_t3_session_view(payload, view="activity"), view="trace"
    )

    reader_spawns: list[str] = []
    real_open_program = _session_reader.open_program

    def counting_open_program(program: str, *args: Any, **kwargs: Any) -> Any:
        reader_spawns.append(program)
        return real_open_program(program, *args, **kwargs)

    monkeypatch.setattr(_session_reader, "open_program", counting_open_program)

    ref = parse_source_locator("t3:thr-exp#pos:0-9#sha:000000000000")
    excerpt = excerpt_exported_session(ref, payload)

    assert len(reader_spawns) == 1
    assert excerpt == expected
    assert excerpt == (
        "User: check status\n"
        "Tool: bash(cmd=ls)\n"
        "Tool: bash(cmd=false)\n"
        "ToolError: call-boom\n"
        "ToolError: result-boom\n"
        "Notice: disk full\n"
        "Assistant: done"
    )
    assert "secret-call-output" not in excerpt
    assert "secret-result-output" not in excerpt
    assert "hidden thought" not in excerpt
    assert "hidden background note" not in excerpt
    assert "hidden control" not in excerpt

    reader_spawns.clear()
    hidden_ref = parse_source_locator("t3:thr-exp#item:tr3#sha:000000000000")
    assert excerpt_exported_session(hidden_ref, payload) is None
    assert len(reader_spawns) == 1
