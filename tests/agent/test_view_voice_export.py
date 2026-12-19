from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3

import agentkit.agent
from agentkit.agent import _view
from agentkit.agent._cli import main
from agentkit.agent._errors import SessionViewError
from agentkit.agent._proc import ProcOutcome

PENDING = "[Voice message: transcription pending]"
FAILED = "[Voice message: transcription failed]"
TREE_TABLE = "fork_tree_chat_nodes"


def _configure_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    (tmp_path / ".agentkit").mkdir(exist_ok=True)
    (tmp_path / ".agentkit/config.json").write_text(
        '{"transcriptArchive":{"index":"~/index.tsv","packDir":"~"}}'
    )


def _user_rows(
    messages: list[tuple[str, list[dict[str, Any]] | None]],
    *,
    thread_id: str = t3.THREAD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    msg_rows: list[dict[str, Any]] = []
    turn_rows: list[dict[str, Any]] = []
    for idx, (text, transcripts) in enumerate(messages, start=1):
        msg_id = f"m-{idx}"
        payload: dict[str, Any] = {
            "id": msg_id,
            "threadId": thread_id,
            "role": "user",
            "text": text,
        }
        turn_payload: dict[str, Any] = {
            "type": "user_message",
            "messageId": msg_id,
            "text": text,
        }
        if transcripts is not None:
            payload["voiceTranscripts"] = transcripts
            turn_payload["voiceTranscripts"] = transcripts
        msg_rows.append(
            {
                "thread_id": thread_id,
                "message_id": msg_id,
                "role": "user",
                "created_at": f"2026-12-19T18:00:0{idx}Z",
                "payload_json": json.dumps(payload, ensure_ascii=False),
            }
        )
        turn_rows.append(
            {
                "thread_id": thread_id,
                "turn_item_id": f"ti-{idx}",
                "type": "user_message",
                "ordinal": idx,
                "payload_json": json.dumps(turn_payload, ensure_ascii=False),
            }
        )
    return msg_rows, turn_rows


def _tree_row(
    card_id: str,
    seq: int,
    *,
    role: str = "user",
    text: str = "",
    voice: dict[str, Any] | None = None,
    parents: list[str] | None = None,
    quote: str | None = None,
    consolidated_by: str | None = None,
    consolidated_from: list[str] | None = None,
    thread_id: str = t3.THREAD,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "thread_id": thread_id,
        "role": role,
        "text": text,
        "quote": quote,
        "parents_json": json.dumps(parents or []),
        "seq": seq,
        "consolidated_by_id": consolidated_by,
        "consolidated_from_json": (
            json.dumps(consolidated_from) if consolidated_from is not None else None
        ),
        "voice_json": (
            json.dumps(voice, ensure_ascii=False) if voice is not None else None
        ),
    }


def _write_native_codex(
    tmp_path: Path, session_id: str, user_text: str = "raw provider prompt"
) -> None:
    path = tmp_path / f"rollout-2026-12-19-{session_id}.jsonl"
    row = {
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": user_text}],
        },
    }
    path.write_text(json.dumps(row) + "\n")
    with (tmp_path / "index.tsv").open("a") as fh:
        fh.write(f"{path}\tcodex\t{session_id}\towner\tverified\t\n")


def test_archived_chat_reads_projected_voice_text_verbatim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    markdown_voice = (
        "🎵 示例：\n"
        "- item\n"
        "  ```md\n"
        "  [Voice](t3-context://v1/file/file_1)\n"
        "  ```\n"
        "> ```md\n"
        "> [Voice](t3-context://v1/file/file_1)\n"
        "> ```\n"
        f"真实录音：{PENDING} 结尾"
    )
    quoted_marker = f"See `{PENDING}` above.\n\n{FAILED}\n会议记录📝"
    fixture = t3.fixture()
    msg_rows, turn_rows = _user_rows(
        [
            (
                markdown_voice,
                [
                    {
                        "attachmentId": "a1",
                        "fileName": "Voice.wav",
                        "status": "pending",
                        "start": markdown_voice.index(PENDING),
                        "end": markdown_voice.index(PENDING) + len(PENDING),
                        "updatedAt": "2026-12-19T18:00:01Z",
                    }
                ],
            ),
            (
                quoted_marker,
                [
                    {
                        "attachmentId": "a2",
                        "fileName": "Voice.wav",
                        "status": "failed",
                        "start": quoted_marker.index(FAILED),
                        "end": quoted_marker.index(FAILED) + len(FAILED),
                        "error": "timeout",
                        "updatedAt": "2026-12-19T18:00:02Z",
                    },
                    {
                        "attachmentId": "a3",
                        "fileName": "Voice 2.wav",
                        "status": "completed",
                        "start": quoted_marker.index("会议记录📝"),
                        "end": len(quoted_marker),
                        "updatedAt": "2026-12-19T18:00:03Z",
                    },
                ],
            ),
            ("plain message", None),
        ]
    )
    fixture["tables"][t3.PREFIX + "messages"] = msg_rows
    fixture["tables"][t3.PREFIX + "turn_items"] = turn_rows
    raw = t3.write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert [e.text for e in view.events] == [
        markdown_voice,
        quoted_marker,
        "plain message",
    ]
    assert [e.kind for e in view.events] == ["user", "user", "user"]
    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert [e.text for e in trace.events] == [
        markdown_voice,
        quoted_marker,
        "plain message",
    ]
    assert main(["view", "--source", "t3", "--raw", t3.THREAD]) == 0
    assert capsysbinary.readouterr().out == raw


def test_archived_voice_messages_bypass_control_and_notice_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    samples = [
        "/compact 请解释这个命令。",
        "<task-notification> 这个标签做什么用？",
        f"<task-notification> 这个标签\n\n{PENDING}",
        "    print(1)\n\n🎤 这段代码输出什么？",
        "[m-1] First recording.",
        "[m-1] Second recording.",
        "[m-2] agent: Can we ship on Tuesday?",
    ]
    fixture = t3.fixture()
    msg_rows, turn_rows = _user_rows(
        [
            (
                body,
                [
                    {
                        "attachmentId": f"a-{idx}",
                        "fileName": "Voice.wav",
                        "status": "pending" if PENDING in body else "completed",
                        "start": 0,
                        "end": len(body),
                        "updatedAt": "2026-12-19T18:00:00Z",
                    }
                ],
            )
            for idx, body in enumerate(samples, start=1)
        ]
    )
    fixture["tables"][t3.PREFIX + "messages"] = msg_rows
    fixture["tables"][t3.PREFIX + "turn_items"] = turn_rows
    t3.write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert [(e.kind, e.text, e.from_voice) for e in view.events] == [
        ("user", body, True) for body in samples
    ]


def test_archived_design_tree_renders_text_and_consolidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][TREE_TABLE] = [
        _tree_row("c1", 1, text="root text"),
        _tree_row(
            "c2",
            2,
            text="hidden transcript",
            parents=["c1"],
            consolidated_by="c4",
            voice={"status": "completed", "start": 0, "end": 17},
        ),
        _tree_row(
            "c4",
            4,
            role="assistant",
            text="summary card",
            parents=["c1"],
            consolidated_from=["c2"],
            quote="quoted line\nsecond line",
        ),
        _tree_row(
            "c5",
            5,
            text=PENDING,
            parents=["c2"],
            voice={"status": "pending", "start": 0, "end": len(PENDING)},
        ),
        _tree_row(
            "c6",
            6,
            text=f"typed\n\n{FAILED}",
            parents=["c5"],
            voice={"status": "failed", "start": 7, "end": 7 + len(FAILED)},
        ),
        _tree_row(
            "c7",
            7,
            text="树语音转写",
            parents=["c6"],
            voice={"status": "completed", "start": 0, "end": 5},
        ),
    ]
    t3.write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.design_tree_markdown == (
        "## Design Tree\n\n"
        "### User `c1`\n\n"
        "root text\n\n"
        "### Assistant `c4` · Reply to `c1` · Consolidates `c2`\n\n"
        "> quoted line\n"
        "> second line\n\n"
        "summary card\n\n"
        "### User `c5` · Reply to `c4`\n\n"
        f"{PENDING}\n\n"
        "### User `c6` · Reply to `c5`\n\n"
        f"typed\n\n{FAILED}\n\n"
        "### User `c7` · Reply to `c6`\n\n"
        "树语音转写"
    )
    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.design_tree_markdown is None

    assert main(["view", t3.THREAD, "--view", "messages", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["thread"]["design_tree_markdown"] == view.design_tree_markdown
    assert main(["view", t3.THREAD, "--view", "messages"]) == 0
    rendered = capsys.readouterr().out
    assert PENDING in rendered and f"typed\n\n{FAILED}" in rendered


def test_tree_decode_is_lazy_and_validates_tree_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][TREE_TABLE] = [_tree_row("c1", 1, text="x")]
    fixture["tables"][TREE_TABLE][0]["parents_json"] = "{}"
    t3.write(tmp_path, fixture)

    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.events
    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")


def test_messages_prefers_primary_t3_archive_over_native_and_keeps_trace_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    msg_rows, turn_rows = _user_rows(
        [
            (
                "语音转写内容",
                [
                    {
                        "attachmentId": "a1",
                        "fileName": "Voice.wav",
                        "status": "completed",
                        "start": 0,
                        "end": 6,
                        "updatedAt": "2026-12-19T18:00:01Z",
                    }
                ],
            )
        ]
    )
    msg_rows.append(
        {
            "thread_id": t3.THREAD,
            "message_id": "m-2",
            "role": "assistant",
            "created_at": "2026-12-19T18:00:02Z",
            "payload_json": json.dumps(
                {
                    "id": "m-2",
                    "threadId": t3.THREAD,
                    "role": "assistant",
                    "text": "收到",
                },
                ensure_ascii=False,
            ),
        }
    )
    turn_rows.append(
        {
            "thread_id": t3.THREAD,
            "turn_item_id": "ti-2",
            "type": "assistant_message",
            "ordinal": 2,
            "payload_json": json.dumps(
                {
                    "type": "assistant_message",
                    "messageId": "m-2",
                    "text": "收到",
                },
                ensure_ascii=False,
            ),
        }
    )
    fixture["tables"][t3.PREFIX + "messages"] = msg_rows
    fixture["tables"][t3.PREFIX + "turn_items"] = turn_rows
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text="树语音")]
    t3.write(tmp_path, fixture)
    _write_native_codex(tmp_path, t3.NATIVE, "raw provider prompt")
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.provider == "t3"
    assert [e.text for e in messages.events] == ["语音转写内容", "收到"]
    assert messages.design_tree_markdown == "## Design Tree\n\n### User `t1`\n\n树语音"

    limited = agentkit.agent.read_session_view(
        thread_id=t3.THREAD, view="messages", limit=1
    )
    assert limited.provider == "t3"
    assert [e.text for e in limited.events] == ["收到"]

    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.provider == "codex"
    assert [e.text for e in trace.events] == ["raw provider prompt"]


def test_non_voice_stale_t3_snapshot_uses_newer_native_with_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    msg_rows, turn_rows = _user_rows([("First question", None)])
    fixture["tables"][t3.PREFIX + "messages"] = msg_rows
    fixture["tables"][t3.PREFIX + "turn_items"] = turn_rows
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text="tree note")]
    t3.write(tmp_path, fixture)
    native_path = tmp_path / f"rollout-2026-12-19-{t3.NATIVE}.jsonl"
    native_rows = [
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "First question"}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "First answer"}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Follow up"}],
            },
        },
    ]
    native_path.write_text("".join(json.dumps(r) + "\n" for r in native_rows))
    with (tmp_path / "index.tsv").open("a") as fh:
        fh.write(f"{native_path}\tcodex\t{t3.NATIVE}\towner\tverified\t\n")
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.provider == "codex"
    assert [e.text for e in messages.events] == [
        "First question",
        "First answer",
        "Follow up",
    ]
    assert (
        messages.design_tree_markdown == "## Design Tree\n\n### User `t1`\n\ntree note"
    )
    limited = agentkit.agent.read_session_view(
        thread_id=t3.THREAD, view="messages", limit=1
    )
    assert limited.provider == "codex"
    assert [e.text for e in limited.events] == ["Follow up"]


def test_tree_only_t3_archive_falls_back_to_native_dialogue_with_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "messages"] = []
    fixture["tables"][t3.PREFIX + "turn_items"] = []
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text=PENDING)]
    t3.write(tmp_path, fixture)
    _write_native_codex(tmp_path, t3.NATIVE, "native dialogue")
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.provider == "codex"
    assert [e.text for e in messages.events] == ["native dialogue"]
    assert (
        messages.design_tree_markdown == f"## Design Tree\n\n### User `t1`\n\n{PENDING}"
    )


def test_tree_only_t3_archive_without_native_and_ambiguous_alias_native_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "messages"] = []
    fixture["tables"][t3.PREFIX + "turn_items"] = []
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text=FAILED)]
    t3.write(tmp_path, fixture)
    only_tree = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert only_tree.provider == "t3"
    assert only_tree.events == ()
    assert (
        only_tree.design_tree_markdown == f"## Design Tree\n\n### User `t1`\n\n{FAILED}"
    )

    second = t3.fixture("22222222-2222-4222-8222-222222222222")
    t3.write(tmp_path, second)
    _write_native_codex(tmp_path, t3.NATIVE, "direct native")
    direct = agentkit.agent.read_session_view(thread_id=t3.NATIVE, view="messages")
    assert direct.provider == "codex"
    assert [e.text for e in direct.events] == ["direct native"]


def test_unreadable_t3_pack_falls_back_to_readable_native_on_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    t3.write(tmp_path, t3.fixture())
    for pack in tmp_path.glob("*.gz"):
        pack.unlink()
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")

    _write_native_codex(tmp_path, t3.NATIVE, "surviving native dialogue")
    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.provider == "codex"
    assert [e.text for e in messages.events] == ["surviving native dialogue"]


def test_live_t3_messages_pass_through_voice_text_and_design_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    response = {
        "thread": {"threadId": t3.THREAD},
        "items": [
            {"kind": "user", "text": f"Check {PENDING}", "fromVoice": True},
            {"kind": "user", "text": "[m-1] First recording.", "fromVoice": True},
            {"kind": "user", "text": "[m-1] Second recording.", "fromVoice": True},
            {
                "kind": "user",
                "text": "[m-2] agent: Can we ship on Tuesday?",
                "fromVoice": True,
            },
        ],
        "sessionViewV1": {
            "designTreeMarkdown": f"## Design Tree\n\n### User `t1`\n\n{FAILED}"
        },
    }
    monkeypatch.setattr(
        _view,
        "run_process",
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(response).encode(), b"", False, False
        ),
    )
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert [(e.kind, e.text, e.from_voice) for e in view.events] == [
        ("user", f"Check {PENDING}", True),
        ("user", "[m-1] First recording.", True),
        ("user", "[m-1] Second recording.", True),
        ("user", "[m-2] agent: Can we ship on Tuesday?", True),
    ]
    assert view.design_tree_markdown == f"## Design Tree\n\n### User `t1`\n\n{FAILED}"
