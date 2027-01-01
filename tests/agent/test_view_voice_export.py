from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import (
    T3_NATIVE,
    T3_PREFIX,
    T3_THREAD,
    TREE_TABLE,
    setup_t3_archive,
    t3_fixture,
    t3_public_view,
    t3_write,
)
from archive_helpers import (
    TREE_FAILED as FAILED,
)
from archive_helpers import (
    TREE_PENDING as PENDING,
)
from archive_helpers import (
    tree_row as _tree_row,
)
from fake_t3 import serve_t3

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._errors import SessionViewError
from agentkit.agent._proc import ProcOutcome


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup_t3_archive(tmp_path, monkeypatch)


def _user_rows(
    messages: list[tuple[str, list[dict[str, Any]] | None]],
    *,
    thread_id: str = T3_THREAD,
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


def _write_native_codex(
    tmp_path: Path,
    session_id: str,
    messages: list[tuple[str, str]] | str = "raw provider prompt",
) -> None:
    pairs = [("user", messages)] if isinstance(messages, str) else messages
    path = tmp_path / f"rollout-2026-12-19-{session_id}.jsonl"
    rows = [
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": role,
                "content": [
                    {
                        "type": "output_text" if role == "assistant" else "input_text",
                        "text": text,
                    }
                ],
            },
        }
        for role, text in pairs
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with (tmp_path / "index.tsv").open("a") as fh:
        fh.write(f"{path}\tcodex\t{session_id}\towner\tverified\t\n")


def test_archived_chat_reads_projected_voice_text_verbatim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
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
    fixture = t3_fixture()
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
    fixture["tables"][T3_PREFIX + "messages"] = msg_rows
    fixture["tables"][T3_PREFIX + "turn_items"] = turn_rows
    raw = t3_write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert [e.text for e in view.events] == [
        markdown_voice,
        quoted_marker,
        "plain message",
    ]
    assert [e.kind for e in view.events] == ["user", "user", "user"]
    trace = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="trace")
    assert [e.text for e in trace.events] == [
        markdown_voice,
        quoted_marker,
        "plain message",
    ]
    assert main(["view", "--source", "t3", "--raw", T3_THREAD]) == 0
    assert capsysbinary.readouterr().out == raw


def test_archived_voice_message_marks_selections(tmp_path: Path) -> None:
    marker = "[Voice](t3-context://v1/file/file_1)"
    fixture = t3_fixture()
    msg_rows, turn_rows = _user_rows(
        [
            (
                marker,
                [
                    {
                        "attachmentId": "a1",
                        "status": "completed",
                        "transcript": "Rename this to that.",
                        "selectionOffsets": [7],
                    }
                ],
            )
        ]
    )
    context = {
        "version": 1,
        "records": [
            {"kind": "file", "contextId": "file_1", "attachmentId": "a1"},
            {
                "kind": "fork-live-voice",
                "contextId": "voice_1",
                "payload": {"selections": [{"atMs": 900, "text": "save button"}]},
            },
        ],
    }
    for row in (*msg_rows, *turn_rows):
        payload = json.loads(row["payload_json"])
        payload["voiceTranscripts"] = {"a1": payload["voiceTranscripts"][0]}
        payload["context"] = context
        row["payload_json"] = json.dumps(payload)
    fixture["tables"][T3_PREFIX + "messages"] = msg_rows
    fixture["tables"][T3_PREFIX + "turn_items"] = turn_rows
    t3_write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert [e.text for e in view.events] == [
        'Rename [selected: "save button"] this to that.'
    ]


def test_archived_voice_messages_bypass_control_and_notice_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = [
        "/compact 请解释这个命令。",
        "<task-notification> 这个标签做什么用？",
        f"<task-notification> 这个标签\n\n{PENDING}",
        "    print(1)\n\n🎤 这段代码输出什么？",
        "[m-1] First recording.",
        "[m-1] Second recording.",
        "[m-2] agent: Can we ship on Tuesday?",
    ]
    fixture = t3_fixture()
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
    fixture["tables"][T3_PREFIX + "messages"] = msg_rows
    fixture["tables"][T3_PREFIX + "turn_items"] = turn_rows
    t3_write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert [(e.kind, e.text, e.from_voice) for e in view.events] == [
        ("user", body, True) for body in samples
    ]


def test_archived_design_tree_renders_text_and_consolidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = t3_fixture()
    fixture["tables"][TREE_TABLE] = [
        {
            k: v
            for k, v in _tree_row("c1", 1, text="root text").items()
            if k != "voice_attachment_json"
        },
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
    t3_write(tmp_path, fixture)

    view = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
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
    trace = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="trace")
    assert trace.design_tree_markdown is None

    assert main(["view", T3_THREAD, "--view", "messages", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["thread"]["design_tree_markdown"] == view.design_tree_markdown
    assert main(["view", T3_THREAD, "--view", "messages"]) == 0
    rendered = capsys.readouterr().out
    assert PENDING in rendered and f"typed\n\n{FAILED}" in rendered


def test_tree_decode_is_lazy_and_validates_tree_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = t3_fixture()
    fixture["tables"][TREE_TABLE] = [_tree_row("c1", 1, text="x")]
    fixture["tables"][TREE_TABLE][0]["parents_json"] = "{}"
    t3_write(tmp_path, fixture)

    trace = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="trace")
    assert trace.events
    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")


def test_existing_source_precedence_preserved_for_voice_and_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = t3_fixture()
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
            "thread_id": T3_THREAD,
            "message_id": "m-2",
            "role": "assistant",
            "created_at": "2026-12-19T18:00:02Z",
            "payload_json": json.dumps(
                {
                    "id": "m-2",
                    "threadId": T3_THREAD,
                    "role": "assistant",
                    "text": "收到",
                },
                ensure_ascii=False,
            ),
        }
    )
    turn_rows.append(
        {
            "thread_id": T3_THREAD,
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
    fixture["tables"][T3_PREFIX + "messages"] = msg_rows
    fixture["tables"][T3_PREFIX + "turn_items"] = turn_rows
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text="树语音")]
    t3_write(tmp_path, fixture)

    offline = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert offline.provider == "t3"
    assert [(e.text, e.from_voice) for e in offline.events] == [
        ("语音转写内容", True),
        ("收到", None),
    ]
    assert offline.design_tree_markdown == "## Design Tree\n\n### User `t1`\n\n树语音"

    _write_native_codex(
        tmp_path,
        T3_NATIVE,
        [
            ("user", "[Voice](t3-context://v1/file/file_audio)"),
            ("assistant", "收到"),
            ("user", "Follow up"),
            ("assistant", "Answer after snapshot"),
        ],
    )
    t3_public_view(
        monkeypatch,
        T3_THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": T3_NATIVE}]},
    )

    mapped = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert mapped.provider == "codex"
    assert [e.text for e in mapped.events] == [
        "[Voice](t3-context://v1/file/file_audio)",
        "收到",
        "Follow up",
        "Answer after snapshot",
    ]
    limited = agentkit.agent.read_session_view(
        thread_id=T3_THREAD, view="messages", limit=1
    )
    assert limited.provider == "codex"
    assert [e.text for e in limited.events] == ["Answer after snapshot"]

    assert (
        main(["view", T3_THREAD, "--source", "t3", "--view", "messages", "--json"]) == 0
    )
    explicit = json.loads(capsys.readouterr().out)
    assert explicit["provider"] == "t3"
    assert [e["text"] for e in explicit["events"]] == ["语音转写内容", "收到"]
    assert (
        explicit["thread"]["design_tree_markdown"]
        == "## Design Tree\n\n### User `t1`\n\n树语音"
    )


def test_tree_only_t3_archive_without_native_and_ambiguous_alias_native_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = t3_fixture()
    fixture["tables"][T3_PREFIX + "messages"] = []
    fixture["tables"][T3_PREFIX + "turn_items"] = []
    fixture["tables"][TREE_TABLE] = [_tree_row("t1", 1, text=FAILED)]
    t3_write(tmp_path, fixture)
    only_tree = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert only_tree.provider == "t3"
    assert only_tree.events == ()
    assert (
        only_tree.design_tree_markdown == f"## Design Tree\n\n### User `t1`\n\n{FAILED}"
    )

    second = t3_fixture("22222222-2222-4222-8222-222222222222")
    t3_write(tmp_path, second)
    _write_native_codex(tmp_path, T3_NATIVE, "direct native")
    direct = agentkit.agent.read_session_view(thread_id=T3_NATIVE, view="messages")
    assert direct.provider == "codex"
    assert [e.text for e in direct.events] == ["direct native"]


def test_unreadable_t3_pack_still_uses_surviving_native_on_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3_write(tmp_path, t3_fixture())
    for pack in tmp_path.glob("*.gz"):
        pack.unlink()
    t3_public_view(
        monkeypatch,
        T3_THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": T3_NATIVE}]},
    )

    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")

    _write_native_codex(tmp_path, T3_NATIVE, "surviving native dialogue")
    messages = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert messages.provider == "codex"
    assert [e.text for e in messages.events] == ["surviving native dialogue"]


def test_live_t3_messages_pass_through_voice_text_and_design_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = {
        "thread": {"threadId": T3_THREAD},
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
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(response).encode(), b"", False, False
        ),
    )
    view = agentkit.agent.read_session_view(thread_id=T3_THREAD, view="messages")
    assert [(e.kind, e.text, e.from_voice) for e in view.events] == [
        ("user", f"Check {PENDING}", True),
        ("user", "[m-1] First recording.", True),
        ("user", "[m-1] Second recording.", True),
        ("user", "[m-2] agent: Can we ship on Tuesday?", True),
    ]
    assert view.design_tree_markdown == f"## Design Tree\n\n### User `t1`\n\n{FAILED}"
