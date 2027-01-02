from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import (
    PACK_CLAUDE,
    T3_PREFIX,
    t3_encode,
    t3_fixture,
    t3_public_view,
    t3_write,
)
from fake_t3 import serve_t3

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import ARCHIVE_DIR_ENV, ARCHIVE_INDEX_ENV

LOGICAL = "thread:logical:chat-1"
FAST_PHYS = f"voice-fast:{LOGICAL}"
WORKER_PHYS = "logical-runner:worker-a"
NAT_MAIN_1 = "11111111-1111-4111-8111-111111111111"
NAT_MAIN_2 = "22222222-2222-4222-8222-222222222222"
NAT_WORKER = "33333333-3333-4333-8333-333333333333"
ABSENT = ProcOutcome(1, b"", b"unavailable", False, False)


def _claude_jsonl(*pairs: tuple[str, str, str]) -> str:
    rows = []
    for role, text, ts in pairs:
        rows.append(
            json.dumps(
                {
                    "type": role,
                    "timestamp": ts,
                    "message": {"role": role, "content": text},
                }
            )
        )
    return "\n".join(rows) + "\n"


def _codex_jsonl(*pairs: tuple[str, str, str]) -> str:
    rows = []
    for role, text, ts in pairs:
        ctype = "output_text" if role == "assistant" else "input_text"
        rows.append(
            json.dumps(
                {
                    "type": "response_item",
                    "timestamp": ts,
                    "payload": {
                        "type": "message",
                        "role": role,
                        "content": [{"type": ctype, "text": text}],
                    },
                }
            )
        )
    return "\n".join(rows) + "\n"


def _archive_native(home: Path, uid: str, provider: str, data: str) -> Path:
    key = f"transcripts/{provider}/2026-01-01/{uid}"
    name = f"rollout-2026-01-01-{uid}.jsonl" if provider == "codex" else f"{uid}.jsonl"
    with (home / "index.tsv").open("a", encoding="utf-8") as index:
        print(f"store:{key}\t{provider}\t{uid}\towner\tverified\t{name}", file=index)
    path = home / "archive" / key / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


def _create_t3_sqlite(base: Path, *, schema: str = "v2") -> Path:
    db_path = base / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE orchestration_v2_projection_provider_threads (
                provider_thread_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                driver TEXT,
                status TEXT,
                first_run_ordinal INTEGER,
                last_run_ordinal INTEGER,
                updated_at TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE orchestration_v2_projection_run_attempts (
                attempt_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                provider_thread_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                status TEXT,
                payload_json TEXT NOT NULL
            );
            """
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?)",
            (LOGICAL, json.dumps({"id": LOGICAL})),
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES "
            "('pt-1', ?, 'claude', 'claudeAgent', 'idle', 1, 2, '2026-01-01T00:01:00Z', ?)",
            (
                LOGICAL,
                json.dumps(
                    {
                        "nativeThreadRef": {
                            "driver": "claudeAgent",
                            "nativeId": NAT_MAIN_1,
                            "strength": "strong",
                        }
                    }
                ),
            ),
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES "
            "('pt-2', ?, 'codex', 'codex', 'idle', 3, 4, '2026-01-01T00:02:00Z', ?)",
            (
                LOGICAL,
                json.dumps(
                    {
                        "nativeThreadRef": {
                            "driver": "codex",
                            "nativeId": NAT_MAIN_2,
                            "strength": "strong",
                        }
                    }
                ),
            ),
        )
        if schema == "legacy":
            return db_path
        if schema == "mid":
            db.executescript(
                """
                CREATE TABLE fork_logical_session_runners (
                    thread_id TEXT NOT NULL,
                    runner_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    physical_thread_id TEXT NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (thread_id, runner_id)
                );
                """
            )
            db.executemany(
                "INSERT INTO fork_logical_session_runners VALUES (?, ?, ?, ?, 1, 'active', '2026-01-01T00:00:00Z')",
                [
                    (LOGICAL, "primary", "primary", LOGICAL),
                    (LOGICAL, "fast", "fast", FAST_PHYS),
                ],
            )
            return db_path

        db.executescript(
            """
            CREATE TABLE fork_logical_session_runners (
                thread_id TEXT NOT NULL,
                runner_id TEXT NOT NULL,
                role TEXT NOT NULL,
                physical_thread_id TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                updated_at TEXT NOT NULL,
                name TEXT NOT NULL DEFAULT '',
                receives_user_messages INTEGER NOT NULL DEFAULT 0,
                can_manage_runners INTEGER NOT NULL DEFAULT 0,
                task TEXT,
                PRIMARY KEY (thread_id, runner_id)
            );
            """
        )
        db.executemany(
            "INSERT INTO fork_logical_session_runners VALUES "
            "(?, ?, ?, ?, 1, ?, '2026-01-01T00:00:00Z', ?, ?, ?, ?)",
            [
                (LOGICAL, "primary", "primary", LOGICAL, "active", "main", 1, 1, None),
                (LOGICAL, "fast", "fast", FAST_PHYS, "active", "voice", 1, 0, None),
                (
                    LOGICAL,
                    "wrk-1",
                    "worker",
                    WORKER_PHYS,
                    "active",
                    "frontend",
                    0,
                    0,
                    "Build dashboard UI",
                ),
            ],
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES "
            "('pt-w', ?, 'claude', 'claudeAgent', 'idle', 1, 1, '2026-01-01T00:03:00Z', ?)",
            (
                WORKER_PHYS,
                json.dumps(
                    {
                        "nativeThreadRef": {
                            "driver": "claudeAgent",
                            "nativeId": NAT_WORKER,
                            "strength": "strong",
                        }
                    }
                ),
            ),
        )
    return db_path


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("T3CODE_HOME", raising=False)
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    serve_t3(monkeypatch, lambda *a, **kw: ABSENT)


def test_sqlite_lists_runners_and_drills_into_worker_and_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _create_t3_sqlite(tmp_path, schema="v2")
    assert main(["view", LOGICAL, "--runners", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["thread_id"] == LOGICAL
    assert listed["source"] == "sqlite"
    assert [r["name"] for r in listed["runners"]] == ["main", "voice", "frontend"]
    assert [s["session_id"] for s in listed["runners"][0]["native_sessions"]] == [
        NAT_MAIN_1,
        NAT_MAIN_2,
    ]
    assert listed["runners"][2]["task"] == "Build dashboard UI"
    assert listed["runners"][2]["receives_user_messages"] is False

    assert main(["view", WORKER_PHYS, "--runners"]) == 0
    text = capsys.readouterr().out
    assert f"Thread: {LOGICAL}" in text and "Runner: frontend" in text

    def show_thread(cmd: list[str], **kwargs: Any) -> ProcOutcome:
        tid = cmd[-1]
        payload = {
            "thread": {"threadId": tid, "providerInstanceId": "claude"},
            "items": [{"kind": "assistant", "text": f"trace-of:{tid}"}],
        }
        return ProcOutcome(0, json.dumps(payload).encode(), b"", False, False)

    serve_t3(monkeypatch, show_thread)
    worker_view = agentkit.agent.read_session_view(thread_id=LOGICAL, runner="frontend")
    assert [e.text for e in worker_view.events] == [f"trace-of:{WORKER_PHYS}"]
    assert worker_view.thread is not None
    assert worker_view.thread["logical_thread_id"] == LOGICAL
    assert worker_view.thread["runner_name"] == "frontend"
    assert worker_view.thread["physical_thread_id"] == WORKER_PHYS

    local_worker = tmp_path / ".claude" / "projects" / "demo" / f"{NAT_WORKER}.jsonl"
    local_worker.parent.mkdir(parents=True)
    local_worker.write_text(
        _claude_jsonl(
            ("user", "worker prompt", "2026-01-01T00:03:00Z"),
            ("assistant", "worker raw reply", "2026-01-01T00:03:05Z"),
        ),
        encoding="utf-8",
    )
    raw = agentkit.agent.read_session_view(
        thread_id=LOGICAL,
        runner="frontend",
        native_session=NAT_WORKER,
        start_line=2,
    )
    assert raw.source == "local"
    assert [e.text for e in raw.events] == ["worker raw reply"]
    assert raw.thread is not None
    assert raw.thread["native_session"]["session_id"] == NAT_WORKER

    with pytest.raises(SessionViewError, match="available_runners"):
        agentkit.agent.read_session_view(thread_id=LOGICAL, runner="missing")


@pytest.mark.parametrize("schema", ["legacy", "mid"])
def test_sqlite_backward_compatibility_with_older_schemas(
    tmp_path: Path, schema: str
) -> None:
    _create_t3_sqlite(tmp_path, schema=schema)
    info = agentkit.agent.list_session_runners(LOGICAL)
    assert info.source == "sqlite"
    if schema == "legacy":
        assert [r.name for r in info.runners] == ["main"]
    else:
        assert [r.name for r in info.runners] == ["main", "voice"]
    assert [s.session_id for s in info.native_sessions] == [NAT_MAIN_1, NAT_MAIN_2]


def test_session_view_v1_runners_and_native_drilldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive_native(
        tmp_path,
        NAT_WORKER,
        "claude",
        _claude_jsonl(("user", "from archive", "2026-01-01T00:01:00Z")),
    )
    t3_public_view(
        monkeypatch,
        LOGICAL,
        {
            "runners": [
                {
                    "runnerId": "primary",
                    "name": "main",
                    "role": "primary",
                    "physicalThreadId": LOGICAL,
                    "status": "active",
                },
                {
                    "runnerId": "wrk-1",
                    "name": "backend",
                    "role": "worker",
                    "physicalThreadId": WORKER_PHYS,
                    "status": "active",
                    "nativeSessions": [{"provider": "claude", "sessionId": NAT_WORKER}],
                },
            ]
        },
    )
    info = agentkit.agent.list_session_runners(LOGICAL)
    assert info.source == "t3"
    assert [r.name for r in info.runners] == ["main", "backend"]
    drilled = agentkit.agent.read_session_view(
        thread_id=LOGICAL, runner="backend", native_session=f"claude:{NAT_WORKER}"
    )
    assert drilled.source == "archive"
    assert [e.text for e in drilled.events] == ["from archive"]


def test_one_to_many_archive_fallback_prefers_t3thread1_and_supports_select_or_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3_public_view(
        monkeypatch,
        LOGICAL,
        {
            "nativeSessions": [
                {"provider": "claude", "sessionId": NAT_MAIN_1},
                {"provider": "codex", "sessionId": NAT_MAIN_2},
            ]
        },
    )
    _archive_native(
        tmp_path,
        NAT_MAIN_1,
        "claude",
        _claude_jsonl(
            ("user", "part 1 ask", "2026-01-01T00:01:00Z"),
            ("assistant", "part 1 reply", "2026-01-01T00:01:10Z"),
        ),
    )
    _archive_native(
        tmp_path,
        NAT_MAIN_2,
        "codex",
        _codex_jsonl(
            ("user", "part 2 ask", "2026-01-01T00:02:00Z"),
            ("assistant", "part 2 reply", "2026-01-01T00:02:10Z"),
        ),
    )

    with pytest.raises(SessionViewError, match="located"):
        agentkit.agent.read_session_view(thread_id=LOGICAL)

    selected = agentkit.agent.read_session_view(
        thread_id=LOGICAL, native_session=NAT_MAIN_2, view="messages"
    )
    assert selected.provider == "codex"
    assert [e.text for e in selected.events] == ["part 2 ask", "part 2 reply"]

    merged = agentkit.agent.read_session_view(
        thread_id=LOGICAL, merge_native=True, view="messages"
    )
    assert merged.provider == "t3"
    assert merged.thread is not None and merged.thread["merged"] is True
    assert [e.text for e in merged.events] == [
        "part 1 ask",
        "part 1 reply",
        "part 2 ask",
        "part 2 reply",
    ]
    limited = agentkit.agent.read_session_view(
        thread_id=LOGICAL, merge_native=True, view="messages", limit=2
    )
    assert [e.text for e in limited.events] == ["part 2 ask", "part 2 reply"]

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / ".agentkit" / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"transcriptArchive": {"packDir": str(tmp_path)}}))
    t3_write(tmp_path, t3_fixture(LOGICAL))
    logical_log = agentkit.agent.read_session_view(thread_id=LOGICAL, view="messages")
    assert logical_log.provider == "t3"
    assert [e.text for e in logical_log.events] == ["问\n?", "ok"]


def test_archived_t3thread1_runners_and_send_to_user_messages_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / ".agentkit" / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"transcriptArchive": {"packDir": str(tmp_path)}}))

    data = t3_fixture(LOGICAL)
    data["tables"]["fork_logical_session_runners"] = [
        {
            "thread_id": LOGICAL,
            "runner_id": "primary",
            "role": "primary",
            "physical_thread_id": LOGICAL,
            "status": "active",
            "name": "main",
            "receives_user_messages": 1,
            "can_manage_runners": 1,
            "task": None,
        },
        {
            "thread_id": LOGICAL,
            "runner_id": "wrk-1",
            "role": "worker",
            "physical_thread_id": WORKER_PHYS,
            "status": "active",
            "name": "frontend",
            "receives_user_messages": 0,
            "can_manage_runners": 0,
            "task": "Ship UI",
        },
    ]
    turns = data["tables"][T3_PREFIX + "turn_items"]
    turns[2]["payload_json"] = t3_encode(
        {"type": "assistant_message", "messageId": "a", "text": "[SILENT]"}
    )
    data["tables"][T3_PREFIX + "messages"][0]["payload_json"] = t3_encode(
        {"id": "a", "threadId": LOGICAL, "role": "assistant", "text": "[SILENT]"}
    )
    turns.insert(
        2,
        {
            "thread_id": LOGICAL,
            "ordinal": 2,
            "turn_item_id": "voice-duplex:msg-1",
            "type": "dynamic_tool",
            "status": "completed",
            "payload_json": t3_encode(
                {
                    "type": "dynamic_tool",
                    "threadId": LOGICAL,
                    "parentItemId": "1",
                    "toolName": "mcp__t3-code__send_to_user",
                    "input": {"message": "Worker finished the chart."},
                    "output": {
                        "sentMessage": "Worker finished the chart.",
                        "message": "Shown to the user.",
                    },
                }
            ),
        },
    )
    turns.insert(
        3,
        {
            "thread_id": LOGICAL,
            "ordinal": 2,
            "turn_item_id": "voice-duplex:msg-err",
            "type": "dynamic_tool",
            "status": "failed",
            "payload_json": t3_encode(
                {
                    "type": "dynamic_tool",
                    "threadId": LOGICAL,
                    "parentItemId": "1",
                    "toolName": "mcp__t3-code__send_to_user",
                    "input": {"message": "Rejected draft."},
                    "output": {
                        "isError": True,
                        "sentMessage": "Rejected draft.",
                    },
                }
            ),
        },
    )
    t3_write(tmp_path, data)
    worker_data = t3_fixture(WORKER_PHYS)
    worker_data["tables"][T3_PREFIX + "messages"][0]["payload_json"] = t3_encode(
        {"id": "a", "threadId": WORKER_PHYS, "role": "assistant", "text": "worker-only"}
    )
    worker_data["tables"][T3_PREFIX + "turn_items"][2]["payload_json"] = t3_encode(
        {"type": "assistant_message", "messageId": "a", "text": "worker-only"}
    )
    t3_write(tmp_path, worker_data)

    msgs = agentkit.agent.read_session_view(thread_id=LOGICAL, view="messages")
    assert [e.text for e in msgs.events] == ["问\n?", "Worker finished the chart."]

    info = agentkit.agent.list_session_runners(LOGICAL)
    assert info.source == "archive"
    assert [r.name for r in info.runners] == ["main", "frontend"]
    assert info.runners[1].native_sessions

    worker_archived = agentkit.agent.read_session_view(
        thread_id=LOGICAL, runner="frontend", view="messages"
    )
    assert [e.text for e in worker_archived.events] == ["问\n?", "worker-only"]


def test_cli_flag_validation_for_logical_options(tmp_path: Path) -> None:
    sample = tmp_path / "s.jsonl"
    sample.write_text(PACK_CLAUDE, encoding="utf-8")
    for flags in (
        ["view", LOGICAL, "--runners", "--view", "messages"],
        ["view", LOGICAL, "--runners", "--runner", "main"],
        ["view", LOGICAL, "--native-session", NAT_MAIN_1, "--merge-native"],
        ["view", "--path", str(sample), "--runner", "main"],
        ["view", "--path", str(sample), "--merge-native"],
    ):
        assert main(flags) == 1
    with pytest.raises(ConfigError):
        agentkit.agent.read_session_view(
            thread_id=LOGICAL, native_session=NAT_MAIN_1, merge_native=True
        )
