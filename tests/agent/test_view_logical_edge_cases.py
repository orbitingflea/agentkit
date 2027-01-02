from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from archive_helpers import (
    T3_PREFIX,
    setup_t3_archive,
    t3_fixture,
    t3_write,
)
from fake_t3 import serve_t3
from fakes import write_config

import agentkit.agent
from agentkit.agent import (
    SessionViewError,
    list_session_runners,
    read_session_view,
    render_session_view,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import ARCHIVE_DIR_ENV, ARCHIVE_INDEX_ENV
from agentkit.cli import main as cli_main

LOGICAL = "thread:logical:edge-1"
WORKER_PHYS = "logical-runner:edge-worker-1"
NAT_1 = "1111aaaa-1111-4111-8111-111111111111"
NAT_2 = "2222bbbb-2222-4222-8222-222222222222"


def _write_claude_jsonl(path: Path, pairs: list[tuple[str, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for user_text, asst_text, ts_u, ts_a in pairs:
        rows.append(
            json.dumps(
                {
                    "type": "user",
                    "timestamp": ts_u,
                    "message": {"role": "user", "content": user_text},
                }
            )
        )
        rows.append(
            json.dumps(
                {
                    "type": "assistant",
                    "timestamp": ts_a,
                    "message": {"role": "assistant", "content": asst_text},
                }
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_codex_jsonl(path: Path, pairs: list[tuple[str, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for user_text, asst_text, ts_u, ts_a in pairs:
        rows.append(
            json.dumps(
                {
                    "type": "response_item",
                    "timestamp": ts_u,
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": user_text}],
                    },
                }
            )
        )
        rows.append(
            json.dumps(
                {
                    "type": "response_item",
                    "timestamp": ts_a,
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": asst_text}],
                    },
                }
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_cli_runners_accepts_path_like_explicit_thread_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path_like_id = str(tmp_path / "thread.jsonl")
    Path(path_like_id).write_text("{}", encoding="utf-8")
    payload = {
        "thread": {"threadId": path_like_id},
        "items": [],
        "sessionViewV1": {
            "nativeSessions": [{"provider": "claude", "sessionId": NAT_1}]
        },
    }
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(payload).encode(), b"", False, False
        ),
    )
    rc = cli_main(["view", "--thread", path_like_id, "--runners", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["thread_id"] == path_like_id
    assert parsed["native_sessions"][0]["session_id"] == NAT_1


def test_split_child_send_to_user_and_execute_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "thread": {"threadId": LOGICAL},
        "items": [
            {"position": 0, "kind": "user", "text": "go", "finalized": True},
            {
                "position": 1,
                "kind": "tool_call",
                "parentItemId": "parent-1",
                "callId": "call-send-1",
                "toolName": "mcp__t3-code__send_to_user",
                "text": "",
                "finalized": True,
            },
            {
                "position": 2,
                "kind": "tool_result",
                "parentItemId": "parent-1",
                "callId": "call-send-1",
                "output": json.dumps({"sentMessage": "Split child reply."}),
                "finalized": True,
            },
            {
                "position": 3,
                "kind": "tool_call",
                "callId": "call-exec-1",
                "toolName": "execute",
                "output": json.dumps({"sentMessage": "Should not leak."}),
                "text": "",
                "finalized": True,
            },
        ],
    }
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(payload).encode(), b"", False, False
        ),
    )
    view = read_session_view(thread_id=LOGICAL, view="messages")
    assert [(e.kind, e.text) for e in view.events] == [
        ("user", "go"),
        ("assistant", "Split child reply."),
    ]


def test_remote_runners_and_empty_sqlite_not_shadowing_live_t3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "t3base"
    db_path = base / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            f"CREATE TABLE {T3_PREFIX}threads (thread_id TEXT PRIMARY KEY, payload_json TEXT)"
        )
        db.execute(f"INSERT INTO {T3_PREFIX}threads VALUES (?, '{{}}')", (LOGICAL,))

    payload = {
        "thread": {"threadId": LOGICAL},
        "items": [],
        "sessionViewV1": {
            "designTreeMarkdown": "## Tree",
            "runners": [
                {
                    "runnerId": "primary",
                    "name": "main",
                    "role": "primary",
                    "physicalThreadId": LOGICAL,
                    "status": "active",
                },
                {
                    "runnerId": "wrk-remote",
                    "name": "remote-worker",
                    "role": "worker",
                    "physicalThreadId": WORKER_PHYS,
                    "status": "active",
                    "nativeSessions": [{"provider": "codex", "sessionId": NAT_2}],
                },
            ],
        },
    }
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(payload).encode(), b"", False, False
        ),
    )

    local_info = list_session_runners(LOGICAL, base_dir=base)
    assert local_info.source == "t3"
    assert [r.name for r in local_info.runners] == ["main", "remote-worker"]

    remote_info = list_session_runners(LOGICAL, environment_id="env-vps")
    assert remote_info.source == "t3"
    assert [r.name for r in remote_info.runners] == ["main", "remote-worker"]
    assert [r.session_id for r in remote_info.native_sessions] == [NAT_2]

    remote_msg = read_session_view(
        thread_id=LOGICAL, environment_id="env-vps", view="messages"
    )
    assert remote_msg.design_tree_markdown is None


def test_merge_native_timestamp_order_render_sqlite_and_t3thread1_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    write_config(
        tmp_path,
        {
            "transcriptArchive": {
                "dir": str(tmp_path / "archive"),
                "index": str(tmp_path / "index.tsv"),
                "packDir": str(tmp_path),
            }
        },
    )
    p1 = tmp_path / "archive" / "claude" / f"{NAT_1}.jsonl"
    p2 = tmp_path / "archive" / "codex" / f"{NAT_2}.jsonl"
    _write_claude_jsonl(
        p1,
        [
            (
                "at 1.5s",
                "after 1.5s",
                "2026-01-01T00:00:01.500Z",
                "2026-01-01T00:00:02Z",
            )
        ],
    )
    _write_codex_jsonl(
        p2,
        [
            (
                "offset 0.5s",
                "at 1.0s",
                "2026-01-01T02:00:00.500+02:00",
                "2026-01-01T00:00:01Z",
            )
        ],
    )
    index = tmp_path / "index.tsv"
    index.write_text(
        "\n".join(
            [
                f"store:claude\tclaude\t{NAT_1}\towner\tverified\t{NAT_1}.jsonl",
                f"store:codex\tcodex\t{NAT_2}\towner\tverified\t{NAT_2}.jsonl",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    base = tmp_path / "t3base"
    db_path = base / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            f"""
            CREATE TABLE {T3_PREFIX}threads (thread_id TEXT PRIMARY KEY, payload_json TEXT);
            CREATE TABLE {T3_PREFIX}provider_threads (
                provider_thread_id TEXT PRIMARY KEY,
                thread_id TEXT,
                provider TEXT,
                driver TEXT,
                payload_json TEXT
            );
            """
        )
        db.execute(f"INSERT INTO {T3_PREFIX}threads VALUES (?, '{{}}')", (LOGICAL,))
        db.executemany(
            f"INSERT INTO {T3_PREFIX}provider_threads VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "pt-1",
                    LOGICAL,
                    "claude",
                    "claudeAgent",
                    json.dumps(
                        {
                            "nativeThreadRef": {
                                "driver": "claudeAgent",
                                "nativeId": NAT_1,
                                "strength": "strong",
                            }
                        }
                    ),
                ),
                (
                    "pt-2",
                    LOGICAL,
                    "codex",
                    "codex",
                    json.dumps(
                        {
                            "nativeThreadRef": {
                                "driver": "codex",
                                "nativeId": NAT_2,
                                "strength": "strong",
                            }
                        }
                    ),
                ),
            ],
        )

    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    merged = read_session_view(
        thread_id=LOGICAL, base_dir=base, merge_native=True, view="messages"
    )
    assert merged.provider == "t3"
    assert [e.text for e in merged.events] == [
        "offset 0.5s",
        "at 1.0s",
        "at 1.5s",
        "after 1.5s",
    ]
    rendered = render_session_view(merged)
    assert "User: offset 0.5s" in rendered
    assert "Assistant: after 1.5s" in rendered

    t3_write(tmp_path, t3_fixture(LOGICAL))
    preferred = read_session_view(
        thread_id=LOGICAL, base_dir=base, merge_native=True, view="messages"
    )
    assert preferred.thread is not None
    assert preferred.thread.get("format") == "t3thread1"


def test_archive_runner_discovery_rejects_unowned_rows_and_bad_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_t3_archive(tmp_path, monkeypatch)
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    bad = t3_fixture(LOGICAL)
    bad["metadata"]["aliases"] = [["claudeAgent", NAT_1]]
    t3_write(tmp_path, bad)
    with pytest.raises(SessionViewError):
        agentkit.agent.list_session_runners(LOGICAL)


def test_runner_merge_native_isolates_selected_runner_from_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    p_main = tmp_path / "archive" / "claude" / f"{NAT_1}.jsonl"
    p_worker = tmp_path / "archive" / "codex" / f"{NAT_2}.jsonl"
    _write_claude_jsonl(
        p_main,
        [
            (
                "MAIN PRIVATE",
                "MAIN REPLY",
                "2026-01-01T00:00:01Z",
                "2026-01-01T00:00:02Z",
            )
        ],
    )
    _write_codex_jsonl(
        p_worker,
        [
            (
                "WORKER ONLY",
                "WORKER REPLY",
                "2026-01-01T00:00:03Z",
                "2026-01-01T00:00:04Z",
            )
        ],
    )
    (tmp_path / "index.tsv").write_text(
        "\n".join(
            [
                f"store:claude\tclaude\t{NAT_1}\towner\tverified\t{NAT_1}.jsonl",
                f"store:codex\tcodex\t{NAT_2}\towner\tverified\t{NAT_2}.jsonl",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    base = tmp_path / "t3base"
    db_path = base / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            f"""
            CREATE TABLE {T3_PREFIX}threads (thread_id TEXT PRIMARY KEY, payload_json TEXT);
            CREATE TABLE {T3_PREFIX}provider_threads (
                provider_thread_id TEXT PRIMARY KEY,
                thread_id TEXT,
                provider TEXT,
                driver TEXT,
                payload_json TEXT
            );
            CREATE TABLE fork_logical_session_runners (
                thread_id TEXT,
                runner_id TEXT,
                role TEXT,
                physical_thread_id TEXT,
                status TEXT,
                name TEXT
            );
            """
        )
        db.execute(f"INSERT INTO {T3_PREFIX}threads VALUES (?, '{{}}')", (LOGICAL,))
        db.executemany(
            "INSERT INTO fork_logical_session_runners VALUES (?, ?, ?, ?, 'active', ?)",
            [
                (LOGICAL, "primary", "primary", LOGICAL, "main"),
                (LOGICAL, "wrk-fe", "worker", WORKER_PHYS, "frontend"),
            ],
        )
        db.executemany(
            f"INSERT INTO {T3_PREFIX}provider_threads VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "pt-m",
                    LOGICAL,
                    "claude",
                    "claudeAgent",
                    json.dumps(
                        {
                            "nativeThreadRef": {
                                "driver": "claudeAgent",
                                "nativeId": NAT_1,
                                "strength": "strong",
                            }
                        }
                    ),
                ),
                (
                    "pt-w",
                    WORKER_PHYS,
                    "codex",
                    "codex",
                    json.dumps(
                        {
                            "nativeThreadRef": {
                                "driver": "codex",
                                "nativeId": NAT_2,
                                "strength": "strong",
                            }
                        }
                    ),
                ),
            ],
        )

    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    fe_view = read_session_view(
        thread_id=LOGICAL,
        base_dir=base,
        runner="frontend",
        merge_native=True,
        view="messages",
    )
    assert [e.text for e in fe_view.events] == ["WORKER ONLY", "WORKER REPLY"]
    assert fe_view.thread is not None
    assert fe_view.thread["runner_name"] == "frontend"

    direct_phys = read_session_view(
        thread_id=WORKER_PHYS,
        base_dir=base,
        merge_native=True,
        view="messages",
    )
    assert [e.text for e in direct_phys.events] == ["WORKER ONLY", "WORKER REPLY"]


def test_remote_native_session_rejected_worker_only_prefers_logical_and_untimestamped_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(agentkit.agent.ConfigError, match="environment_id"):
        read_session_view(
            thread_id=LOGICAL, environment_id="env-vps", native_session=NAT_1
        )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    write_config(
        tmp_path,
        {
            "transcriptArchive": {
                "dir": str(tmp_path / "archive"),
                "index": str(tmp_path / "index.tsv"),
                "packDir": str(tmp_path),
            }
        },
    )
    p_worker = tmp_path / "archive" / "codex" / f"{NAT_2}.jsonl"
    _write_codex_jsonl(
        p_worker,
        [("WORKER SECRET", "W REPLY", "2026-01-01T00:00:01Z", "2026-01-01T00:00:02Z")],
    )
    (tmp_path / "index.tsv").write_text(
        f"store:codex\tcodex\t{NAT_2}\towner\tverified\t{NAT_2}.jsonl\n",
        encoding="utf-8",
    )
    t3_write(tmp_path, t3_fixture(LOGICAL))

    def serve(cmd: list[str], **kwargs: object) -> ProcOutcome:
        tid = cmd[-1]
        if tid == WORKER_PHYS:
            body = {
                "thread": {"threadId": WORKER_PHYS},
                "items": [],
                "sessionViewV1": {
                    "nativeSessions": [{"provider": "codex", "sessionId": NAT_2}]
                },
            }
        else:
            body = {
                "thread": {"threadId": LOGICAL},
                "items": [],
                "sessionViewV1": {
                    "empty": True,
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
                            "name": "worker-a",
                            "role": "worker",
                            "physicalThreadId": WORKER_PHYS,
                            "status": "active",
                        },
                    ],
                },
            }
        return ProcOutcome(0, json.dumps(body).encode(), b"", False, False)

    serve_t3(monkeypatch, serve)
    logical = read_session_view(thread_id=LOGICAL, view="messages")
    assert logical.thread is not None and logical.thread.get("format") == "t3thread1"

    worker = read_session_view(thread_id=LOGICAL, runner="worker-a", view="messages")
    assert [e.text for e in worker.events] == ["WORKER SECRET", "W REPLY"]

    from agentkit.agent._view_logical_sources import merge_native_views
    from agentkit.agent._view_types import SessionEvent, SessionView

    part_a = SessionView(
        source="archive",
        view="messages",
        provider="claude",
        events=(
            SessionEvent(kind="user", text="leading untimestamped", ts=None),
            SessionEvent(
                kind="assistant", text="reply at t1", ts="2026-01-01T00:00:01Z"
            ),
        ),
    )
    part_b = SessionView(
        source="archive",
        view="messages",
        provider="codex",
        events=(
            SessionEvent(kind="user", text="later at t2", ts="2026-01-01T00:00:02Z"),
        ),
    )
    merged = merge_native_views(
        LOGICAL,
        [("claude", NAT_1, part_a), ("codex", NAT_2, part_b)],
        view="messages",
        limit=None,
    )
    assert [e.text for e in merged.events] == [
        "leading untimestamped",
        "reply at t1",
        "later at t2",
    ]
