from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import (
    t3_encode,
    t3_fixture,
    t3_public_view,
)
from fake_t3 import serve_t3

from agentkit.agent import (
    SessionViewError,
    T3SessionTarget,
    list_session_runners,
    read_session_view,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import (
    ARCHIVE_CACHE_DIR_ENV,
    ARCHIVE_CACHE_MAX_BYTES_ENV,
    ARCHIVE_DIR_ENV,
    ARCHIVE_INDEX_ENV,
)
from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_ARCHIVE_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    upload_session,
    write_client_config,
)

LOGICAL = "thread:store:logical-1"
WORKER_PHYS = "logical-runner:store-worker-1"
NAT_1 = "aaaa1111-1111-4111-8111-111111111111"
NAT_2 = "bbbb2222-2222-4222-8222-222222222222"
NAT_WORKER = "cccc3333-3333-4333-8333-333333333333"

Put = Callable[[str, bytes, str], object]


def _claude_timed(
    user_text: str, assistant_text: str, ts_user: str, ts_asst: str
) -> bytes:
    rows = [
        {
            "type": "user",
            "timestamp": ts_user,
            "message": {"role": "user", "content": user_text},
        },
        {
            "type": "assistant",
            "timestamp": ts_asst,
            "message": {"role": "assistant", "content": assistant_text},
        },
    ]
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


def _codex_timed(
    user_text: str, assistant_text: str, ts_user: str, ts_asst: str
) -> bytes:
    rows = [
        {
            "type": "response_item",
            "timestamp": ts_user,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": user_text}],
            },
        },
        {
            "type": "response_item",
            "timestamp": ts_asst,
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": assistant_text}],
            },
        },
    ]
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


@pytest.fixture
def put(
    running_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Put:
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in (
        ARCHIVE_DIR_ENV,
        ARCHIVE_INDEX_ENV,
        ARCHIVE_CACHE_DIR_ENV,
        ARCHIVE_CACHE_MAX_BYTES_ENV,
        "T3CODE_BASE_DIR",
        "T3CODE_HOME",
    ):
        monkeypatch.delenv(var, raising=False)
    config = tmp_path / "store.json"
    write_client_config(config, running_server["url"], running_server["alice"])
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    running_server["server"].max_bytes = 1 << 20
    client = StoreClient.from_config()
    t3_public_view(monkeypatch, "other-thread", {})
    return lambda alias, data, content_type: client.upsert_bytes_by_aliases(
        [alias], data, content_type=content_type
    )


def test_store_one_to_many_fallback_prefers_logical_and_supports_select_or_merge(
    put: Put, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = [
        {"provider": "claude", "sessionId": NAT_1},
        {"provider": "codex", "sessionId": NAT_2},
    ]
    t3_public_view(monkeypatch, LOGICAL, {"nativeSessions": refs})
    put(
        f"claude:{NAT_1}",
        _claude_timed(
            "first ask", "first reply", "2026-01-01T00:01:00Z", "2026-01-01T00:01:10Z"
        ),
        JSONL_TRANSCRIPT_CONTENT_TYPE,
    )
    with pytest.raises(SessionViewError) as partial_err:
        read_session_view(thread_id=LOGICAL)
    assert "located" in str(partial_err.value) and "missing" in str(partial_err.value)

    put(
        f"codex:{NAT_2}",
        _codex_timed(
            "second ask", "second reply", "2026-01-01T00:02:00Z", "2026-01-01T00:02:10Z"
        ),
        JSONL_TRANSCRIPT_CONTENT_TYPE,
    )
    with pytest.raises(SessionViewError) as full_err:
        read_session_view(thread_id=LOGICAL)
    assert "located" in str(full_err.value) and "missing" not in str(full_err.value)

    selected = read_session_view(
        thread_id=LOGICAL, native_session=NAT_2, view="messages"
    )
    assert selected.provider == "codex"
    assert [e.text for e in selected.events] == ["second ask", "second reply"]

    merged = read_session_view(thread_id=LOGICAL, merge_native=True, view="messages")
    assert merged.provider == "t3"
    assert [e.text for e in merged.events] == [
        "first ask",
        "first reply",
        "second ask",
        "second reply",
    ]

    put(
        f"t3-trace:{LOGICAL}",
        json.dumps(
            {
                "thread": {"threadId": LOGICAL},
                "items": [
                    {
                        "position": 0,
                        "itemId": "i-1",
                        "kind": "user",
                        "text": "logical main log",
                        "finalized": True,
                    }
                ],
            }
        ).encode(),
        T3_TRANSCRIPT_CONTENT_TYPE,
    )
    logical_view = read_session_view(thread_id=LOGICAL, view="messages")
    assert [e.text for e in logical_view.events] == ["logical main log"]


def test_store_backed_runner_discovery_and_drilldown(put: Put) -> None:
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
            "name": "research",
            "receives_user_messages": 0,
            "can_manage_runners": 0,
            "task": "Read docs",
        },
    ]
    put(
        f"t3thread1:{LOGICAL}",
        (t3_encode(data) + "\n").encode(),
        T3_ARCHIVE_CONTENT_TYPE,
    )
    put(
        f"t3-trace:{WORKER_PHYS}",
        json.dumps(
            {
                "thread": {"threadId": WORKER_PHYS},
                "items": [
                    {
                        "position": 0,
                        "itemId": "w-1",
                        "kind": "assistant",
                        "text": "worker stored trace",
                        "finalized": True,
                    }
                ],
            }
        ).encode(),
        T3_TRANSCRIPT_CONTENT_TYPE,
    )

    info = list_session_runners(LOGICAL)
    assert info.source == "store"
    assert [r.name for r in info.runners] == ["main", "research"]

    worker_view = read_session_view(thread_id=LOGICAL, runner="research")
    assert [e.text for e in worker_view.events] == ["worker stored trace"]
    assert worker_view.thread is not None
    assert worker_view.thread["logical_thread_id"] == LOGICAL
    assert worker_view.thread["runner_name"] == "research"


def test_upload_session_with_include_runners_backs_up_logical_and_physical(
    put: Put, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "t3base"
    db_path = base / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, payload_json TEXT);
            CREATE TABLE orchestration_v2_projection_provider_threads (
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
                name TEXT,
                receives_user_messages INTEGER,
                can_manage_runners INTEGER,
                task TEXT
            );
            """
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?, '{}')",
            (LOGICAL,),
        )
        db.executemany(
            "INSERT INTO fork_logical_session_runners VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)",
            [
                (LOGICAL, "primary", "primary", LOGICAL, "main", 1, 1, None),
                (LOGICAL, "wrk-1", "worker", WORKER_PHYS, "worker-a", 0, 0, "Do work"),
            ],
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-w', ?, 'claude', 'claudeAgent', ?)",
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

    native_file = tmp_path / ".claude" / "projects" / "p" / f"{NAT_WORKER}.jsonl"
    native_file.parent.mkdir(parents=True)
    native_file.write_bytes(
        _claude_timed(
            "native ask", "native reply", "2026-01-01T00:05:00Z", "2026-01-01T00:05:05Z"
        )
    )

    def serve(cmd: list[str], **kwargs: Any) -> ProcOutcome:
        tid = cmd[-1]
        payload = {
            "thread": {"threadId": tid},
            "items": [
                {
                    "position": 0,
                    "itemId": f"item:{tid}",
                    "kind": "assistant",
                    "text": f"body:{tid}",
                    "finalized": True,
                }
            ],
        }
        return ProcOutcome(0, json.dumps(payload).encode(), b"", False, False)

    serve_t3(monkeypatch, serve)
    upload_session(T3SessionTarget(LOGICAL, base_dir=str(base)), include_runners=True)

    client = StoreClient.from_config()
    assert f"body:{LOGICAL}".encode() in client.download_bytes_by_alias(
        f"t3-trace:{LOGICAL}"
    )
    assert f"body:{WORKER_PHYS}".encode() in client.download_bytes_by_alias(
        f"t3-trace:{WORKER_PHYS}"
    )
    assert b"native reply" in client.download_bytes_by_alias(
        f"native-trace:{NAT_WORKER}"
    )

    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    discovered = list_session_runners(LOGICAL)
    assert discovered.source == "store"
    assert [r.name for r in discovered.runners] == ["main", "worker-a"]
    assert any(ref.session_id == NAT_WORKER for ref in discovered.native_sessions)

    serve_t3(monkeypatch, serve)
    upload_session(T3SessionTarget(LOGICAL, base_dir=str(base)))
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    after_standard_upload = list_session_runners(LOGICAL)
    assert after_standard_upload.source == "store"
    assert [r.name for r in after_standard_upload.runners] == ["main", "worker-a"]
    worker_after = read_session_view(thread_id=LOGICAL, runner="worker-a")
    assert [e.text for e in worker_after.events] == [f"body:{WORKER_PHYS}"]

    def serve_runners_without_native(cmd: list[str], **kwargs: Any) -> ProcOutcome:
        tid = cmd[-1]
        payload: dict[str, Any] = {
            "thread": {"threadId": tid},
            "items": [
                {
                    "position": 0,
                    "itemId": f"item:{tid}",
                    "kind": "assistant",
                    "text": f"body:{tid}",
                    "finalized": True,
                }
            ],
        }
        if tid == LOGICAL:
            payload["sessionViewV1"] = {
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
                ]
            }
        return ProcOutcome(0, json.dumps(payload).encode(), b"", False, False)

    serve_t3(monkeypatch, serve_runners_without_native)
    upload_session(T3SessionTarget(LOGICAL, base_dir=str(base)))
    stored_logical = json.loads(
        client.download_bytes_by_alias(f"t3-trace:{LOGICAL}").decode("utf-8")
    )
    stored_runners = stored_logical["sessionViewV1"]["runners"]
    stored_worker = next(r for r in stored_runners if r["name"] == "worker-a")
    assert [n["sessionId"] for n in stored_worker["nativeSessions"]] == [NAT_WORKER]
    assert "nativeSessions" not in stored_logical["sessionViewV1"]

    from agentkit._store_access._sessions import _enrich_t3_trace

    existing_trace = json.dumps(
        {
            "thread": {"threadId": LOGICAL},
            "items": [],
            "sessionViewV1": {
                "runners": [
                    {
                        "runnerId": "primary",
                        "name": "main",
                        "role": "primary",
                        "physicalThreadId": LOGICAL,
                        "nativeSessions": [],
                    },
                    {
                        "runnerId": "wrk-1",
                        "name": "worker-a",
                        "role": "worker",
                        "physicalThreadId": WORKER_PHYS,
                        "nativeSessions": [
                            {"provider": "claude", "sessionId": NAT_WORKER}
                        ],
                    },
                ]
            },
        }
    ).encode()
    merged_trace = json.loads(
        _enrich_t3_trace(
            existing_trace,
            {
                "runners": [
                    {
                        "runnerId": "primary",
                        "name": "main",
                        "role": "primary",
                        "physicalThreadId": LOGICAL,
                        "nativeSessions": [
                            {"provider": "claude", "sessionId": NAT_1},
                            {"provider": "codex", "sessionId": NAT_2},
                        ],
                    },
                    {
                        "runnerId": "wrk-1",
                        "name": "worker-a",
                        "role": "worker",
                        "physicalThreadId": WORKER_PHYS,
                        "nativeSessions": [],
                    },
                ]
            },
        ).decode()
    )
    merged_by_name = {r["name"]: r for r in merged_trace["sessionViewV1"]["runners"]}
    assert [n["sessionId"] for n in merged_by_name["main"]["nativeSessions"]] == [
        NAT_1,
        NAT_2,
    ]
    assert [n["sessionId"] for n in merged_by_name["worker-a"]["nativeSessions"]] == [
        NAT_WORKER
    ]


def test_store_discovery_handles_plain_trace_rejects_unowned_and_enriches_workers(
    put: Put, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(1, b"", b"offline", False, False),
    )
    unowned = "thread:store:unowned-1"
    put(
        f"t3-trace:{unowned}",
        json.dumps(
            {
                "items": [],
                "sessionViewV1": {
                    "nativeSessions": [{"provider": "claude", "sessionId": NAT_1}]
                },
            }
        ).encode(),
        T3_TRANSCRIPT_CONTENT_TYPE,
    )
    with pytest.raises(SessionViewError):
        list_session_runners(unowned)

    plain = "thread:store:plain-1"
    put(
        f"t3-trace:{plain}",
        json.dumps({"thread": {"threadId": plain}, "items": []}).encode(),
        T3_TRANSCRIPT_CONTENT_TYPE,
    )
    plain_info = list_session_runners(plain)
    assert plain_info.source == "store"
    assert [r.name for r in plain_info.runners] == ["main"]
    assert plain_info.native_sessions == ()

    data = t3_fixture(LOGICAL)
    data["tables"]["fork_logical_session_runners"] = [
        {
            "thread_id": LOGICAL,
            "runner_id": "primary",
            "role": "primary",
            "physical_thread_id": LOGICAL,
            "status": "active",
            "name": "main",
        },
        {
            "thread_id": LOGICAL,
            "runner_id": "wrk-2",
            "role": "worker",
            "physical_thread_id": WORKER_PHYS,
            "status": "active",
            "name": "worker-b",
        },
    ]
    put(
        f"t3thread1:{LOGICAL}",
        (t3_encode(data) + "\n").encode(),
        T3_ARCHIVE_CONTENT_TYPE,
    )
    put(
        f"t3-trace:{WORKER_PHYS}",
        json.dumps(
            {
                "thread": {"threadId": WORKER_PHYS},
                "items": [],
                "sessionViewV1": {
                    "nativeSessions": [{"provider": "codex", "sessionId": NAT_2}]
                },
            }
        ).encode(),
        T3_TRANSCRIPT_CONTENT_TYPE,
    )
    put(
        f"codex:{NAT_2}",
        _codex_timed(
            "worker native ask",
            "worker native reply",
            "2026-01-01T00:06:00Z",
            "2026-01-01T00:06:10Z",
        ),
        JSONL_TRANSCRIPT_CONTENT_TYPE,
    )
    enriched = list_session_runners(LOGICAL)
    worker = next(r for r in enriched.runners if r.name == "worker-b")
    assert [ref.session_id for ref in worker.native_sessions] == [NAT_2]
    drilled = read_session_view(
        thread_id=LOGICAL, runner="worker-b", native_session=NAT_2, view="messages"
    )
    assert [e.text for e in drilled.events] == [
        "worker native ask",
        "worker native reply",
    ]
