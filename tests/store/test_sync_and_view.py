"""End-to-end tests for T3/JSONL packing, sync, view rendering, excerpts, and CLI."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from agentkit.cli import main as agentkit_main
from agentkit.store._client import StoreClient, StoreClientConfig
from agentkit.store._db import StoreDB
from agentkit.store._server import StoreHTTPServer
from agentkit.store._storage import BlobStorage
from agentkit.store._sync import sync_local_sessions


def _make_sample_t3_db(db_path: Path, thread_id: str, native_id: str) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE orchestration_v2_projection_threads (
            thread_id TEXT PRIMARY KEY,
            updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE orchestration_v2_projection_messages (
            message_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE orchestration_v2_projection_turn_items (
            turn_item_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE orchestration_v2_projection_provider_threads (
            provider_thread_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            driver TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE fork_tree_chat_nodes (
            id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            parents_json TEXT NOT NULL,
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            consolidated_by_id TEXT
        );
        """)
    conn.execute(
        "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?)",
        (
            thread_id,
            "2026-12-20T16:00:00Z",
            json.dumps({"id": thread_id, "title": "Unified Store"}),
        ),
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?, ?, ?, ?)",
        (
            "pt-1",
            thread_id,
            "codex",
            json.dumps(
                {
                    "id": "pt-1",
                    "appThreadId": thread_id,
                    "driver": "codex",
                    "nativeThreadRef": {
                        "driver": "codex",
                        "nativeId": native_id,
                        "strength": "strong",
                    },
                }
            ),
        ),
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, ?, ?, ?)",
        (
            "msg-1",
            thread_id,
            "user",
            "2026-12-20T16:00:01Z",
            json.dumps(
                {
                    "messageId": "msg-1",
                    "threadId": thread_id,
                    "role": "user",
                    "text": "Please unify transcript lookup across machines.",
                }
            ),
        ),
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, ?, ?, ?)",
        (
            "msg-2",
            thread_id,
            "assistant",
            "2026-12-20T16:00:05Z",
            json.dumps(
                {
                    "messageId": "msg-2",
                    "threadId": thread_id,
                    "role": "assistant",
                    "text": "Agreed, one gateway with cache and cold archive.",
                }
            ),
        ),
    )
    conn.execute(
        "INSERT INTO fork_tree_chat_nodes VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("node-1", thread_id, 1, "[]", "assistant", "Gateway caches hot blobs.", None),
    )
    conn.commit()
    conn.close()


def _make_sample_codex_jsonl(path: Path, session_id: str) -> None:
    lines = [
        json.dumps(
            {
                "type": "session_meta",
                "timestamp": "2026-12-20T15:00:00Z",
                "payload": {"id": session_id},
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "timestamp": "2026-12-20T15:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Check CLI transcript sync."}
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "timestamp": "2026-12-20T15:00:02Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "CLI transcript synced cleanly.",
                        }
                    ],
                },
            }
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_sync_resolve_view_excerpt_and_cli_roundtrip(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    db = StoreDB(tmp_path / "srv-state" / "catalog.sqlite")
    storage = BlobStorage(db, tmp_path / "srv-cache", tmp_path / "srv-cold")
    httpd = StoreHTTPServer(("127.0.0.1", 0), db, storage, rotate_interval=0)
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        tok_path = tmp_path / "host.token"
        assert (
            agentkit_main(
                [
                    "store",
                    "token",
                    "ensure",
                    "host",
                    "--role",
                    "trusted",
                    "--state-dir",
                    str(tmp_path / "srv-state"),
                    "--out",
                    str(tok_path),
                ]
            )
            == 0
        )
        first_tok = tok_path.read_text(encoding="utf-8").strip()
        assert (
            agentkit_main(
                [
                    "store",
                    "token",
                    "ensure",
                    "host",
                    "--role",
                    "trusted",
                    "--state-dir",
                    str(tmp_path / "srv-state"),
                    "--out",
                    str(tok_path),
                ]
            )
            == 0
        )
        assert tok_path.read_text(encoding="utf-8").strip() == first_tok

        home = tmp_path / "home"
        (home / ".agentkit").mkdir(parents=True)
        (home / ".agentkit" / "config.json").write_text(
            json.dumps({"store": {"url": url, "tokenFile": str(tok_path)}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("HOME", str(home))

        tid = "11111111-1111-4111-8111-111111111111"
        t3_native = "22222222-2222-4222-8222-222222222222"
        cli_sid = "33333333-3333-4333-8333-333333333333"
        t3_db = tmp_path / "statev2.sqlite"
        _make_sample_t3_db(t3_db, tid, t3_native)

        chat_dir = tmp_path / "chat"
        (chat_dir / "router").mkdir(parents=True)
        (chat_dir / "router" / "subscriptions.json").write_text(
            json.dumps({"rows": [{"thread_id": "chat-42", "session_id": tid}]}),
            encoding="utf-8",
        )

        roots_dir = tmp_path / "codex-sessions"
        jsonl_path = roots_dir / f"rollout-2026-12-20-{cli_sid}.jsonl"
        _make_sample_codex_jsonl(jsonl_path, cli_sid)

        client = StoreClient(StoreClientConfig(url=url, token=first_tok))
        ledger = tmp_path / "sync-ledger.json"
        first = sync_local_sessions(
            client,
            ledger_path=ledger,
            t3_state_db=t3_db,
            transcript_roots=[roots_dir],
            chat_data_dir=chat_dir,
        )
        assert first.uploaded == 2
        assert first.failed == 0

        second = sync_local_sessions(
            client,
            ledger_path=ledger,
            t3_state_db=t3_db,
            transcript_roots=[roots_dir],
            chat_data_dir=chat_dir,
        )
        assert second.unchanged == 2
        assert second.uploaded == 0

        t3_matches = client.resolve("chat-42")
        assert len(t3_matches) == 1
        art_t3 = t3_matches[0]["id"]
        assert client.resolve(t3_native)[0]["id"] == art_t3
        assert client.resolve(tid)[0]["id"] == art_t3

        view_via_chat = client.view("chat-42", view="messages")
        assert (
            "Please unify transcript lookup across machines." in view_via_chat["text"]
        )
        assert (
            "Gateway caches hot blobs."
            in view_via_chat["thread"]["design_tree_markdown"]
        )

        view_via_cli = client.view(cli_sid, view="messages")
        assert "CLI transcript synced cleanly." in view_via_cli["text"]

        sample_file = tmp_path / "note.txt"
        sample_file.write_text("arbitrary artifact payload", encoding="utf-8")
        capsys.readouterr()
        assert agentkit_main(["store", "put", str(sample_file)]) == 0
        blob_id = capsys.readouterr().out.strip()
        assert blob_id.startswith("art_")

        out_file = tmp_path / "downloaded.txt"
        assert agentkit_main(["store", "get", blob_id, "-o", str(out_file)]) == 0
        assert out_file.read_text(encoding="utf-8") == "arbitrary artifact payload"
        assert (out_file.stat().st_mode & 0o777) == 0o600

        (home / ".agentkit" / "config.json").write_text(
            json.dumps({"modules": {"store": False}}), encoding="utf-8"
        )
        assert agentkit_main(["store", "sync"]) == 0
        assert agentkit_main(["store", "meta", blob_id]) == 2
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)
