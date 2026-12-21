from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

from agentkit.store import (
    StoreClient,
    fetch_transcript_view,
    issue_token,
    serve,
    sync_transcripts,
)


def _texts(client: StoreClient, alias: str) -> list[str]:
    return [
        e.text
        for e in fetch_transcript_view(client, alias=alias, view="messages").events
    ]


def _seed_t3_db(base_dir: Path, thread_id: str, native_claude_id: str) -> Path:
    db = base_dir / "userdata" / "statev2.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE orchestration_v2_projection_threads "
        "(thread_id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, deleted_at TEXT);"
        "CREATE TABLE orchestration_v2_projection_provider_threads "
        "(provider_thread_id TEXT PRIMARY KEY, thread_id TEXT, driver TEXT, "
        "payload_json TEXT NOT NULL);"
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, NULL)",
        (thread_id, "2026-12-21T00:00:00Z"),
    )
    ref = {
        "nativeThreadRef": {
            "driver": "claudeAgent",
            "strength": "strong",
            "nativeId": native_claude_id,
        }
    }
    conn.execute(
        "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?, ?, ?, ?)",
        ("pt-1", thread_id, "claudeAgent", json.dumps(ref)),
    )
    conn.commit()
    conn.close()
    return db


def test_sync_t3_transcripts_incremental_and_token_rotation(
    tmp_path: Path, monkeypatch
) -> None:
    t3_dir = tmp_path / "t3-userdata"
    claude_id = "11111111-1111-1111-1111-111111111111"
    db_path = _seed_t3_db(t3_dir, "thr-1", claude_id)
    t3_file = tmp_path / "t3.json"
    t3_file.write_text(
        json.dumps(
            {
                "thread": {"threadId": "thr-1", "providerInstanceId": "claude"},
                "items": [
                    {"kind": "user", "text": "from-t3"},
                    {"kind": "assistant", "text": "t3-v1"},
                ],
            }
        ),
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "t3").write_text(f"#!/bin/sh\ncat {str(t3_file)!r}\n", encoding="utf-8")
    (bin_dir / "t3").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    tokens = tmp_path / "tokens.json"
    alice_tok, bob_tok = issue_token(tokens, "alice"), issue_token(tokens, "bob")
    srv = serve(data_dir=tmp_path / "data", tokens_path=tokens, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    url, state_path = f"http://{host}:{port}", tmp_path / "state.json"
    try:
        alice, bob = StoreClient(url, alice_tok), StoreClient(url, bob_tok)
        r1 = sync_transcripts(alice, t3_base_dir=t3_dir, state_path=state_path)
        assert (r1.uploaded, r1.skipped, r1.failed) == (1, 0, 0)

        t3_art = bob.resolve_alias("t3:thr-1")
        assert (
            bob.resolve_alias(f"claude:{claude_id}").artifact_id == t3_art.artifact_id
        )
        assert _texts(bob, f"claude:{claude_id}") == ["from-t3", "t3-v1"]

        r2 = sync_transcripts(alice, t3_base_dir=t3_dir, state_path=state_path)
        assert (r2.uploaded, r2.skipped, r2.failed) == (0, 1, 0)

        rotated_tok = issue_token(tokens, "alice")
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE orchestration_v2_projection_threads SET updated_at=?",
            ("2026-12-21T01:00:00Z",),
        )
        conn.commit()
        conn.close()
        t3_file.write_text(
            json.dumps(
                {
                    "thread": {"threadId": "thr-1", "providerInstanceId": "claude"},
                    "items": [
                        {"kind": "user", "text": "from-t3"},
                        {"kind": "assistant", "text": "t3-v2"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        cfg = tmp_path / "alice.json"
        env = {**os.environ, "HOME": str(tmp_path), "AGENTKIT_STORE_CONFIG": str(cfg)}
        subprocess.run(
            [sys.executable, "-m", "agentkit", "store", "login", "--url", url],
            env=env,
            input=f"{rotated_tok}\n",
            text=True,
            check=True,
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "agentkit",
                "store",
                "sync-transcripts",
                "--t3-base-dir",
                str(t3_dir),
                "--state",
                str(state_path),
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        assert summary == {"errors": [], "failed": 0, "skipped": 0, "uploaded": 1}
        assert bob.resolve_alias("t3:thr-1").artifact_id == t3_art.artifact_id
        assert _texts(bob, "t3:thr-1") == ["from-t3", "t3-v2"]

        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE orchestration_v2_projection_threads SET updated_at=?",
            ("2026-12-21T02:00:00Z",),
        )
        conn.commit()
        conn.close()
        t3_file.write_text(
            json.dumps({"thread": {"threadId": "thr-1"}, "items": []}),
            encoding="utf-8",
        )
        r3 = sync_transcripts(
            StoreClient(url, rotated_tok), t3_base_dir=t3_dir, state_path=state_path
        )
        assert (r3.uploaded, r3.skipped, r3.failed) == (0, 1, 0)
        assert _texts(bob, "t3:thr-1") == ["from-t3", "t3-v2"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)
