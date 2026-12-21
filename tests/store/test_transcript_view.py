from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agentkit.agent import SessionViewError
from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    StoreError,
    decode_stored_transcript,
    fetch_transcript_view,
    issue_token,
    serve,
)

_T3_RAW = json.dumps(
    {
        "thread": {"threadId": "thr-1", "providerInstanceId": "codex"},
        "sessionViewV1": {"designTreeMarkdown": "## Tree\n- root"},
        "items": [
            {"kind": "user", "text": "check status", "itemId": "u1"},
            {"kind": "thinking", "text": "thought", "itemId": "th1"},
            {
                "kind": "tool_call",
                "toolName": "file_change",
                "args": {"fileName": "invoice.py", "additions": 3, "deletions": 1},
                "isError": False,
                "text": "invoice.py\n+3 -1\n@@ secret-diff",
                "output": "+3 -1\n@@ secret-diff",
            },
            {
                "kind": "tool_call",
                "toolName": "bash",
                "args": {"cmd": "false"},
                "status": "failed",
                "output": "boom",
            },
            {"kind": "notice", "text": "Import stopped, disk full", "isError": True},
            {"kind": "assistant", "text": "child", "parentItemId": "tc1"},
            {"kind": "assistant", "text": "all green", "itemId": "a1"},
        ],
    }
).encode()

_CLAUDE_RAW = (
    b'{"type":"user","timestamp":"2026-12-21T00:00:00Z",'
    b'"message":{"role":"user","content":"hi"}}\n'
    b'{"type":"assistant","timestamp":"2026-12-21T00:00:01Z",'
    b'"message":{"role":"assistant","content":['
    b'{"type":"thinking","thinking":"hmm"},{"type":"text","text":"ok"}]}}\n'
)


def test_decode_stored_transcript_content_type_dispatch() -> None:
    t3_ct = T3_TRANSCRIPT_CONTENT_TYPE
    msg = decode_stored_transcript(_T3_RAW, f"{t3_ct}; charset=utf-8", view="messages")
    assert [ev.text for ev in msg.events] == ["check status", "all green"]
    assert msg.design_tree_markdown == "## Tree\n- root"

    act = decode_stored_transcript(_T3_RAW, t3_ct, view="activity")
    assert [ev.kind for ev in act.events] == [
        "user",
        "thinking",
        "tool_call",
        "tool_call",
        "notice",
        "assistant",
        "assistant",
    ]
    assert act.events[2].output == "+3 -1\n@@ secret-diff"

    trace_all = decode_stored_transcript(_T3_RAW, t3_ct, view="trace")
    assert trace_all.events[1].args == {
        "fileName": "invoice.py",
        "additions": 3,
        "deletions": 1,
    }
    assert trace_all.events[1].output is None and trace_all.events[1].text == ""
    assert trace_all.events[2].output == "boom"
    assert trace_all.events[3].text == "Import stopped, disk full"
    trace = decode_stored_transcript(_T3_RAW, t3_ct, view="trace", limit=2)
    assert [ev.text for ev in trace.events] == ["child", "all green"]

    jsonl = decode_stored_transcript(
        _CLAUDE_RAW, JSONL_TRANSCRIPT_CONTENT_TYPE, view="messages"
    )
    assert jsonl.provider == "claude"
    assert [ev.text for ev in jsonl.events] == ["hi", "ok"]

    with pytest.raises(SessionViewError):
        decode_stored_transcript(b"not-json", t3_ct)
    with pytest.raises(StoreError, match="unsupported transcript content type"):
        decode_stored_transcript(_T3_RAW, "application/octet-stream")


def test_remote_transcript_view_over_http_and_cli(tmp_path: Path) -> None:
    tokens_path = tmp_path / "tokens.json"
    alice_tok, bob_tok = issue_token(tokens_path, "a"), issue_token(tokens_path, "b")
    srv = serve(data_dir=tmp_path / "data", tokens_path=tokens_path, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    url = f"http://{host}:{port}"
    try:
        alice, bob = StoreClient(url, alice_tok), StoreClient(url, bob_tok)
        t3_art = alice.upsert_bytes_by_aliases(
            ("t3:thr-1", "codex:s9"), _T3_RAW, content_type=T3_TRANSCRIPT_CONTENT_TYPE
        )
        jl_art = alice.upsert_bytes_by_aliases(
            ("claude:s7",), _CLAUDE_RAW, content_type=JSONL_TRANSCRIPT_CONTENT_TYPE
        )
        by_id = fetch_transcript_view(
            bob, artifact_id=t3_art.artifact_id, view="messages"
        )
        by_alias = fetch_transcript_view(bob, alias="codex:s9", view="messages")
        assert by_id == by_alias
        assert [ev.text for ev in by_alias.events] == ["check status", "all green"]

        cfg = tmp_path / "bob.json"
        env = {**os.environ, "HOME": str(tmp_path), "AGENTKIT_STORE_CONFIG": str(cfg)}

        def run_cli(*args: str, code: int = 0, stdin: str | None = None):
            proc = subprocess.run(
                [sys.executable, "-m", "agentkit", "store", *args],
                env=env,
                input=stdin,
                text=True,
                capture_output=True,
                check=False,
            )
            assert proc.returncode == code, proc.stdout + proc.stderr
            return proc

        run_cli("login", "--url", url, stdin=f"{bob_tok}\n")
        out = run_cli("view", "--alias", "t3:thr-1", "--view", "messages", "--json")
        events = json.loads(out.stdout)["events"]
        assert [ev["text"] for ev in events] == ["check status", "all green"]
        trace_txt = run_cli("view", "--alias", "codex:s9", "--view", "trace").stdout
        assert "invoice.py" in trace_txt and "@@ secret-diff" not in trace_txt
        assert "Notice: Import stopped, disk full" in trace_txt
        txt = run_cli(
            "view", jl_art.artifact_id, "--view", "messages", "--max-chars", "200"
        ).stdout
        assert "hi" in txt and "ok" in txt
        run_cli("view", code=1)
        run_cli("view", t3_art.artifact_id, "--alias", "t3:thr-1", code=1)
        run_cli("view", "--alias", "missing-colon", code=1)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)
