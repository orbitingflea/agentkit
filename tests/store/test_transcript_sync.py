from __future__ import annotations

import contextlib
import json
import os
import stat
import subprocess
import sys
import threading
from collections.abc import Generator
from pathlib import Path

import pytest

from agentkit.agent import DEFAULT_TRANSCRIPT_ROOTS, default_transcript_roots
from agentkit.memory import DEFAULT_TRANSCRIPT_ROOTS as MEMORY_TRANSCRIPT_ROOTS
from agentkit.memory._config import (
    default_transcript_roots as memory_default_transcript_roots,
)
from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    StoreError,
    fetch_transcript_view,
    issue_token,
    serve,
    sync_jsonl_transcripts,
)

UID_CLAUDE = "11111111-1111-4111-8111-111111111111"
UID_CODEX = "22222222-2222-4222-8222-222222222222"
UID_AGY = "33333333-3333-4333-8333-333333333333"
UID_SUB = "44444444-4444-4444-8444-444444444444"

_CLAUDE_V1 = (
    '{"type":"user","message":{"role":"user","content":"hello claude"}}\n'
    '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"v1"}]}}\n'
)
_CLAUDE_V2 = (
    _CLAUDE_V1
    + '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"v2"}]}}\n'
)
_CODEX_RAW = (
    '{"type":"response_item","payload":{"type":"message","role":"user","content":"hello codex"}}\n'
    '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"codex reply"}}\n'
)
_AGY_RAW = (
    '{"type":"USER_INPUT","content":"hello agy"}\n'
    '{"type":"PLANNER_RESPONSE","content":"agy reply"}\n'
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@contextlib.contextmanager
def _running_store(data_dir: Path, tokens_path: Path) -> Generator[str]:
    srv = serve(data_dir=data_dir, tokens_path=tokens_path, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_shared_transcript_roots_definition() -> None:
    assert MEMORY_TRANSCRIPT_ROOTS is DEFAULT_TRANSCRIPT_ROOTS
    assert memory_default_transcript_roots is default_transcript_roots


def test_sync_jsonl_transcripts_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    claude_proj = home / ".claude" / "projects" / "proj-a"
    claude_file = _write(claude_proj / f"{UID_CLAUDE}.jsonl", _CLAUDE_V1)
    _write(claude_proj / UID_CLAUDE / "subagents" / f"{UID_SUB}.jsonl", _CLAUDE_V1)
    _write(claude_proj / "noise.jsonl", _CLAUDE_V1)
    _write(claude_proj / "transcript.jsonl", _CLAUDE_V1)
    codex_dir = home / ".codex" / "sessions"
    _write(
        codex_dir / "2026" / "12" / "20" / f"rollout-2026-{UID_CODEX.upper()}.jsonl",
        _CODEX_RAW,
    )
    _write(codex_dir / "session_index.jsonl", _CODEX_RAW)
    agy_rel = Path("brain") / UID_AGY / ".system_generated" / "logs"
    agy_logs = home / ".gemini" / "antigravity-cli" / agy_rel
    _write(agy_logs / "transcript_full.jsonl", _AGY_RAW)
    _write(agy_logs / "transcript.jsonl", _AGY_RAW)
    _write(agy_logs / "TRANSCRIPT.JSONL", _AGY_RAW)
    _write(agy_logs / "chunks" / "transcript_full" / "00000000.jsonl", _AGY_RAW)
    container_agy = home / ".agent-containers/c1/gemini/antigravity-cli" / agy_rel
    _write(
        container_agy / "transcript_full.jsonl",
        _AGY_RAW + '{"type":"PLANNER_RESPONSE","content":"container newer"}\n',
    )

    tokens_path = tmp_path / "tokens.json"
    host_tok = issue_token(tokens_path, "host")
    other_tok = issue_token(tokens_path, "other")
    with _running_store(tmp_path / "data", tokens_path) as url:
        client, other = StoreClient(url, host_tok), StoreClient(url, other_tok)
        state_path = tmp_path / "state.json"

        first = sync_jsonl_transcripts(client, state_path=state_path)
        assert (first.uploaded, first.skipped, first.errors) == (3, 0, ())
        assert stat.S_IMODE(state_path.stat().st_mode) == 0o600

        saved = json.loads(state_path.read_text(encoding="utf-8"))
        entries = saved["targets"][url]
        assert set(entries) == {
            f"claude:{UID_CLAUDE}",
            f"codex:{UID_CODEX}",
            f"antigravity:{UID_AGY}",
        }
        assert all(set(entry) == {"size", "mtime_ns"} for entry in entries.values())

        claude_art = client.resolve_alias(f"claude:{UID_CLAUDE}")
        assert claude_art.content_type == JSONL_TRANSCRIPT_CONTENT_TYPE
        agy_view = fetch_transcript_view(
            other, alias=f"antigravity:{UID_AGY}", view="messages"
        )
        assert [ev.text for ev in agy_view.events] == [
            "hello agy",
            "agy reply",
            "container newer",
        ]
        codex_view = fetch_transcript_view(
            other, alias=f"codex:{UID_CODEX}", view="messages"
        )
        assert [ev.text for ev in codex_view.events] == ["hello codex", "codex reply"]

        second = sync_jsonl_transcripts(client, state_path=state_path)
        assert (second.uploaded, second.skipped, second.errors) == (0, 3, ())

        claude_file.write_text(_CLAUDE_V2, encoding="utf-8")
        third = sync_jsonl_transcripts(client, state_path=state_path)
        assert (third.uploaded, third.skipped, third.errors) == (1, 2, ())
        assert (
            client.resolve_alias(f"claude:{UID_CLAUDE}").artifact_id
            == claude_art.artifact_id
        )
        claude_view = fetch_transcript_view(
            other, alias=f"claude:{UID_CLAUDE}", view="messages"
        )
        assert [ev.text for ev in claude_view.events] == ["hello claude", "v1", "v2"]


def test_sync_jsonl_conflicts_relative_root_and_multi_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_path = tmp_path / "tokens.json"
    alice_tok = issue_token(tokens_path, "alice")
    bob_tok = issue_token(tokens_path, "bob")
    with _running_store(tmp_path / "data", tokens_path) as url:
        StoreClient(url, alice_tok).upsert_bytes_by_aliases(
            (f"claude:{UID_CLAUDE}",),
            _CLAUDE_V1.encode("utf-8"),
            content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
        )
        root = tmp_path / ".claude" / "projects" / "p"
        _write(root / f"{UID_CLAUDE}.jsonl", _CLAUDE_V2)
        _write(root / f"{UID_SUB}.jsonl", _CLAUDE_V1)

        cfg = tmp_path / "bob.json"
        state_path = tmp_path / "bob-state.json"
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
        cmd = ("sync-transcripts", "--root", str(root), "--state", str(state_path))
        payload = json.loads(run_cli(*cmd, "--json", code=1).stdout)
        assert (payload["uploaded"], payload["skipped"]) == (1, 0)
        assert len(payload["errors"]) == 1
        err = payload["errors"][0]
        assert f"claude:{UID_CLAUDE}" in err and "HTTP 403" in err

        saved = json.loads(state_path.read_text(encoding="utf-8"))
        assert list(saved["targets"][url]) == [f"claude:{UID_SUB}"]

        monkeypatch.chdir(root)
        with _running_store(tmp_path / "data2", tokens_path) as url2:
            res2 = sync_jsonl_transcripts(
                StoreClient(url2, bob_tok), roots=(Path("."),), state_path=state_path
            )
            assert (res2.uploaded, res2.skipped, res2.errors) == (2, 0, ())

        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{not-json", encoding="utf-8")
        with pytest.raises(StoreError):
            sync_jsonl_transcripts(
                StoreClient(url, bob_tok), roots=(root,), state_path=corrupt
            )
