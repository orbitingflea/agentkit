from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    StoreHttpError,
    fetch_transcript_view,
    issue_token,
    serve,
    write_client_config,
)

_SESSION = "9d31c937-7188-4fd7-b70f-65bdaac0df13"
_CLAUDE = f"claude:{_SESSION}"
_MESSAGE = b'{"type":"user","message":{"role":"user","content":"hi"}}\n'


@pytest.fixture
def clients(tmp_path: Path) -> Iterator[tuple[StoreClient, StoreClient]]:
    tokens = tmp_path / "tokens.json"
    alice = issue_token(tokens, "alice")
    bob = issue_token(tokens, "bob")
    server = serve(data_dir=tmp_path / "data", tokens_path=tokens, port=0)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"
    write_client_config(tmp_path / "config.json", url, alice)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield StoreClient(url, alice), StoreClient(url, bob)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _sync(home: Path, *args: str, error: str | None = None) -> dict[str, int]:
    result = subprocess.run(
        [sys.executable, "-m", "agentkit.store", "sync-native", *args],
        cwd=home,
        env={
            **os.environ,
            "HOME": str(home),
            "AGENTKIT_STORE_CONFIG": str(home / "config.json"),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        },
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    if error:
        assert result.returncode == 1
        assert error in result.stderr
        return {}
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _write(path: Path, data: bytes = _MESSAGE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_incremental_native_upload(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    _, reader = clients
    project = tmp_path / ".claude/projects/example"
    claude = _write(project / f"{_SESSION}.jsonl")
    _write(project / _SESSION / "subagents/agent-a.jsonl", b"child")
    _write(project / "other.jsonl", b"unrelated")
    (project / "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.jsonl").symlink_to(claude)
    container = tmp_path / ".agent-containers/example"
    codex = _write(
        container / f"codex/sessions/today/rollout-2026-{_SESSION}.jsonl", b"codex\n"
    )
    agy = _write(
        container
        / f"gemini/antigravity-cli/brain/{_SESSION}/.system_generated/logs/transcript_full.jsonl",
        b"agy\n",
    )
    assert _sync(tmp_path) == {"uploaded": 3, "unchanged": 0, "protected": 0}
    original = reader.resolve_alias(_CLAUDE)
    assert original.content_type == JSONL_TRANSCRIPT_CONTENT_TYPE
    assert reader.download_bytes_by_alias(f"codex:{_SESSION}") == codex.read_bytes()
    assert reader.download_bytes_by_alias(f"antigravity:{_SESSION}") == agy.read_bytes()
    _write(tmp_path / ".work/projects/demo/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.jsonl")
    assert _sync(tmp_path, "--root", ".work/projects/demo")["uploaded"] == 1
    assert _sync(tmp_path)["unchanged"] == 3
    claude.write_bytes(_MESSAGE + _MESSAGE.replace(b"hi", b"again"))
    assert _sync(tmp_path) == {"uploaded": 1, "unchanged": 2, "protected": 0}
    assert reader.resolve_alias(_CLAUDE).artifact_id == original.artifact_id
    view = fetch_transcript_view(
        reader, artifact_id=original.artifact_id, view="messages"
    )
    assert [event.text for event in view.events] == ["hi", "again"]


def test_native_upload_preserves_different_representation(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    writer, reader = clients
    _write(tmp_path / f".claude/projects/example/{_SESSION}.jsonl")
    first = writer.upsert_bytes_by_aliases([_CLAUDE, "t3:one"], b"original")
    assert _sync(tmp_path)["protected"] == 1
    assert _sync(tmp_path)["unchanged"] == 1
    assert reader.resolve_alias(_CLAUDE) == first
    assert reader.download_bytes_by_alias("t3:one") == b"original"


def test_foreign_alias_is_an_error_and_does_not_starve_other_sessions(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    _, bob = clients
    _write(tmp_path / f".claude/projects/example/{_SESSION}.jsonl")
    _write(tmp_path / f".codex/sessions/rollout-test-{_SESSION}.jsonl")
    bob.upsert_bytes_by_aliases([_CLAUDE], b"theirs")
    _sync(tmp_path, error="HTTP 403")
    _sync(tmp_path, error="HTTP 403")
    assert bob.download_bytes_by_alias(_CLAUDE) == b"theirs"
    assert bob.download_bytes_by_alias(f"codex:{_SESSION}") == _MESSAGE


def test_file_write_precondition_applies_only_to_existing_owned_artifacts(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    alice, bob = clients
    path = _write(tmp_path / "payload", b"one")
    aliases = [f"doc:{i}" for i in range(256)]
    first = alice.upsert_file_by_aliases(
        aliases, path, content_type="text/plain", if_content_type="text/plain"
    )
    assert set(first.aliases) == set(aliases)
    assert bob.resolve_alias(aliases[-1]) == first
    path.write_bytes(b"two")
    for client, status in ((bob, 403), (alice, 412)):
        with pytest.raises(StoreHttpError) as caught:
            client.upsert_file_by_aliases(
                ["doc:1", "doc:extra"], path, if_content_type="text/html"
            )
        assert caught.value.status == status
    assert alice.resolve_alias("doc:1") == first
    assert alice.download_bytes(first.artifact_id) == b"one"
    with pytest.raises(StoreHttpError, match="404"):
        alice.resolve_alias("doc:extra")
    second = alice.upsert_file_by_aliases(
        ["doc:1"], path, content_type="text/html", if_content_type="text/plain"
    )
    assert second.artifact_id == first.artifact_id
    assert second.content_type == "text/html"
    last = alice.upsert_file_by_aliases(
        ["doc:1"], path, content_type=JSONL_TRANSCRIPT_CONTENT_TYPE
    )
    assert last.content_type == JSONL_TRANSCRIPT_CONTENT_TYPE


def test_duplicate_session_files_have_one_stable_winner(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    writer, reader = clients
    original = _write(tmp_path / f".claude/projects/example/{_SESSION}.jsonl")
    os.utime(original, (1, 1))
    newer = _write(
        tmp_path / f".agent-containers/second/claude/projects/example/{_SESSION}.jsonl",
        _MESSAGE + _MESSAGE,
    )
    assert _sync(tmp_path)["uploaded"] == 1
    assert reader.download_bytes_by_alias(_CLAUDE) == newer.read_bytes()
    assert _sync(tmp_path)["unchanged"] == 1
    assert writer.resolve_alias(_CLAUDE).aliases == (_CLAUDE,)
    newer.unlink()
    assert _sync(tmp_path)["unchanged"] == 1
    assert reader.download_bytes_by_alias(_CLAUDE) == _MESSAGE + _MESSAGE


def test_unreadable_source_does_not_prevent_other_uploads(
    clients: tuple[StoreClient, StoreClient],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentkit.store import StoreError
    from agentkit.store._native import sync_native

    _, reader = clients
    project = tmp_path / ".claude/projects/example"
    problem = _write(project / f"{_SESSION}.jsonl")
    second = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    _write(project / f"{second}.jsonl")
    original = os.open

    def open_file(path, *args, **kwargs):
        if path == problem:
            problem.unlink()
            problem.symlink_to(project / f"{second}.jsonl")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_file)
    with pytest.raises(StoreError, match="cannot read transcript"):
        sync_native(tmp_path / "config.json", [project])
    assert reader.download_bytes_by_alias(f"claude:{second}") == _MESSAGE
    assert _sync(tmp_path)["unchanged"] == 1
