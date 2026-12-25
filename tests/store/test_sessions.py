from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit._source_hash import (
    SourceRef,
    file_header_hash8,
    full_excerpt_sha256,
    parse_source_locator,
)
from agentkit.agent import FileSessionTarget, SessionViewError, T3SessionTarget
from agentkit.agent._proc import ProcOutcome
from agentkit.memory import resolve_source
from agentkit.store import (
    T3_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    StoreValidationError,
    fetch_session_excerpt,
    fetch_transcript_view,
    upload_session,
    write_client_config,
)

_THREAD = "thread-1"
_ITEMS: list[dict[str, Any]] = [
    {
        "position": position,
        "itemId": f"item-{position}",
        "runId": run,
        "kind": "user" if position % 2 == 0 else "assistant",
        "text": f"text {position}",
        "ts": "2026-12-19T12:00:00Z",
        "status": "completed",
        "finalized": True,
    }
    for position, run in enumerate(["run-a", "run-a", "run-b", "run-b", "run-b"])
]


@pytest.fixture
def client(
    running_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> StoreClient:
    config = tmp_path / "store.json"
    write_client_config(config, running_server["url"], running_server["alice"])
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    running_server["server"].max_bytes = 1 << 20
    return StoreClient.from_config()


@pytest.fixture
def t3_thread(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    items = list(_ITEMS)

    def answer(command: list[str], **_kwargs: Any) -> ProcOutcome:
        after = -1
        if "--after-position" in command:
            after = int(command[command.index("--after-position") + 1])
        page = {
            "thread": {"threadId": _THREAD},
            "items": [item for item in items if item["position"] > after],
        }
        return ProcOutcome(0, json.dumps(page).encode(), b"", False, False)

    serve_t3(monkeypatch, answer)
    return items


def _ref(text: str) -> SourceRef:
    return parse_source_locator(f"{text}#sha:0123456789ab")


@pytest.mark.parametrize(
    ("locator", "positions"),
    [
        ("#item:item-3", [3]),
        ("#pos:1-2", [1, 2]),
        ("@run-b#pos:0", [2]),
        ("@run-b#pos:1-2", [3, 4]),
    ],
)
def test_t3_source_is_read_from_the_store(
    client: StoreClient,
    t3_thread: list[dict[str, Any]],
    locator: str,
    positions: list[int],
) -> None:
    upload_session(T3SessionTarget(_THREAD, run_id="run-a"))
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}{locator}"))
    assert found.found
    assert found.resolved_path == f"store:t3-trace:{_THREAD}"
    assert [n for n in range(5) if f"text {n}" in found.excerpt] == positions


def test_t3_source_falls_back_to_t3_alias(client: StoreClient) -> None:
    payload = json.dumps({"thread": {"threadId": _THREAD}, "items": _ITEMS}).encode()
    client.upsert_bytes_by_aliases(
        [f"t3:{_THREAD}"],
        payload,
        content_type=T3_TRANSCRIPT_CONTENT_TYPE,
    )
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}#item:item-3"))
    assert found.found
    assert found.resolved_path == f"store:t3:{_THREAD}"
    assert "text 3" in found.excerpt

    stale = json.dumps({"thread": {"threadId": _THREAD}, "items": _ITEMS[:2]}).encode()
    client.upsert_bytes_by_aliases(
        [f"t3-trace:{_THREAD}"],
        stale,
        content_type=T3_TRANSCRIPT_CONTENT_TYPE,
    )
    found_after_stale = fetch_session_excerpt(_ref(f"t3:{_THREAD}#item:item-3"))
    assert found_after_stale.found
    assert found_after_stale.resolved_path == f"store:t3:{_THREAD}"
    assert "text 3" in found_after_stale.excerpt


@pytest.mark.parametrize(
    "locator", ["#item:gone", "#pos:4-5", "@run-gone#pos:0", "@run-b#pos:3"]
)
def test_missing_t3_part_is_not_a_missing_session(
    client: StoreClient, t3_thread: list[dict[str, Any]], locator: str
) -> None:
    upload_session(T3SessionTarget(_THREAD))
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}{locator}"))
    assert (found.found, found.reason) == (False, "excerpt_not_in_store")


def test_unfinished_t3_item_in_the_store_has_no_text(
    client: StoreClient, t3_thread: list[dict[str, Any]]
) -> None:
    t3_thread[1] = {**t3_thread[1], "status": "inProgress", "finalized": False}
    upload_session(T3SessionTarget(_THREAD))
    for locator in ("#item:item-1", "#pos:0-1"):
        found = fetch_session_excerpt(_ref(f"t3:{_THREAD}{locator}"))
        assert (found.found, found.reason) == (False, "excerpt_not_in_store")
    assert fetch_session_excerpt(_ref(f"t3:{_THREAD}#pos:0")).found


def test_session_that_was_never_stored(client: StoreClient) -> None:
    for locator in ("t3:other#pos:0", "session:other@00000000#L1"):
        found = fetch_session_excerpt(_ref(locator))
        assert (found.found, found.reason) == (False, "source_not_in_store")


def test_empty_t3_thread_does_not_replace_the_stored_copy(
    client: StoreClient, t3_thread: list[dict[str, Any]]
) -> None:
    upload_session(T3SessionTarget(_THREAD))
    t3_thread.clear()
    with pytest.raises(SessionViewError, match="has no items"):
        upload_session(T3SessionTarget(_THREAD))
    assert fetch_session_excerpt(_ref(f"t3:{_THREAD}#pos:0")).found


def test_second_upload_replaces_the_t3_copy(
    client: StoreClient, t3_thread: list[dict[str, Any]]
) -> None:
    upload_session(T3SessionTarget(_THREAD))
    t3_thread.append({**_ITEMS[-1], "position": 5, "itemId": "new", "text": "newest"})
    upload_session(T3SessionTarget(_THREAD))
    assert "newest" in fetch_session_excerpt(_ref(f"t3:{_THREAD}#item:new")).excerpt
    view = fetch_transcript_view(client, alias=f"t3-trace:{_THREAD}")
    assert len(view.events) == 6


def test_native_session_is_uploaded_and_read_back(
    client: StoreClient, tmp_path: Path
) -> None:
    session = "9d31c937-7188-4fd7-b70f-65bdaac0df13"
    path = tmp_path / ".claude" / "projects" / "p" / f"{session}.jsonl"
    path.parent.mkdir(parents=True)
    row = {"type": "user", "message": {"role": "user", "content": "a stored fact"}}
    path.write_text(json.dumps(row) + "\n")
    client.upsert_bytes_by_aliases(
        [f"claude:{session}"], b"{}", content_type=T3_TRANSCRIPT_CONTENT_TYPE
    )
    upload_session(FileSessionTarget.from_input(path))
    digest = file_header_hash8(path)
    path.unlink()
    found = fetch_session_excerpt(_ref(f"session:{session}@{digest}#L1"))
    assert found.found
    assert "a stored fact" in found.excerpt
    other = fetch_session_excerpt(_ref(f"session:{session}@00000000#L1"))
    assert other.reason == "excerpt_not_in_store"


@pytest.mark.parametrize(
    ("cut_at", "reason"), [(0, "line_range_out_of_bounds"), (20, "digest_mismatch")]
)
def test_incomplete_local_transcript_falls_back_to_the_store(
    client: StoreClient, tmp_path: Path, cut_at: int, reason: str
) -> None:
    session = "9d31c937-7188-4fd7-b70f-65bdaac0df13"
    path = tmp_path / ".claude" / "projects" / "p" / f"{session}.jsonl"
    path.parent.mkdir(parents=True)
    header = json.dumps({"type": "user", "message": {"content": "x" * 4096}})
    cited = json.dumps({"type": "user", "message": {"content": "a cited fact"}})
    path.write_text(f"{header}\n{cited[:cut_at]}")
    ref = (
        f"session:{session}@{file_header_hash8(path)}#L2"
        f"#sha:{full_excerpt_sha256(cited)[:12]}"
    )

    missing = resolve_source(ref, transcript_roots=[path.parent])
    assert missing.reason == reason
    alias = [f"native-trace:{session}"]
    client.upsert_bytes_by_aliases(alias, f"{header}\nanother line\n".encode())
    assert resolve_source(ref, transcript_roots=[path.parent]) == missing
    client.upsert_bytes_by_aliases(alias, f"{header}\n{cited}\n".encode())
    found = resolve_source(ref, transcript_roots=[path.parent])
    assert found.verified and found.excerpt == cited


def test_emptied_session_does_not_replace_the_stored_copy(
    client: StoreClient, tmp_path: Path
) -> None:
    session = "9d31c937-7188-4fd7-b70f-65bdaac0df13"
    path = tmp_path / ".claude" / "projects" / "p" / f"{session}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("{}\n")
    target = FileSessionTarget.from_input(path)
    upload_session(target)
    path.write_text("")
    with pytest.raises(SessionViewError, match="is empty"):
        upload_session(target)
    assert client.download_bytes_by_alias(f"native-trace:{session}") == b"{}\n"


def test_wrong_store_url_is_not_a_missing_source(
    client: StoreClient, running_server: dict[str, Any]
) -> None:
    write_client_config(
        Path(running_server["tokens_path"]).parent / "store.json",
        f"{running_server['url']}/wrong",
        running_server["alice"],
    )
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}#pos:0"))
    assert (found.found, found.reason) == (False, "store_unavailable")


def test_other_files_are_not_uploaded(client: StoreClient, tmp_path: Path) -> None:
    path = tmp_path / "notes.jsonl"
    path.write_text("{}\n")
    with pytest.raises(StoreValidationError, match="not a native session"):
        upload_session(FileSessionTarget.from_input(path))


def test_store_failure_is_not_a_missing_source(
    client: StoreClient, running_server: dict[str, Any]
) -> None:
    write_client_config(
        Path(running_server["tokens_path"]).parent / "store.json",
        running_server["url"],
        "wrong",
    )
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}#pos:0"))
    assert (found.found, found.reason) == (False, "store_unavailable")


def test_without_a_store_the_source_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "none.json"))
    found = fetch_session_excerpt(_ref(f"t3:{_THREAD}#pos:0"))
    assert (found.found, found.reason) == (False, "source_not_found")
