from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3

import agentkit.agent
from agentkit.agent import _view
from agentkit.agent._cli import main
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import ARCHIVE_DIR_ENV, ARCHIVE_INDEX_ENV

NATIVE = "11111111-1111-4111-8111-111111111111"
WORKER = "thread:delegated-task:sample"
MAIN = "22222222-2222-4222-8222-222222222222"
EARLIER = "33333333-3333-4333-8333-333333333333"
ABSENT = ProcOutcome(1, b"", b"unavailable", False, False)
CLAUDE = (
    '{"type":"user","message":{"role":"user","content":"ask"}}\n'
    '{"type":"assistant","message":{"role":"assistant","content":"reply"}}\n'
)
CODEX = (
    '{"type":"response_item","payload":{"type":"message","role":"user",'
    '"content":[{"type":"input_text","text":"ask"}]}}\n'
    '{"type":"response_item","payload":{"type":"message","role":"assistant",'
    '"content":[{"type":"output_text","text":"reply"}]}}\n'
)
AGY = (
    '{"step_index":0,"type":"USER_INPUT","content":"ask"}\n'
    '{"step_index":1,"type":"PLANNER_RESPONSE","content":"reply"}\n'
)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: ABSENT)


def _thread(
    monkeypatch: pytest.MonkeyPatch,
    thread: str = WORKER,
    provider: str = "claude",
    sessions: tuple[str, ...] = (NATIVE,),
) -> None:
    t3.public_view(
        monkeypatch,
        thread,
        {
            "nativeSessions": [
                {"provider": provider, "sessionId": uid} for uid in sessions
            ]
        },
    )


def _archive(
    home: Path,
    uid: str = NATIVE,
    provider: str = "claude",
    data: str = CLAUDE,
) -> Path:
    key = f"transcripts/{provider}/2026-01-01/{uid}"
    name = {
        "antigravity": "transcript_full.jsonl",
        "codex": f"rollout-2026-01-01-{uid}.jsonl",
    }.get(provider, f"{uid}.jsonl")
    with (home / "index.tsv").open("a", encoding="utf-8") as index:
        print(f"store:{key}\t{provider}\t{uid}\tworker\tunlinked\t{name}", file=index)
    path = home / "archive" / key / name
    path.parent.mkdir(parents=True)
    path.write_text(data, encoding="utf-8")
    return path


@pytest.mark.parametrize("thread", [WORKER, MAIN], ids=["sealed", "deleted"])
@pytest.mark.parametrize(
    "provider,data",
    [
        ("claude", CLAUDE),
        ("codex", CODEX),
        ("antigravity", AGY),
    ],
    ids=["claude", "codex", "antigravity"],
)
def test_archived_thread_matches_native_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    thread: str,
    provider: str,
    data: str,
) -> None:
    base = tmp_path / "selected"
    _thread(monkeypatch, thread, provider, (NATIVE, NATIVE))
    _archive(tmp_path, NATIVE, provider, data)
    args = ["view", "--view", "messages", "--json", "--base-dir", str(base)]
    for target in (NATIVE, thread):
        assert main([*args, target]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert [e["text"] for e in payload["events"]] == ["ask", "reply"]
        assert payload["source"] == "archive"


def test_mapped_session_honors_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _thread(monkeypatch, sessions=(EARLIER,))
    _archive(tmp_path, EARLIER)
    result = agentkit.agent.read_session_view(thread_id=WORKER, limit=1)
    assert [e.text for e in result.events] == ["reply"]


@pytest.mark.parametrize("partial", [True, False])
def test_distinct_sessions_are_not_silently_selected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, partial: bool
) -> None:
    _thread(monkeypatch, sessions=(EARLIER, NATIVE))
    _archive(tmp_path)
    if not partial:
        _archive(tmp_path, EARLIER, data=CLAUDE.replace("ask", "earlier"))
    with pytest.raises(agentkit.agent.SessionViewError) as error:
        agentkit.agent.read_session_view(thread_id=WORKER)
    assert EARLIER in str(error.value)
    assert NATIVE in str(error.value)
    assert ("missing" in str(error.value)) == partial
    if partial:
        assert str(error.value).split("missing")[-1].count(EARLIER) == 1


def test_wrong_provider_is_not_a_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _thread(monkeypatch)
    _archive(tmp_path, NATIVE, "codex", CODEX)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=WORKER)


def test_t3_id_collision_cannot_return_unrelated_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _thread(monkeypatch, MAIN)
    _archive(tmp_path, MAIN, data=CLAUDE.replace("ask", "unrelated"))
    with pytest.raises(agentkit.agent.SessionViewError) as error:
        agentkit.agent.read_session_view(thread_id=MAIN)
    assert NATIVE in str(error.value)


def test_unreadable_transcript_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _thread(monkeypatch)
    path = _archive(tmp_path)
    real_open = os.open

    def deny(file: Any, *args: Any, **kwargs: Any) -> int:
        if Path(file) == path:
            raise PermissionError("denied")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny)
    with pytest.raises(agentkit.agent.SessionViewError, match="denied"):
        agentkit.agent.read_session_view(thread_id=WORKER)


def test_live_view_never_reads_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _thread(monkeypatch)
    path = _archive(tmp_path)
    real_open = os.open
    reads = []

    def count(file: Any, *args: Any, **kwargs: Any) -> int:
        if Path(file) in (path, tmp_path / "index.tsv"):
            reads.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", count)
    live = ProcOutcome(
        0, b'{"items":[{"kind":"user","text":"live"}]}', b"", False, False
    )
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: live)
    result = agentkit.agent.read_session_view(thread_id=WORKER)
    assert [e.text for e in result.events] == ["live"]
    assert reads == []
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: ABSENT)
    assert agentkit.agent.read_session_view(thread_id=NATIVE).source == "archive"
    assert path in reads and tmp_path / "index.tsv" in reads


def test_empty_active_thread_stays_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    t3.public_view(monkeypatch, WORKER, {})
    _archive(tmp_path)
    result = agentkit.agent.read_session_view(thread_id=WORKER)
    assert result.source == "t3" and not result.events


def _empty_thread(
    home: Path, monkeypatch: pytest.MonkeyPatch, thread: str, *, active: bool = True
) -> None:
    if active:
        t3.public_view(monkeypatch, thread, {"empty": True})
    else:
        _thread(monkeypatch, thread)
    (home / ".agentkit").mkdir()
    (home / ".agentkit/config.json").write_text('{"transcriptArchive":{"packDir":"~"}}')


@pytest.mark.parametrize(
    "thread,active",
    [(WORKER, False), (MAIN, False), (WORKER, True)],
    ids=["sealed", "deleted", "unsealed"],
)
def test_empty_thread_shows_archived_gaps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    thread: str,
    active: bool,
) -> None:
    _empty_thread(tmp_path, monkeypatch, thread, active=active)
    data = t3.fixture(thread)
    data["tables"][t3.PREFIX + "messages"] = []
    data["tables"][t3.PREFIX + "turn_items"] = []
    t3.write(tmp_path, data)
    assert main(["view", thread]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "archive" and result["thread_id"] == thread
    assert result["gaps"] == ["native", "attachments"]


def test_unsealed_thread_only_uses_its_own_t3_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _empty_thread(tmp_path, monkeypatch, t3.NATIVE)
    _archive(tmp_path)
    t3.write(tmp_path, t3.fixture())
    assert agentkit.agent.read_session_view(thread_id=t3.NATIVE).source == "t3"
    t3.write(tmp_path, t3.fixture(t3.NATIVE))
    result = agentkit.agent.read_session_view(
        thread_id=t3.NATIVE, view="messages", limit=1
    )
    assert result.provider == "t3" and [e.text for e in result.events] == ["ok"]


def test_filtered_thread_keeps_live_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _empty_thread(tmp_path, monkeypatch, WORKER)
    t3.write(tmp_path, t3.fixture(WORKER))
    t3.public_view(monkeypatch, WORKER, {"empty": False})
    result = agentkit.agent.read_session_view(thread_id=WORKER, view="messages")
    assert result.source == "t3" and not result.events


def test_hidden_tool_items_cannot_trigger_archive_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _empty_thread(tmp_path, monkeypatch, WORKER)
    t3.write(tmp_path, t3.fixture(WORKER))
    payload = {
        "thread": {"threadId": WORKER},
        "items": [{"kind": "tool_call", "status": "failed"}],
        "sessionViewV1": {"empty": True},
    }
    live = ProcOutcome(0, json.dumps(payload).encode(), b"", False, False)
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: live)
    result = agentkit.agent.read_session_view(thread_id=WORKER, view="messages")
    assert result.source == "t3" and not result.events


def test_unsealed_thread_keeps_t3_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _empty_thread(tmp_path, monkeypatch, WORKER)
    t3.write(tmp_path, t3.fixture(WORKER))
    failure = ProcOutcome(0, b'{"items":[],"error":"failed"}', b"", False, False)
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: failure)
    assert agentkit.agent.read_session_view(thread_id=WORKER).error == "failed"
    t3.public_view(monkeypatch, WORKER, {"empty": True}, error="unavailable")
    assert agentkit.agent.read_session_view(thread_id=WORKER).error == "unavailable"


def test_disabled_archive_keeps_empty_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _thread(monkeypatch)
    monkeypatch.delenv(ARCHIVE_DIR_ENV)
    monkeypatch.delenv(ARCHIVE_INDEX_ENV)
    result = agentkit.agent.read_session_view(thread_id=WORKER)
    assert result.source == "t3" and not result.events


def test_remote_thread_does_not_use_local_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _thread(monkeypatch)
    _archive(tmp_path)
    result = agentkit.agent.read_session_view(thread_id=WORKER, environment_id="remote")
    assert result.source == "t3" and not result.events


def test_only_subagent_archive_does_not_replace_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _thread(monkeypatch)
    path = _archive(tmp_path)
    sub = path.parent / "subagents" / "agent-child.jsonl"
    sub.parent.mkdir()
    path.rename(sub)
    index = tmp_path / "index.tsv"
    index.write_text(
        index.read_text().replace(path.name, "subagents/agent-child.jsonl")
    )
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=WORKER)
    result = agentkit.agent.read_session_view(
        path=tmp_path / ".claude" / NATIVE / "subagents" / sub.name
    )
    assert [event.text for event in result.events] == ["ask", "reply"]


@pytest.mark.parametrize(
    "refs",
    [
        None,
        [{}],
        [{"provider": "unknown", "sessionId": NATIVE}],
        [{"provider": "claude", "sessionId": " "}],
    ],
)
def test_invalid_native_session_cannot_select_an_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refs: object
) -> None:
    _archive(tmp_path)
    t3.public_view(monkeypatch, WORKER, {"nativeSessions": refs})
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=WORKER)


def test_mismatched_thread_cannot_select_an_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path)
    t3.public_view(
        monkeypatch,
        WORKER,
        {"nativeSessions": [{"provider": "claude", "sessionId": NATIVE}]},
        response_id=MAIN,
    )
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=WORKER)


def test_thread_preserves_directory_name_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = "AAAAAAAA-1111-4111-8111-111111111111"
    _thread(monkeypatch, sessions=(uid,))
    _archive(tmp_path, uid)
    monkeypatch.delenv(ARCHIVE_INDEX_ENV)
    assert agentkit.agent.read_session_view(thread_id=WORKER).source == "archive"


def test_direct_subagent_key_cannot_replace_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _thread(monkeypatch)
    path = _archive(tmp_path)
    sub = path.parent / "subagents" / "agent-child.jsonl"
    sub.parent.mkdir()
    path.rename(sub)
    key = sub.relative_to(tmp_path / "archive")
    (tmp_path / "index.tsv").write_text(
        f"store:{key}\tclaude\t{NATIVE}\tworker\tunlinked\t\n"
    )
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=WORKER)


def test_live_empty_thread_skips_unreadable_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _empty_thread(tmp_path, monkeypatch, t3.CHILD)
    t3.write(tmp_path, t3.fixture())
    batch = next(tmp_path.glob("*.batch"))
    batch.write_bytes(b"[]")
    opened = []
    original = os.open

    def track(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == batch.name:
            opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", track)
    result = agentkit.agent.read_session_view(thread_id=t3.CHILD)
    assert result.source == "t3" and not result.events
    t3.write(tmp_path, t3.fixture(t3.CHILD))
    assert agentkit.agent.read_session_view(thread_id=t3.CHILD).source == "archive"
    assert not opened


def test_archived_dialogue_with_surviving_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path)
    t3.public_view(
        monkeypatch,
        WORKER,
        {
            "nativeSessions": [{"provider": "claude", "sessionId": NATIVE}],
            "designTreeMarkdown": "## Design Tree\n\n**card**",
        },
    )
    view = agentkit.agent.read_session_view(thread_id=WORKER, view="messages")
    assert view.source == "archive"
    assert [e.text for e in view.events] == ["ask", "reply"]
    assert agentkit.agent.render_session_view(view).endswith("**card**")
