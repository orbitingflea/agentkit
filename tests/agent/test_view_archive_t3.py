from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _view
from agentkit.agent._cli import main
from agentkit.agent._proc import ProcOutcome

THREAD = "thread:delegated-task:sample"
NATIVE = "bbbb1111-1111-4111-8111-111111111111"
CHILD = "child-42"
STAMP = "2026-01-01T00:00:00Z"
PREFIX = "orchestration_v2_projection_"


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fixture(uid: str = THREAD, version: int = 1) -> dict[str, Any]:
    def row(**kwargs: Any) -> dict[str, Any]:
        return {"thread_id": uid, **kwargs}

    def message(key: str, role: str, text: str) -> dict[str, Any]:
        return row(
            role=role,
            message_id=key,
            created_at=STAMP,
            payload_json=encode(
                {"id": key, "threadId": uid, "role": role, "text": text}
            ),
        )

    def turn(ordinal: int, kind: str, **kwargs: Any) -> dict[str, Any]:
        return row(
            ordinal=ordinal,
            turn_item_id=str(ordinal),
            type=kind,
            payload_json=encode({"type": kind, "threadId": uid, **kwargs}),
        )

    ref = {"driver": "claudeAgent", "nativeId": NATIVE, "strength": "strong"}
    child = {**ref, "nativeId": CHILD}
    return {
        "format": "t3thread1",
        "thread_id": uid,
        "version": version,
        "metadata": {
            "aliases": [
                ["claudeAgent", NATIVE],
                ["claudeAgent", CHILD],
                ["codex", "attempt"],
            ],
            "gaps": ["native", "attachments"],
            "snapshot": STAMP,
        },
        "tables": {
            PREFIX + "threads": [row(payload_json=encode({"id": uid}))],
            PREFIX
            + "messages": [
                message("a", "assistant", "ok"),
                message("b", "user", "问\n?"),
            ],
            PREFIX
            + "turn_items": [
                turn(1, "user_message", messageId="b", text="", textOmitted=True),
                turn(2, "command_execution", input="pwd", output="/tmp", exitCode=0),
                turn(3, "assistant_message", messageId="a", text="ok"),
            ],
            PREFIX
            + "provider_threads": [
                row(
                    provider_thread_id="pt",
                    driver="claudeAgent",
                    payload_json=encode({"nativeThreadRef": ref}),
                ),
                row(provider_thread_id="p2", driver="codex", payload_json="{}"),
            ],
            PREFIX
            + "run_attempts": [
                row(
                    provider_thread_id="p2",
                    payload_json=encode({"nativeThreadId": "attempt"}),
                )
            ],
            PREFIX
            + "subagents": [
                {
                    "thread_id": "parent",
                    "child_thread_id": uid,
                    "payload_json": encode(
                        {
                            "driver": "claudeAgent",
                            "nativeTaskRef": child,
                            "childThreadId": uid,
                        }
                    ),
                }
            ],
            "extension": [
                row(blob={"base64": "AP8="}, n=None, real=0.125, integer=2**62)
            ],
        },
    }


def write(
    home: Path,
    data: dict[str, Any],
    *,
    raw: bytes | None = None,
    uid: str | None = None,
) -> bytes:
    uid = uid or data["thread_id"]
    metadata = data["metadata"]
    raw = raw if raw is not None else (encode(data) + "\n").encode()
    compressed = gzip.compress(raw, mtime=0)
    name = sha256(compressed).hexdigest() + ".gz"
    (home / name).write_bytes(compressed)
    digest = sha256(raw).hexdigest()
    rel = sha256(uid.encode()).hexdigest() + ".json"
    source = ["t3", uid, "", rel, STAMP, data["version"], len(raw), digest, "t3thread1"]
    manifest = (
        encode([source, [[name, 0, len(compressed), len(compressed)]], metadata]) + "\n"
    ).encode()
    batch = sha256(manifest).hexdigest() + ".batch"
    (home / batch).write_bytes(manifest)
    with (home / "index.tsv").open("a") as out:
        for key in dict.fromkeys([uid, *(a[1] for a in metadata["aliases"])]):
            print(
                f"store:sessions/{batch}\tt3\t{encode(key)[1:-1]}\towner\tverified\t{rel}\t{len(raw)}\t{STAMP}\tt3thread1\t{digest}",
                file=out,
            )
    return raw


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / ".agentkit").mkdir()
    (tmp_path / ".agentkit/config.json").write_text(
        encode({"transcriptArchive": {"index": "~/index.tsv", "packDir": "~"}})
    )


def test_cli_and_raw_bytes(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    raw = write(tmp_path, fixture())
    for key in (THREAD, NATIVE, CHILD, "attempt"):
        assert main(["view", key, "--source", "t3", "--raw"]) == 0
        assert capsysbinary.readouterr().out == raw
        assert main(["view", key, "--json"]) == 0
        result = json.loads(capsysbinary.readouterr().out)
        assert result["source"] == "archive" and result["provider"] == "t3"
        assert result["thread"]["native"] is False
        assert result["thread"]["thread_id"] == THREAD
        assert result["thread"]["sha256"] == sha256(raw).hexdigest()
        assert result["thread"]["size"] == len(raw)
        assert result["thread"]["gaps"] == ["native", "attachments"]
        assert [e["kind"] for e in result["events"]] == [
            "user",
            "tool_call",
            "assistant",
        ]
    assert main(["view", THREAD, "--view", "messages", "--limit", "1"]) == 0
    text = capsysbinary.readouterr().out.decode()
    assert "t3" in text and '"native": false' in text and "attachments" in text
    assert "Assistant: ok" in text and "User:" not in text


def test_archive_only_and_native_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, fixture())
    file = tmp_path / f"{NATIVE}.jsonl"
    file.write_text('{"type":"user","message":{"role":"user","content":"original"}}\n')
    with (tmp_path / "index.tsv").open("a") as out:
        print(f"{file}\tclaude\t{NATIVE}\towner\tverified\t", file=out)
    assert (
        agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "original"
    )
    live = ProcOutcome(
        0, b'{"items":[{"kind":"user","text":"live"}]}', b"", False, False
    )
    monkeypatch.setattr(_view, "run_process", lambda *a, **kw: live)
    assert agentkit.agent.read_session_view(thread_id=THREAD).events[0].text == "live"
    (tmp_path / "userdata").mkdir()
    (tmp_path / "userdata/statev2.sqlite").write_bytes(b"invalid")
    for key, flags, expected in (
        (NATIVE, ["--archive-only"], "original"),
        (NATIVE, ["--source", "t3"], "问"),
        (THREAD, ["--archive-only"], "问"),
    ):
        assert main(["view", key, *flags]) == 0
        assert expected in capsys.readouterr().out
    for flags in (["--environment", "remote"], ["--path"], ["--start-line", "2"]):
        assert main(["view", "--archive-only", *flags, THREAD]) == 1


@pytest.mark.parametrize("native", [None, NATIVE])
def test_deleted_thread_with_no_native_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: str | None
) -> None:
    write(tmp_path, fixture())
    (tmp_path / "userdata").mkdir()
    with closing(sqlite3.connect(tmp_path / "userdata/statev2.sqlite")) as db, db:
        db.executescript("""
            CREATE TABLE orchestration_v2_projection_threads(thread_id,deleted_at);
            CREATE TABLE orchestration_v2_projection_provider_threads(provider_thread_id,thread_id,driver,payload_json);
            CREATE TABLE orchestration_v2_projection_run_attempts(provider_thread_id,thread_id,payload_json);
        """)
        db.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?,?)",
            (THREAD, STAMP),
        )
        ref = {"nativeId": native, "driver": "claudeAgent", "strength": "strong"}
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt',?,'claudeAgent',?)",
            (THREAD, encode({"nativeThreadRef": ref})),
        )
    monkeypatch.setattr(
        _view,
        "run_process",
        lambda *a, **kw: ProcOutcome(0, b'{"items":[]}', b"", False, False),
    )
    assert agentkit.agent.read_session_view(thread_id=THREAD).events[0].text == "问\n?"


def test_ambiguous_alias_and_versions(tmp_path: Path) -> None:
    write(tmp_path, fixture(version=2))
    write(tmp_path, fixture())
    assert (agentkit.agent.read_session_view(thread_id=CHILD).thread or {})[
        "version"
    ] == 2
    write(tmp_path, fixture("second"))
    with pytest.raises(agentkit.agent.SessionViewError) as error:
        agentkit.agent.read_session_view(thread_id=CHILD)
    assert THREAD in str(error.value) and "second" in str(error.value)
    assert (agentkit.agent.read_session_view(thread_id=THREAD).thread or {})[
        "thread_id"
    ] == THREAD


@pytest.mark.parametrize("uid", [" ../x/y\t\n\\z ", "thread:α", NATIVE.upper()])
def test_literal_keys(
    tmp_path: Path, uid: str, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, fixture(uid))
    assert main(["view", "--archive-only", "--json", uid]) == 0
    assert json.loads(capsys.readouterr().out)["thread"]["thread_id"] == uid


@pytest.mark.parametrize(
    "bad",
    [
        "index",
        "id",
        "aliases",
        "driver",
        "metadata",
        "payload",
        "order",
        "blob",
        "missing",
        "json",
        "owner",
        "size",
    ],
)
def test_reject_broken_archive(tmp_path: Path, bad: str) -> None:
    data = fixture()
    key = THREAD
    tables = data["tables"]
    raw = None
    if bad == "aliases":
        data["metadata"]["aliases"][0][1] = "fake"
        key = "fake"
    elif bad == "driver":
        data["metadata"]["aliases"][0][0] = "codex"
    elif bad == "metadata":
        raw = encode(data).encode()
        data["metadata"]["gaps"] = []
    elif bad == "payload":
        tables[PREFIX + "messages"][0]["payload_json"] = "[]"
    elif bad == "order":
        tables[PREFIX + "turn_items"].reverse()
    elif bad == "blob":
        tables["extension"][0]["blob"]["base64"] = "@@"
    elif bad == "missing":
        del tables[PREFIX + "threads"]
    elif bad == "json":
        raw = b"{"
    elif bad == "owner":
        tables[PREFIX + "messages"][0]["thread_id"] = "foreign"
    elif bad == "id":
        data["thread_id"] = "other"
    write(tmp_path, data, raw=raw, uid=THREAD)
    index = tmp_path / "index.tsv"
    if bad == "index":
        key = "fake"
        index.write_text(index.read_text().replace(CHILD, key))
    elif bad == "size":
        fields = index.read_text().split("\t")
        fields[6] = "1"
        index.write_text("\t".join(fields))
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=key)


def test_failed_before_provider_turn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = fixture()
    data["metadata"]["aliases"] = []
    tables = data["tables"]
    for name in ("provider_threads", "messages", "turn_items", "subagents"):
        tables[PREFIX + name] = []
    tables[PREFIX + "run_attempts"] = [
        {"thread_id": THREAD, "status": "failed", "payload_json": '{"error":"exit-42"}'}
    ]
    write(tmp_path, data)
    assert main(["view", THREAD]) == 0
    text = capsys.readouterr().out
    assert "exit-42" in text and "Assistant:" not in text
    assert main(["view", THREAD, "--json", "--view", "messages"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (
        result["events"] == []
        and result["thread"]["rows"][PREFIX + "run_attempts"] == 1
    )


def test_tied_t3_versions(tmp_path: Path) -> None:
    write(tmp_path, fixture())
    data = fixture()
    data["metadata"]["gaps"] = ["native"]
    write(tmp_path, data)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=THREAD)


def test_same_batch_ambiguous_alias(tmp_path: Path) -> None:
    write(tmp_path, fixture())
    write(tmp_path, fixture("another"))
    batches = list(tmp_path.glob("*.batch"))
    lines = b"".join(sorted(batch.read_bytes() for batch in batches))
    combined = sha256(lines).hexdigest() + ".batch"
    (tmp_path / combined).write_bytes(lines)
    index = tmp_path / "index.tsv"
    for batch in batches:
        index.write_text(index.read_text().replace(batch.name, combined))
    with pytest.raises(agentkit.agent.SessionViewError) as error:
        agentkit.agent.read_session_view(thread_id=CHILD)
    assert THREAD in str(error.value) and "another" in str(error.value)
    assert (agentkit.agent.read_session_view(thread_id="another").thread or {})[
        "thread_id"
    ] == "another"


def test_missing_latest_payload_does_not_downgrade(tmp_path: Path) -> None:
    write(tmp_path, fixture())
    raw = write(tmp_path, fixture(version=2))
    name = sha256(gzip.compress(raw, mtime=0)).hexdigest() + ".gz"
    (tmp_path / name).unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=CHILD)


def test_system_message_and_dynamic_tool(tmp_path: Path) -> None:
    data = fixture()
    tables = data["tables"]
    user = tables[PREFIX + "messages"][1]
    user["payload_json"] = encode(
        {**json.loads(user["payload_json"]), "createdBy": "system"}
    )
    tool = tables[PREFIX + "turn_items"][1]
    tool["type"] = "dynamic_tool"
    tool["payload_json"] = encode(
        {
            "type": "dynamic_tool",
            "toolName": "search",
            "input": {"q": "foo"},
            "output": [42],
        }
    )
    write(tmp_path, data)
    events = agentkit.agent.read_session_view(thread_id=THREAD, view="activity").events
    assert [e.kind for e in events] == ["notice", "tool_call", "assistant"]
    assert (
        events[1].tool_name == "search"
        and events[1].args == {"q": "foo"}
        and events[1].output == "[42]"
    )
    messages = agentkit.agent.read_session_view(
        thread_id=THREAD, view="messages"
    ).events
    assert [e.text for e in messages] == ["ok"]


def test_retry_and_unmatched_messages(tmp_path: Path) -> None:
    data = fixture()
    tables = data["tables"]
    messages = tables[PREFIX + "messages"]
    messages[0]["created_at"] = "2026-01-01T00:00:03Z"
    messages.append(
        dict(
            messages[0],
            message_id="extra",
            created_at="2026-01-01T00:00:01Z",
            payload_json=encode({"text": "earlier"}),
        )
    )
    tables[PREFIX + "turn_items"][1]["updated_at"] = "2026-01-01T00:00:02.500Z"
    tables[PREFIX + "run_attempts"][0].update(
        status="failed",
        payload_json=encode(
            {"nativeThreadId": "attempt", "completedAt": "2026-01-01T00:00:02Z"}
        ),
    )
    write(tmp_path, data)
    assert [
        e.kind for e in agentkit.agent.read_session_view(thread_id=THREAD).events
    ] == [
        "user",
        "assistant",
        "tool_result",
        "tool_call",
        "assistant",
    ]
    for view in ("messages", "trace", "activity"):
        assert (
            agentkit.agent.read_session_view(thread_id=THREAD, view=view, limit=1)
            .events[0]
            .text
            == "ok"
        )


def test_unreadable_alias_does_not_hide_primary(tmp_path: Path) -> None:
    write(tmp_path, fixture())
    next(tmp_path.glob("*.batch")).unlink()
    write(tmp_path, fixture(CHILD))
    result = agentkit.agent.read_session_view(thread_id=CHILD)
    assert result.thread and result.thread["thread_id"] == CHILD


def test_padded_thread_id(tmp_path: Path) -> None:
    write(tmp_path, fixture())
    padded = f" {THREAD}\t"
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=padded)
    write(tmp_path, fixture(padded))
    result = agentkit.agent.read_session_view(thread_id=padded)
    assert result.thread and result.thread["thread_id"] == padded


@pytest.mark.parametrize(
    ("kind", "args", "result"),
    [
        ("file_search", {"pattern": "needle"}, {"results": [{"fileName": "found"}]}),
        ("web_search", {"patterns": ["query"]}, {"results": [{"title": "found"}]}),
        ("file_change", {"fileName": "one"}, {"output": "found"}),
        ("subagent", {"prompt": "task"}, {"result": "found"}),
    ],
)
def test_tool_results(
    tmp_path: Path, kind: str, args: dict[str, Any], result: dict[str, Any]
) -> None:
    data = fixture()
    tool = data["tables"][PREFIX + "turn_items"][1]
    tool.update(type=kind, payload_json=encode({"type": kind, **args, **result}))
    write(tmp_path, data)
    activity = agentkit.agent.read_session_view(thread_id=THREAD, view="activity")
    assert activity.events[1].args == args
    assert "found" not in agentkit.agent.render_session_view(activity, view="trace")
    assert agentkit.agent.render_session_view(activity).count("found") == 1


def test_escaped_surrogate(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    data = fixture()
    data["tables"][PREFIX + "messages"][0]["payload_json"] = json.dumps(
        {"text": "a\ud800b"}
    )
    raw = write(tmp_path, data)
    for flags in ([], ["--json"]):
        assert main(["view", THREAD, *flags]) == 0
        assert b"a?b" in capsysbinary.readouterr().out
    assert main(["view", THREAD, "--source", "t3", "--raw"]) == 0
    assert capsysbinary.readouterr().out == raw


def test_referenced_message_turn_ids(tmp_path: Path) -> None:
    data = fixture()
    data["tables"][PREFIX + "turn_items"][2]["run_id"] = "retry"
    write(tmp_path, data)
    event = agentkit.agent.read_session_view(thread_id=THREAD).events[-1]
    assert (event.item_id, event.run_id, event.ts) == ("3", "retry", STAMP)


@pytest.mark.parametrize(
    ("text", "kind"),
    [("/compact", "control"), ("Delegated task x [completed]", "notice")],
)
def test_user_channel(tmp_path: Path, text: str, kind: str) -> None:
    data = fixture()
    data["tables"][PREFIX + "messages"][1]["payload_json"] = encode({"text": text})
    write(tmp_path, data)
    activity = agentkit.agent.read_session_view(thread_id=THREAD, view="activity")
    assert activity.events[0].kind == kind
    assert [
        e.text
        for e in agentkit.agent.read_session_view(
            thread_id=THREAD, view="messages"
        ).events
    ] == ["ok"]
    assert text not in agentkit.agent.render_session_view(activity, view="trace")


def test_source_header(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path, fixture())
    assert main(["view", THREAD]) == 0
    header = json.loads(capsys.readouterr().out.splitlines()[0])
    assert (header["source"], header["provider"]) == ("archive", "t3")


def test_unmatched_message_ties(tmp_path: Path) -> None:
    data = fixture()
    rows = data["tables"][PREFIX + "messages"]
    for key in ("first", "second"):
        rows.append(dict(rows[0], message_id=key, payload_json=encode({"text": key})))
    write(tmp_path, data)
    events = agentkit.agent.read_session_view(thread_id=THREAD, limit=2).events
    assert [event.text for event in events] == ["first", "second"]


def test_missing_message_text(tmp_path: Path) -> None:
    data = fixture()
    data["tables"][PREFIX + "messages"][1]["payload_json"] = "{}"
    write(tmp_path, data)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=THREAD)
