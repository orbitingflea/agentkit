from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3

import agentkit.agent
from agentkit.agent._cli import main

archive = t3.archive


def test_updated_tool_preserves_turn_and_run_order(tmp_path: Path) -> None:
    data = t3.fixture()
    tables = data["tables"]
    turns = tables[t3.PREFIX + "turn_items"]
    for turn in turns:
        turn["run_id"] = "r"
    turns[1]["updated_at"] = "2026-01-01T00:00:10Z"
    rows = tables[t3.PREFIX + "messages"]
    rows[0]["created_at"] = "2026-01-01T00:00:05Z"
    rows.append(
        dict(
            rows[0],
            run_id="r",
            message_id="extra",
            created_at="2026-01-01T00:00:07Z",
            payload_json=t3.encode({"text": "extra"}),
        )
    )
    t3.write(tmp_path, data)
    events = agentkit.agent.read_session_view(
        thread_id=t3.THREAD, view="activity"
    ).events
    assert [event.item_id for event in events] == ["1", "extra", "2", "3"]
    last = agentkit.agent.read_session_view(
        thread_id=t3.THREAD, view="messages", limit=1
    )
    assert last.events[0].text == "ok"


@pytest.mark.parametrize("table", ["runs", "run_attempts", "nodes"])
def test_undated_failure_follows_its_run(tmp_path: Path, table: str) -> None:
    data = t3.fixture()
    tables = data["tables"]
    turns = tables[t3.PREFIX + "turn_items"]
    turns[0]["run_id"] = turns[1]["run_id"] = "first"
    turns[1].update(
        type="reasoning",
        payload_json=t3.encode({"type": "reasoning", "text": "thought"}),
    )
    turns[2]["run_id"] = "second"
    tables.setdefault(t3.PREFIX + table, []).append(
        {
            "thread_id": t3.THREAD,
            "run_id": "first",
            "status": "failed",
            "payload_json": "{}",
        }
    )
    t3.write(tmp_path, data)
    events = agentkit.agent.read_session_view(
        thread_id=t3.THREAD, view="activity"
    ).events
    assert [e.kind for e in events] == ["user", "thinking", "tool_result", "assistant"]


def test_unknown_times_keep_input_order_and_raw_bytes(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    data = t3.fixture()
    rows = data["tables"][t3.PREFIX + "messages"]
    rows[1]["created_at"] = t3.STAMP[:-1]
    for key, ts in [("one", None), ("two", t3.STAMP[:-1]), ("dated", t3.STAMP)]:
        rows.append(
            dict(
                rows[0],
                message_id=key,
                created_at=ts,
                payload_json=t3.encode({"text": key}),
            )
        )
    raw = t3.write(tmp_path, data)
    assert main(["view", t3.THREAD, "--source", "t3", "--raw"]) == 0
    assert capsysbinary.readouterr().out == raw
    assert main(["view", t3.THREAD, "--view", "messages", "--json"]) == 0
    events = json.loads(capsysbinary.readouterr().out)["events"]
    assert [e["text"] for e in events] == ["问\n?", "ok", "dated", "one", "two"]
    assert [e["ts"] for e in events] == [None, t3.STAMP, t3.STAMP, None, None]


@pytest.mark.parametrize("flags", [["--json"], ["--source", "t3", "--raw"]])
def test_wrong_latest_member_name(
    tmp_path: Path, flags: list[str], capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    t3.write(tmp_path, t3.fixture())
    t3.write(tmp_path, t3.fixture(version=2))
    index = tmp_path / "index.tsv"
    lines = index.read_text().splitlines()
    position = max(
        i for i, line in enumerate(lines) if line.split("\t")[2] == t3.THREAD
    )
    fields = lines[position].split("\t")
    fields[5] = "0" * 64 + ".json"
    lines[position] = "\t".join(fields)
    index.write_text("\n".join(lines) + "\n")
    assert main(["view", t3.THREAD, *flags]) == 1
    result = capsysbinary.readouterr()
    assert not result.out and b"'version': 2" in result.err
    (tmp_path / Path(fields[0]).name).unlink()
    assert main(["view", t3.THREAD, *flags]) == 1
    assert not capsysbinary.readouterr().out


@pytest.mark.parametrize("view", ["trace", "activity"])
@pytest.mark.parametrize(
    "completed, last",
    [
        ("2026-01-01T00:00:01Z", "assistant"),
        ("2026-01-01T00:00:02Z", "tool_result"),
        ("2026-01-01T00:00:01", "tool_result"),
        (None, "tool_result"),
    ],
)
def test_same_run_retry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    view: str,
    completed: str | None,
    last: str,
) -> None:
    data = t3.fixture()
    tables = data["tables"]
    turns = tables[t3.PREFIX + "turn_items"]
    turns[0]["run_id"] = "other"
    turns[1]["run_id"] = turns[2]["run_id"] = "r"
    messages = tables[t3.PREFIX + "messages"]
    messages[1]["created_at"] = "2026-01-01T00:00:10Z"
    messages[0]["created_at"] = "2026-01-01T00:00:02Z"
    tables[t3.PREFIX + "run_attempts"][0].update(
        status="failed", run_id="r", completed_at=completed
    )
    t3.write(tmp_path, data)
    flags = ["view", t3.THREAD, "--view", view, "--json"]
    assert main(flags) == 0
    events = json.loads(capsys.readouterr().out)["events"]
    assert [e["kind"] for e in events[:2]] == ["user", "tool_call"]
    assert {e["kind"] for e in events[2:]} == {"assistant", "tool_result"}
    assert main([*flags, "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == [events[-1]]
    assert events[-1]["kind"] == last


@pytest.mark.parametrize("damage", ["missing", "corrupt", "denied"])
def test_primary_with_unreadable_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    for version in range(1, 5):
        t3.write(tmp_path, t3.fixture(version=version))
    batches = {path.name for path in tmp_path.glob("*.batch")}
    for name in batches:
        if damage == "missing":
            (tmp_path / name).unlink()
        if damage == "corrupt":
            (tmp_path / name).write_bytes(b"[]")
    original = os.open
    opened = []

    def track(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == tmp_path / "index.tsv":
            opened.append(path)
        if damage == "denied" and path in batches:
            raise PermissionError(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", track)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.CHILD)
    assert len(opened) == 1
    assert not caplog.records
    t3.write(tmp_path, t3.fixture(t3.CHILD))
    result = agentkit.agent.read_session_view(thread_id=t3.CHILD)
    assert result.thread and result.thread["thread_id"] == t3.CHILD
    assert len(opened) == 2
    (warning,) = caplog.records
    assert warning.levelname == "WARNING" and t3.CHILD in warning.message


@pytest.mark.parametrize("native", [False, True])
def test_only_matching_rows_are_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    from agentkit.agent import _view, _view_archive_index

    index = tmp_path / "index.tsv"
    if native:
        file = tmp_path / f"{t3.NATIVE}.jsonl"
        file.write_text(
            '{"type":"user","message":{"role":"user","content":"native"}}\n'
        )
        index.write_text(f"{file}\tclaude\t{t3.NATIVE}\towner\tverified\t\n")
    else:
        t3.write(tmp_path, t3.fixture())
    for i in range(16):
        data = t3.fixture(f"unrelated-{i}")
        data["metadata"]["aliases"] = []
        t3.write(tmp_path, data)
    retained = []

    def track(*args: Any, **kwargs: Any) -> _view_archive_index.IndexMatches:
        matches = _view_archive_index.read_index(*args, **kwargs)
        retained.append(
            len(matches.other_owners)
            + len(matches.threads)
            + sum(map(len, matches.native.values()))
        )
        return matches

    monkeypatch.setattr(_view, "read_index", track)
    result = agentkit.agent.read_session_view(
        thread_id=t3.NATIVE if native else t3.THREAD
    )
    assert result.events[0].text == ("native" if native else "问\n?")
    assert retained == [1]


def test_archive_reader_interfaces(tmp_path: Path) -> None:
    from collections import deque

    from agentkit.agent._view_archive import (
        ArchiveConfig,
        resolve_archived_for_path,
        resolve_archived_for_session_id,
    )
    from agentkit.agent._view_archive_config import ArchiveConfig as Config
    from agentkit.agent._view_archive_config import view_provider_name
    from agentkit.agent._view_archive_index import read_matching_index_rows
    from agentkit.agent._view_archive_pack import (
        Frame,
        Member,
        Version,
        _read_object,
        load_member,
        t3_member_name,
    )
    from agentkit.agent._view_archive_t3 import (
        _decode,
        extract_t3_aliases,
        read_t3_archive,
    )
    from agentkit.agent._view_decode import _decode_record

    data = t3.fixture()
    raw = t3.write(tmp_path, data)
    index = tmp_path / "index.tsv"
    config = ArchiveConfig(archive_index=index, pack_dir=tmp_path)
    assert isinstance(config, Config)
    assert extract_t3_aliases(data["tables"], t3.THREAD) == set(
        map(tuple, data["metadata"]["aliases"])
    )
    for uid in (t3.THREAD, t3.CHILD):
        (row,) = read_matching_index_rows(index, uid, "t3")
        assert row.rel == t3_member_name(t3.THREAD)
        hit = load_member(tmp_path, row)
        assert isinstance(hit, Member) and isinstance(hit.source, Version)
        (frame,) = hit.frames
        assert (
            isinstance(frame, Frame)
            and len(_read_object(tmp_path, frame.name, frame)) == frame.size
        )
        archive = read_t3_archive(config, uid, view="activity", limit=None)
        assert archive and archive.raw == raw
        assert _decode(hit, hit.read(tmp_path), "activity", None) == archive
    path = tmp_path / f"{t3.NATIVE}.jsonl"
    record = {"type": "user", "message": {"role": "user", "content": "native"}}
    path.write_text(json.dumps(record) + "\n")
    with index.open("a") as out:
        print(f"{path}\tclaude\t{t3.NATIVE}\towner\tverified\t", file=out)
    match = resolve_archived_for_path(path, config)
    assert match and match == resolve_archived_for_session_id(t3.NATIVE, config)
    events, provider = _decode_record(
        record, line=1, pending_agy_calls=deque(), path=path
    )
    assert provider == match.provider == view_provider_name("claude")
    assert events[0].text == "native"
