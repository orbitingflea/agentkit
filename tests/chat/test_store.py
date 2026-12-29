"""Tests for per-thread JSON metadata and append-only JSONL message persistence."""

from __future__ import annotations

import errno
import json
import os
import weakref
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import is_msg_id

from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread


def test_save_load_find_and_project_isolation(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    t1 = Thread(
        id="abc123",
        key="topic-auth",
        title="Auth refactor",
        session_id="sess-1",
        status="open",
        title_shown=("Auth refactor",),
    )
    store.save("proj-a", t1)

    path = tmp_path / "proj-a" / "threads" / "abc123.json"
    assert path.is_file()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"id", "key", "title", "session_id", "status"}
    assert list((tmp_path / "proj-a" / "threads").iterdir()) == [path]

    assert store.load("proj-a", "abc123") == t1
    assert store.find_by_key("proj-a", "topic-auth") == t1
    assert store.find_by_key("proj-b", "topic-auth") is None
    assert store.list_all("proj-b") == []


def test_list_projects_scans_valid_projects_and_skips_foreign_entries(
    tmp_path: Path,
) -> None:
    assert ThreadStore(tmp_path / "missing").list_projects() == []

    store = ThreadStore(tmp_path)
    assert store.list_projects() == []

    for project, tid in (("proj-a", "a1"), ("proj-b", "b1"), (".dotfiles", "d1")):
        store.save(
            project,
            Thread(
                id=tid,
                key=f"key-{tid}",
                title="T",
                status="open",
                title_shown=("T",),
            ),
        )
    (tmp_path / "stray-file").write_text("x", encoding="utf-8")
    (tmp_path / "no-threads").mkdir()
    (tmp_path / "bad\\dir" / "threads").mkdir(parents=True)

    assert store.list_projects() == [".dotfiles", "proj-a", "proj-b"]


def test_find_by_id_scans_valid_dirs_handles_edge_cases_and_preserves_ambiguity(
    tmp_path: Path,
) -> None:
    assert ThreadStore(tmp_path / "missing").find_by_id("t1") == []
    file_root = tmp_path / "not-a-dir"
    file_root.write_text("x", encoding="utf-8")
    assert ThreadStore(file_root).find_by_id("t1") == []

    loop_a, loop_b = tmp_path / "loop-a", tmp_path / "loop-b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    assert ThreadStore(loop_a).find_by_id("t1") == []

    root = tmp_path / "data"
    store = ThreadStore(root)
    for project, tid in (
        ("proj-b", "shared"),
        ("proj-a", "shared"),
        (".dotfiles", "d1"),
    ):
        store.save(
            project,
            Thread(
                id=tid,
                key=f"key-{project}-{tid}",
                title="T",
                status="open",
                title_shown=("T",),
            ),
        )
    (root / "stray-file").write_text("x", encoding="utf-8")
    (root / "no-threads").mkdir()
    (root / "bad\\dir" / "threads").mkdir(parents=True)
    (root / "broken-link").symlink_to(tmp_path / "nowhere")
    (root / "loop-link").symlink_to(loop_a)

    assert [p for p, _ in store.find_by_id("shared")] == ["proj-a", "proj-b"]
    assert [p for p, _ in store.find_by_id("d1")] == [".dotfiles"]
    assert store.find_by_id("missing") == []
    for bad_tid in ("", "..", ".hidden"):
        assert store.find_by_id(bad_tid) == []


def test_find_by_id_reads_only_exact_matches_in_cold_and_changed_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = ThreadStore(tmp_path)
    writer.save("a", Thread("other", "k1", "Other"))
    writer.save("b", Thread("target", "k2", "Original"))
    reader = ThreadStore(tmp_path)
    opened: list[str] = []
    real_open = Path.open

    def track_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.suffix == ".json":
            opened.append(path.name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    assert reader.find_by_id("Target") == []
    assert reader.find_by_id("x" * 500) == []
    assert [(p, t.title) for p, t in reader.find_by_id("target")] == [("b", "Original")]
    assert opened == ["target.json"]

    assert len(reader.list_all("a")) == len(reader.list_all("b")) == 1
    writer.save("a", Thread("target", "k3", "Added"))
    writer.save("b", Thread("target", "k2", "Changed"))
    writer.save("b", Thread("unrelated", "k4", "Unrelated"))
    opened.clear()
    assert reader.find_by_id("Target") == []
    assert [(p, t.title) for p, t in reader.find_by_id("target")] == [
        ("a", "Added"),
        ("b", "Changed"),
    ]
    assert opened == ["target.json", "target.json"]
    assert [t.id for t in reader.list_all("b")] == ["target", "unrelated"]


def test_find_by_id_releases_deleted_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TrackedThread(Thread):
        pass

    loaded: list[weakref.ReferenceType[Thread]] = []

    def track_thread(*args: Any, **kwargs: Any) -> Thread:
        thread = TrackedThread(*args, **kwargs)
        loaded.append(weakref.ref(thread))
        return thread

    writer = ThreadStore(tmp_path)
    writer.save("a", Thread("one", "k1", "First"))
    writer.save("a", Thread("two", "k2", "Second"))
    reader = ThreadStore(tmp_path)
    monkeypatch.setattr("agentkit.chat._store.Thread", track_thread)
    assert reader.find_by_id("one")
    (tmp_path / "a" / "threads" / "one.json").unlink()
    assert reader.find_by_id("two")
    assert loaded[0]() is None


def test_find_by_id_keeps_surviving_cache_after_dir_touch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    for idx in range(5):
        store.save("a", Thread(f"t{idx}", f"k{idx}", f"T{idx}"))
    assert len(store.list_all("a")) == 5

    threads_dir = tmp_path / "a" / "threads"
    opened: list[str] = []
    listdir_hits = 0
    real_open = Path.open
    real_listdir = os.listdir

    def counting_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.suffix == ".json":
            opened.append(path.name)
        return real_open(path, *args, **kwargs)

    def counting_listdir(path: Any = ".") -> Any:
        nonlocal listdir_hits
        if Path(path) == threads_dir:
            listdir_hits += 1
        return real_listdir(path)

    monkeypatch.setattr(Path, "open", counting_open)
    monkeypatch.setattr(os, "listdir", counting_listdir)
    before_st = os.stat(threads_dir)
    touch = threads_dir / ".touch"
    touch.write_text("x")
    touch.unlink()
    os.utime(
        threads_dir,
        ns=(before_st.st_atime_ns, before_st.st_mtime_ns + 1_000_000_000),
    )
    assert os.stat(threads_dir).st_mtime_ns != before_st.st_mtime_ns
    assert store.find_by_id("missing") == []
    assert listdir_hits == 1
    assert len(store.list_all("a")) == 5
    assert opened == []


def test_find_by_id_raises_only_for_matching_symlink_loop(tmp_path: Path) -> None:
    d = tmp_path / "a" / "threads"
    d.mkdir(parents=True)
    (d / "loop.json").symlink_to("loop.json")
    store = ThreadStore(tmp_path)
    assert store.find_by_id("missing") == []
    with pytest.raises(OSError) as exc:
        store.find_by_id("loop")
    assert exc.value.errno == errno.ELOOP


@pytest.mark.parametrize("operation", ["stat", "listdir"])
def test_find_by_id_propagates_permission_error_instead_of_hiding_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    store = ThreadStore(tmp_path)
    for project in ("proj-a", "proj-b"):
        store.save(
            project,
            Thread(id="t1", key=f"k-{project}", title="T", status="open"),
        )
    blocked = tmp_path / "proj-b" / "threads"
    original = getattr(os, operation)

    def deny_access(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path) == blocked:
            raise PermissionError(13, "denied", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, operation, deny_access)
    with pytest.raises(PermissionError):
        store.find_by_id("t1")


def test_append_edit_and_materialize_messages(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    t1 = Thread(
        id="abc123",
        key="topic-auth",
        title="Auth",
        session_id="sess-1",
        status="open",
    )
    store.save("proj-a", t1)
    assert store.list_messages("proj-a", "abc123") == []

    m1 = store.append_message("proj-a", "abc123", "user", "hello")
    m2 = store.append_message("proj-a", "abc123", "agent", "draft", ext_id="plat-9")
    store.append_edit("proj-a", "abc123", m2.id, "final")

    assert is_msg_id(m1.id, 1) and (m1.role, m1.text) == ("user", "hello")
    assert is_msg_id(m2.id, 2) and (m2.role, m2.text) == ("agent", "draft")
    assert m1.id != m2.id

    jsonl_path = tmp_path / "proj-a" / "threads" / "abc123.jsonl"
    lines = [
        json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert set(lines[0].keys()) == {"op", "id", "role", "text", "ts", "ext_id"}
    assert lines[2] == {"op": "edit", "id": m2.id, "text": "final"}

    msgs = store.list_messages("proj-a", "abc123")
    assert len(msgs) == 2
    assert msgs[1].text == "final"
    assert msgs[1].ts == m2.ts

    found = store.get_message_with_ext_id("proj-a", "abc123", m2.id)
    assert found == (msgs[1], "plat-9")
    assert store.get_message_with_ext_id("proj-a", "abc123", "m-99") is None

    # ThreadStore.list_all ignores sibling .jsonl files.
    assert store.list_all("proj-a") == [
        Thread(
            id="abc123",
            key="topic-auth",
            title="Auth",
            session_id="sess-1",
            status="open",
            title_shown=("Auth",),
        )
    ]


def test_unicode_line_separators_round_trip(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    tricky = "before\u2028mid\u2029next\x85after"
    store.append_message("proj-a", "t1", "user", tricky)
    store.append_message("proj-a", "t1", "agent", "ok")
    assert [m.text for m in store.list_messages("proj-a", "t1")] == [tricky, "ok"]


@pytest.mark.parametrize(
    "content",
    [
        "\n",
        "not-json\n",
        "[]\n",
        '{"op":"delete","id":"m-1"}\n',
        '{"op":"add","id":"m-1"}\n',
        '{"op":"add","id":"m-1","role":"user","text":123,"ts":"t","ext_id":""}\n',
        '{"op":"add","id":"m-1","role":"system","text":"x","ts":"t","ext_id":""}\n',
        (
            '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"add","id":"m-1","role":"user","text":"b","ts":"t","ext_id":""}\n'
        ),
        '{"op":"edit","id":"m-1","text":"x"}\n',
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"edit","id":"m-1","text":"b","ts":"extra"}\n'
        ),
    ],
)
def test_rejects_malformed_jsonl_records(tmp_path: Path, content: str) -> None:
    store = ThreadStore(tmp_path)
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    (threads_dir / "t1.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        store.list_messages("proj-a", "t1")


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b", "bad\x00name"])
def test_rejects_unsafe_project_segments(tmp_path: Path, bad: str) -> None:
    store = ThreadStore(tmp_path)
    with pytest.raises(ValueError):
        store.list_all(bad)


def test_rejects_malformed_thread_file(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    bad_file = threads_dir / "bad.json"
    bad_file.write_text(json.dumps({"id": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError):
        store.load("proj-a", "bad")

    bad_status = threads_dir / "bad2.json"
    bad_status.write_text(
        json.dumps(
            {
                "id": "bad2",
                "key": "k",
                "title": "t",
                "session_id": "s",
                "status": "archived",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        store.load("proj-a", "bad2")

    base = {
        "id": "bad3",
        "key": "k",
        "title": "t",
        "session_id": "s",
        "status": "open",
    }
    for patch in (
        {"summary": None},
        {"extra": "x"},
        {"summary": "old", "extra": "x"},
        {"session_id": None},
        {"title": 123},
        {"id": "other"},
        {"key": ""},
        {"follow": "off"},
        {"follow": 0},
        {"follow": None},
    ):
        bad3 = threads_dir / "bad3.json"
        bad3.write_text(json.dumps({**base, **patch}), encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed thread file"):
            store.load("proj-a", "bad3")


def test_thread_follow_persists_only_when_false(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    t = Thread(id="t1", key="k1", title="T1", status="open")
    assert t.follow is True
    store.save("proj-a", t)
    path = tmp_path / "proj-a" / "threads" / "t1.json"
    assert "follow" not in json.loads(path.read_text(encoding="utf-8"))
    loaded = store.load("proj-a", "t1")
    assert loaded is not None and loaded.follow is True

    t.follow = False
    store.save("proj-a", t)
    assert json.loads(path.read_text(encoding="utf-8"))["follow"] is False
    loaded = store.load("proj-a", "t1")
    assert loaded is not None and loaded.follow is False

    t.follow = True
    store.save("proj-a", t)
    assert "follow" not in json.loads(path.read_text(encoding="utf-8"))

    # Explicit `"follow": true` in a file still loads cleanly as True.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["follow"] = True
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = store.load("proj-a", "t1")
    assert loaded is not None and loaded.follow is True

    with pytest.raises(TypeError, match="follow must be a bool"):
        store.save("proj-a", Thread("t2", "k2", "T2", follow=cast(Any, "off")))


def test_loads_legacy_thread_file_with_summary(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    legacy = threads_dir / "t-1.json"
    legacy.write_text(
        json.dumps(
            {
                "id": "t-1",
                "key": "k",
                "title": "t",
                "session_id": "s",
                "status": "open",
                "summary": "old",
            }
        ),
        encoding="utf-8",
    )
    thread = store.load("proj-a", "t-1")
    assert thread is not None
    assert thread == Thread(
        id="t-1",
        key="k",
        title="t",
        session_id="s",
        status="open",
        title_shown=("t",),
    )

    store.save("proj-a", thread)
    assert json.loads(legacy.read_text(encoding="utf-8")) == {
        "id": "t-1",
        "key": "k",
        "title": "t",
        "session_id": "s",
        "status": "open",
    }


def test_reply_to_round_trips_and_legacy_records_load(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    legacy = '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":"9"}\n'
    (threads_dir / "t1.jsonl").write_text(legacy, encoding="utf-8")

    m2 = store.append_message("proj-a", "t1", "agent", "b", "10,11", reply_to="m-1")
    m3 = store.append_message("proj-a", "t1", "user", "c")
    assert (m2.reply_to, m3.reply_to) == ("m-1", "")
    assert is_msg_id(m2.id, 2) and is_msg_id(m3.id, 3)
    store.append_edit("proj-a", "t1", m2.id, "b2")

    lines = (threads_dir / "t1.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines[0] == legacy.rstrip("\n")
    assert json.loads(lines[1])["reply_to"] == "m-1"
    assert "reply_to" not in json.loads(lines[2])
    msgs = store.list_messages("proj-a", "t1")
    assert [(m.id, m.text, m.reply_to) for m in msgs] == [
        ("m-1", "a", ""),
        (m2.id, "b2", "m-1"),
        (m3.id, "c", ""),
    ]


@pytest.mark.parametrize(
    "content",
    [
        '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","reply_to":5}\n',
        (
            '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":"",'
            '"reply_to":"m-0","extra":""}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":"",'
            '"reply_to":5}\n'
        ),
    ],
)
def test_rejects_malformed_reply_records(tmp_path: Path, content: str) -> None:
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    (threads_dir / "t1.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed add record"):
        ThreadStore(tmp_path).list_messages("proj-a", "t1")


def test_find_by_ext_id_matches_whole_and_chunk_ids(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.append_message("proj-a", "t1", "user", "a", ext_id="100")
    m2 = store.append_message("proj-a", "t1", "agent", "b", ext_id="200,201,202")
    store.append_message("proj-a", "t1", "agent", "c")
    assert (
        store.find_by_ext_id("proj-a", "t1", "100")
        == store.list_messages("proj-a", "t1")[0]
    )
    for ext_id in ("200,201,202", "200", "201", "202"):
        found = store.find_by_ext_id("proj-a", "t1", ext_id)
        assert found is not None and found.id == m2.id
    assert store.find_by_ext_id("proj-a", "t1", "") is None
    assert store.find_by_ext_id("proj-a", "t1", "20") is None
    assert store.find_by_ext_id("proj-a", "missing", "100") is None


def test_message_files_round_trip_and_survive_edits(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    plain = store.append_message("proj-a", "t1", "agent", "plain")
    sent = store.append_message(
        "proj-a",
        "t1",
        "agent",
        "",
        ext_id="x",
        reply_to="m-1",
        files=["a.txt", "b.png"],
    )
    store.append_edit("proj-a", "t1", sent.id, "caption")

    assert (plain.files, sent.files) == ((), ("a.txt", "b.png"))
    path = tmp_path / "proj-a" / "threads" / "t1.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert "files" not in records[0]
    assert records[1]["files"] == ["a.txt", "b.png"]
    assert records[1]["reply_to"] == "m-1"
    msgs = store.list_messages("proj-a", "t1")
    assert [(m.text, m.reply_to, m.files) for m in msgs] == [
        ("plain", "", ()),
        ("caption", "m-1", ("a.txt", "b.png")),
    ]
    assert store.get_message_with_ext_id("proj-a", "t1", sent.id) == (msgs[1], "x")


@pytest.mark.parametrize("files", ['"a.txt"', '[""]', "[1]", "null"])
def test_rejects_malformed_add_files(tmp_path: Path, files: str) -> None:
    threads_dir = tmp_path / "proj-a" / "threads"
    threads_dir.mkdir(parents=True)
    (threads_dir / "t1.jsonl").write_text(
        '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"",'
        f'"files":{files}}}\n'
    )
    with pytest.raises(ValueError, match="Malformed add record"):
        ThreadStore(tmp_path).list_messages("proj-a", "t1")
