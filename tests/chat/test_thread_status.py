"""Tests for read-only `thread-id` lookup and `Core.set_display_status`."""

from __future__ import annotations

import json
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat
from support.cli import run_cli, run_t3_cli

from agentkit.chat import Core, Router, SessionInvalidError
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.router import DEFAULT_SYSTEM_PROMPT
from agentkit.chat.t3code import T3Bridge, t3_system_prompt
from agentkit.chat.testing import MockAdapter, MockRuntime, RecordingAdapter


def test_store_find_by_id_scans_projects_and_ignores_unsafe_ids(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    t_plain = Thread(
        id="abc123",
        key="k1",
        title="T1",
        session_id="s1",
        status="open",
        title_shown=("T1",),
    )
    t_dot = Thread(
        id="def456",
        key="k2",
        title="T2",
        session_id="s2",
        status="open",
        title_shown=("T2",),
    )
    store.save("proj-a", t_plain)
    store.save(".hidden-proj", t_dot)
    (tmp_path / "not-a-project").mkdir()
    (tmp_path / "stray-file").write_text("x", encoding="utf-8")

    assert store.find_by_id("abc123") == [("proj-a", t_plain)]
    assert store.find_by_id("def456") == [(".hidden-proj", t_dot)]
    assert store.find_by_id("missing") == []
    assert store.find_by_id("ABC123") == []
    for bad in (
        "",
        ".",
        "..",
        ".tmp",
        "a/b",
        "a\\b",
        "a\x00b",
        "\ud800",
        "x" * 250,
        "x" * 251,
    ):
        assert store.find_by_id(bad) == []

    dup = Thread(id="abc123", key="k3", title="T3", session_id="s3", status="open")
    store.save("proj-b", dup)
    assert [p for p, _ in store.find_by_id("abc123")] == ["proj-a", "proj-b"]


def test_cli_thread_id_stable_across_rename_and_cold_rebuild(tmp_path: Path) -> None:
    observed: list[str] = []
    fail_once = {"flag": True}

    def on_turn(sid: str, _prompt: str, env: Mapping[str, str]) -> None:
        if sid == "sess-1" and fail_once["flag"] and observed:
            fail_once["flag"] = False
            raise SessionInvalidError("expired")
        proc = run_cli(["thread-id"], env)
        assert proc.returncode == 0, proc.stderr
        observed.append(proc.stdout.strip())

    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime(on_turn)) as (core, router):
        router.on_message("p1", "topic-1", "hi")
        assert core.on_rename("p1", "topic-1", "topic-2", "Renamed")
        router.on_message("p1", "topic-2", "after reset")

        assert not fail_once["flag"]
        assert len(observed) == 2
        tid = observed[0]
        assert tid == observed[1] and tid != "" and "/" not in tid
        assert core.set_display_status(tid, "blocked") is True
        assert core.set_display_status(tid, None) is True

    assert adapter.statuses == [
        ("p1", "topic-2", "blocked"),
        ("p1", "topic-2", None),
    ]


def test_t3_bridge_thread_id_and_pending_rebuild_session(tmp_path: Path) -> None:
    ids: list[str] = []
    fail_second = {"flag": True}

    with tempfile.TemporaryDirectory(prefix="act3-") as sock_dir:
        sock = Path(sock_dir) / "bridge.sock"

        def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
            if sid == "sess-1" and fail_second["flag"] and ids:
                fail_second["flag"] = False
                raise SessionInvalidError("gone")
            proc = run_t3_cli(["--socket", str(sock), "thread-id"], thread_id=sid)
            assert proc.returncode == 0, proc.stderr
            ids.append(proc.stdout.strip())

        with (
            chat(tmp_path / "data", MockAdapter(), MockRuntime(on_turn)) as (
                _core,
                router,
            ),
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message("p1", "k1", "first")
            session = router.session("sess-1")
            assert session is not None
            assert session.thread_id == ids[0]
            router.on_message("p1", "k1", "second")

    assert not fail_second["flag"]
    assert len(ids) == 2
    assert ids[0] == ids[1]


def test_set_display_status_does_not_persist_and_works_when_done(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        session = router.session("sess-1")
        assert session is not None
        tid = session.thread_id
        core.update_thread("p1", "k1", status="done")

        assert core.set_display_status(tid, "done") is True
        assert adapter.statuses == [("p1", "k1", "done")]
        assert core.set_display_status(tid, "in_progress") is True
        raw = json.loads((tmp_path / "p1" / "threads" / f"{tid}.json").read_text())
        assert raw["status"] == "done"
        # Only the stored status and title owner persist, never the display status.
        assert set(raw) == {"id", "key", "title", "session_id", "status", "title_auto"}


def test_set_display_status_optional_adapter_unknown_and_validation(
    tmp_path: Path,
) -> None:
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        session = router.session("sess-1")
        assert session is not None
        assert core.set_display_status(session.thread_id, "blocked") is True
        for unknown in (
            "nope",
            "",
            "..",
            "../p1",
            "a/b",
            ".hidden",
            "\ud800",
            "x" * 251,
        ):
            assert core.set_display_status(unknown, "blocked") is False

        with pytest.raises(TypeError, match="thread_id must be a string"):
            core.set_display_status(cast(Any, 123), "blocked")
        with pytest.raises(TypeError, match="status must be a string"):
            core.set_display_status(session.thread_id, cast(Any, 123))
        with pytest.raises(ValueError, match="status must be non-empty or None"):
            core.set_display_status(session.thread_id, "")

        # Duplicate immutable id across two projects must raise ValueError.
        dup_store = ThreadStore(tmp_path)
        dup_store.save(
            "p2",
            Thread(
                id=session.thread_id,
                key="k2",
                title="dup",
                session_id="s-2",
                status="open",
            ),
        )
        with pytest.raises(ValueError, match="Ambiguous thread_id"):
            core.set_display_status(session.thread_id, "blocked")


def test_set_display_status_skips_io_lock_and_drains_on_close(tmp_path: Path) -> None:
    send_entered = threading.Event()
    send_release = threading.Event()
    status_entered = threading.Event()
    status_release = threading.Event()

    def on_send(_project: str, _key: str, _text: str) -> None:
        send_entered.set()
        assert send_release.wait(timeout=3.0)

    def on_set_status(_project: str, _key: str, status: str | None) -> None:
        if status == "hold":
            status_entered.set()
            assert status_release.wait(timeout=3.0)

    adapter = RecordingAdapter(on_send=on_send, on_set_status=on_set_status)
    core = Core(data_dir=tmp_path, adapter=adapter)
    router = Router(core, runtime=MockRuntime(), data_dir=tmp_path)
    router.on_message("p1", "k1", "hi")
    session = router.session("sess-1")
    assert session is not None
    tid = session.thread_id

    post_t = threading.Thread(target=core.post, args=("p1", "k1", "slow"))
    post_t.start()
    assert send_entered.wait(timeout=2.0)
    # set_display_status completes while send() holds the per-thread I/O lock.
    assert core.set_display_status(tid, "in_progress") is True
    send_release.set()
    post_t.join(timeout=3.0)

    hold_t = threading.Thread(target=core.set_display_status, args=(tid, "hold"))
    hold_t.start()
    assert status_entered.wait(timeout=2.0)

    router_closed = threading.Event()
    closed = threading.Event()
    close_t = threading.Thread(
        target=lambda: (router.close(), router_closed.set(), core.close(), closed.set())
    )
    close_t.start()
    # Wait past router/IPC shutdown so the check below proves core.close() blocks on set_display_status.
    assert router_closed.wait(timeout=3.0)
    assert not closed.wait(timeout=0.08)
    status_release.set()
    hold_t.join(timeout=3.0)
    close_t.join(timeout=3.0)
    assert closed.is_set()

    with pytest.raises(RuntimeError, match="Core is closed"):
        core.set_display_status(tid, "blocked")


def test_system_prompts_mention_thread_id_without_task_or_discord_coupling(
    tmp_path: Path,
) -> None:
    t3_prompt = t3_system_prompt(tmp_path / "b.sock")
    for prompt in (DEFAULT_SYSTEM_PROMPT, t3_prompt):
        assert "thread-id" in prompt
        assert "agentkit chat thread ID" in prompt
        assert "agentkit-task" not in prompt.lower()
        assert "discord" not in prompt.lower()


def test_sync_display_statuses_applies_authoritative_map_and_respects_owns_project(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter(hidden_projects={"p2"})
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k2", "two")
        router.on_message("p2", "k3", "foreign")
        s1 = router.session("sess-1")
        s2 = router.session("sess-2")
        s3 = router.session("sess-3")
        assert s1 is not None and s2 is not None and s3 is not None

        synced = core.sync_display_statuses(
            {s1.thread_id: "in_progress", s3.thread_id: "blocked", "unknown-id": "done"}
        )
        assert synced == 2
        assert sorted(adapter.statuses) == [
            ("p1", "k1", "in_progress"),
            ("p1", "k2", None),
        ]

        adapter.statuses.clear()
        assert core.sync_display_statuses({}) == 2
        assert sorted(adapter.statuses) == [
            ("p1", "k1", None),
            ("p1", "k2", None),
        ]

        with pytest.raises(TypeError, match="mapping"):
            core.sync_display_statuses(cast(Any, [("a", "b")]))
        with pytest.raises(TypeError, match="thread_id must be a string"):
            core.sync_display_statuses(cast(Any, {1: "blocked"}))
        with pytest.raises(TypeError, match="status must be a string"):
            core.sync_display_statuses(cast(Any, {s1.thread_id: 1}))
        with pytest.raises(ValueError, match="non-empty"):
            core.sync_display_statuses({s1.thread_id: ""})
        with pytest.raises(TypeError, match="fail_fast must be a bool"):
            core.sync_display_statuses({}, fail_fast=cast(Any, 1))

    with pytest.raises(RuntimeError, match="Core is closed"):
        core.sync_display_statuses({})


def test_set_display_status_respects_owns_project(tmp_path: Path) -> None:
    adapter = RecordingAdapter(hidden_projects={"p2"})
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "owned")
        router.on_message("p2", "k2", "foreign")
        s1 = router.session("sess-1")
        s2 = router.session("sess-2")
        assert s1 is not None and s2 is not None

        assert core.set_display_status(s2.thread_id, "blocked") is False
        assert adapter.statuses == []

        # Duplicate ID in an unowned project does not make the owned ID ambiguous.
        ThreadStore(tmp_path).save(
            "p2",
            Thread(
                id=s1.thread_id,
                key="k-foreign",
                title="dup",
                session_id="",
                status="open",
            ),
        )
        assert core.set_display_status(s1.thread_id, "done") is True
        assert adapter.statuses == [("p1", "k1", "done")]


def test_sync_display_statuses_isolates_corrupt_files_ambiguity_and_adapter_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fail_keys: set[str] = set()
    ok_statuses: list[tuple[str, str, str | None]] = []

    def on_set_status(project: str, key: str, status: str | None) -> None:
        if key in fail_keys:
            raise RuntimeError(f"boom on {key}")
        ok_statuses.append((project, key, status))

    adapter = RecordingAdapter(on_set_status=on_set_status)
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        router.on_message("p1", "k2", "two")
        router.on_message("p2", "k3", "three")
        s1 = router.session("sess-1")
        s2 = router.session("sess-2")
        s3 = router.session("sess-3")
        assert s1 is not None and s2 is not None and s3 is not None

        # Corrupt JSON and invalid UTF-8 files in allowed projects must not block sync.
        (tmp_path / "p1" / "threads" / "bad-json.json").write_text(
            "{not json", encoding="utf-8"
        )
        (tmp_path / "p1" / "threads" / "bad-utf8.json").write_bytes(b"\xff\xfe")
        # Duplicate thread ID across two allowed projects is skipped as ambiguous.
        ThreadStore(tmp_path).save(
            "p2",
            Thread(
                id=s2.thread_id,
                key="k-dup",
                title="dup",
                session_id="",
                status="open",
            ),
        )

        with caplog.at_level("WARNING", logger="agentkit.chat._core"):
            synced = core.sync_display_statuses(
                {
                    s1.thread_id: "in_progress",
                    s2.thread_id: "blocked",
                    s3.thread_id: "done",
                }
            )
        assert synced == 2
        assert sorted(ok_statuses) == [
            ("p1", "k1", "in_progress"),
            ("p2", "k3", "done"),
        ]
        assert "Skipping unreadable thread file" in caplog.text
        assert "Skipping ambiguous thread_id" in caplog.text

        # Steady-state fail_fast=False isolates per-thread adapter errors.
        ok_statuses.clear()
        fail_keys.add("k1")
        with caplog.at_level("WARNING", logger="agentkit.chat._core"):
            assert core.sync_display_statuses({s3.thread_id: "blocked"}) == 1
        assert ok_statuses == [("p2", "k3", "blocked")]
        assert "Failed to sync display status" in caplog.text

        # Initial snapshot fail_fast=True propagates the first adapter error.
        with pytest.raises(RuntimeError, match="boom on k1"):
            core.sync_display_statuses({s3.thread_id: "blocked"}, fail_fast=True)
