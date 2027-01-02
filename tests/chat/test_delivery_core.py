"""What the delivery core promises, seen from the router."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat._attachments import Attachment
from agentkit.chat._router_store import RouterStore
from agentkit.chat._types import ENV_SOCKET, ThreadLog

Act = Callable[[int, str], None]


class _FileRuntime(MockRuntime):
    """Keeps the names of the files of each turn, and then calls `act` with its number."""

    max_file_bytes = 8

    def __init__(self) -> None:
        super().__init__()
        self.files: list[list[str]] = []
        self.act: Act = lambda _number, _sid: None

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        self.files.append([name for name, _ in files])
        super().turn(session_id, input_text, env)
        self.act(len(self.files), session_id)


def _files(tmp_path: Path, has_file: bool) -> list[str]:
    path = tmp_path / "a.txt"
    path.write_bytes(b"one")
    return [str(path)] if has_file else []


def _post(core: Core, router: Router, sid: str, text: str, after: str = "") -> str:
    session = router.session(sid)
    assert session is not None
    return session.post(text, after=after or core.list_messages("p1", "k1")[-1].id)


@pytest.mark.parametrize("has_file", [False, True])
def test_second_post_of_a_turn_is_not_refused(tmp_path: Path, has_file: bool) -> None:
    runtime = _FileRuntime()
    posts: list[str] = []
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(_number: int, sid: str) -> None:
            posts.append(_post(core, router, sid, "one"))
            posts.append(_post(core, router, sid, "two", posts[0]))

        runtime.act = act
        router.on_message("p1", "k1", "look", files=_files(tmp_path, has_file))
    assert len(posts) == 2
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("has_file", [False, True])
def test_answered_message_does_not_come_again_after_a_failed_turn(
    tmp_path: Path, has_file: bool
) -> None:
    runtime = _FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(number: int, sid: str) -> None:
            if number == 1:
                _post(core, router, sid, "answered")
                raise RuntimeError("late failure")

        runtime.act = act
        with pytest.raises(RuntimeError, match="late failure"):
            router.on_message("p1", "k1", "look", files=_files(tmp_path, has_file))
        router.on_message("p1", "k1", "next")
    history, _, news = runtime.calls[1][1].rpartition("\n\n")
    assert "look" in history
    assert "look" not in news and news.endswith("next")
    assert runtime.files[1] == []


def test_file_of_a_failed_turn_comes_after_later_posts(tmp_path: Path) -> None:
    runtime = _FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(number: int, _sid: str) -> None:
            if number == 2:
                raise RuntimeError("upload failed")

        runtime.act = act
        router.on_message("p1", "k1", "hi")
        with pytest.raises(RuntimeError, match="upload failed"):
            router.on_message("p1", "k1", "look", files=_files(tmp_path, True))
        first = _post(core, router, "sess-1", "one")
        _post(core, router, "sess-1", "two", first)
        router.on_message("p1", "k1", "next")
    assert runtime.files[-1] == ["a.txt"]


@pytest.mark.parametrize("is_killed", [False, True])
def test_close_leaves_nothing_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_killed: bool
) -> None:
    programs: list[subprocess.Popen[bytes]] = []

    class Popen(subprocess.Popen[bytes]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            programs.append(self)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    runtime = MockRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (_, router):
        router.on_message("p1", "k1", "hi")
        (program,), socket = programs, Path(runtime.calls[0][2][ENV_SOCKET])
        assert program.poll() is None and socket.exists()
        if is_killed:
            program.kill()
            program.wait()
            with pytest.raises(RuntimeError, match="has stopped"):
                router.on_message("p1", "k1", "again")
    assert program.poll() is not None
    assert not socket.exists()
    assert router.snapshot().closed


def test_nobody_follows_a_thread_that_cannot_be_read(tmp_path: Path) -> None:
    runtime = MockRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "old")
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        path = tmp_path / "data" / "p1" / "threads" / f"{thread.id}.jsonl"
        log = path.read_bytes()
        path.write_bytes(log + b"{\n")
        with pytest.raises(json.JSONDecodeError):
            router.subscribe("sess-2", thread.id)
        path.write_bytes(log)
        assert [sub.session_id for sub in router.subscribers_of(thread.id)] == [
            "sess-1"
        ]
        router.subscribe("sess-2", thread.id)
        router.on_message("p1", "k1", "new")
    prompts = [prompt for sid, prompt, *_ in runtime.calls if sid == "sess-2"]
    assert len(prompts) == 1 and "old" not in prompts[0]


def test_a_message_that_nobody_can_read_now_gives_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MockRuntime()

    def fail(*_: object) -> None:
        raise OSError("disk is away")

    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        seen = router.ingest_message("p1", "k1", "hi")
        with monkeypatch.context() as patch:
            patch.setattr(core, "thread_log", fail)
            for sync in (True, False):
                with pytest.raises(OSError, match="disk is away"):
                    router.wake(seen.thread.id, sync=sync)
        assert runtime.calls == []
        router.wake(seen.thread.id, sync=True)
        with monkeypatch.context() as patch:
            patch.setattr(core, "thread_log", fail)
            assert router.unsubscribe("sess-1", seen.thread.id)
    assert len(runtime.calls) == 1


def test_a_name_that_is_no_text_stops_nothing(tmp_path: Path) -> None:
    name, runtime = "sess-\ud800", MockRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "one")
        assert router.session(name) is None
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        with pytest.raises(UnicodeEncodeError):
            router.subscribe(name, thread.id)
        router.on_message("p1", "k1", "two")
        assert [sub.session_id for sub in router.subscribers_of(thread.id)] == [
            "sess-1"
        ]
    assert len(runtime.calls) == 2


def test_a_log_that_breaks_after_the_wake_gives_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, reads = MockRuntime(), 0
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        seen = router.ingest_message("p1", "k1", "hi")
        read_log = core.thread_log

        def read_once(project: str, tid: str) -> ThreadLog:
            nonlocal reads
            reads += 1
            if reads > 1:
                raise OSError("disk is away")
            return read_log(project, tid)

        with monkeypatch.context() as patch:
            patch.setattr(core, "thread_log", read_once)
            with pytest.raises(OSError, match="disk is away"):
                router.wake(seen.thread.id, sync=True)
        assert runtime.calls == []
        router.wake(seen.thread.id, sync=True)
    assert len(runtime.calls) == 1


def test_wake_retries_failed_finish_save_on_existing_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    runtime = MockRuntime()
    fail_save = {"on": False}
    real_save = RouterStore.save

    def flaky_save(self: RouterStore, rows: Any, next_sub_gen: int) -> None:
        if fail_save["on"]:
            raise OSError("disk full")
        real_save(self, rows, next_sub_gen)

    monkeypatch.setattr(RouterStore, "save", flaky_save)
    with chat(data_dir, RecordingAdapter(), runtime) as (_, router):
        router.on_message("p1", "k1", "first")
        seen = router.ingest_message("p1", "k1", "second")
        assert [row.cur for row in RouterStore(data_dir).load_v2()[0]] == [0]

        fail_save["on"] = True
        with pytest.raises(OSError, match="disk full"):
            router.wake(seen.thread.id, sync=True)
        assert len(runtime.calls) == 2
        assert [row.cur for row in RouterStore(data_dir).load_v2()[0]] == [0]

        with pytest.raises(OSError, match="disk full"):
            router.wake(seen.thread.id, sync=True)
        assert [row.cur for row in RouterStore(data_dir).load_v2()[0]] == [0]

        fail_save["on"] = False
        router.wake(seen.thread.id, sync=True)
        assert [row.cur for row in RouterStore(data_dir).load_v2()[0]] == [1]
        assert len(runtime.calls) == 2
