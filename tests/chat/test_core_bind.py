"""Tests for external session binding, open-thread caps, and `on_change` hooks."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, last_prompt_id, wait_until

from agentkit.chat import Core, MockAdapter, MockRuntime, Router, Thread, ThreadSummary
from agentkit.chat._ipc import send_command
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN, SessionInvalidError
from agentkit.chat.testing import RecordingAdapter


def _change_adapter(core_ref: list[Core], *, fail: bool = False) -> RecordingAdapter:
    def on_change(project: str, _key: str) -> None:
        # Reading threads inside on_change proves Core releases _meta_lock first.
        _ = core_ref[0].list_threads(project)
        if fail:
            raise RuntimeError("observer broke")

    return RecordingAdapter(on_change_hook=on_change)


@contextmanager
def _chat(
    tmp_path: Path,
    adapter: MockAdapter | RecordingAdapter,
    runtime: MockRuntime,
    core_ref: list[Core] | None = None,
    **kw: Any,
) -> Generator[tuple[Core, Router]]:
    with chat(tmp_path, adapter, runtime, **kw) as (core, router):
        if core_ref is not None:
            core_ref.append(core)
        yield core, router


def test_bind_thread_creates_fills_and_is_idempotent(tmp_path: Path) -> None:
    core_ref: list[Core] = []
    adapter = _change_adapter(core_ref)
    ThreadStore(tmp_path).save(
        "p1",
        Thread(id="t-empty", key="k-empty", title="E", session_id="", status="open"),
    )
    with _chat(tmp_path, adapter, MockRuntime(), core_ref) as (core, router):
        assert router.bind_thread("p1", "k1", "ext-1") == ThreadSummary(
            "k1", "k1", "open"
        )
        assert router.bind_thread("p1", "k1", "ext-1") == ThreadSummary(
            "k1", "k1", "open"
        )
        assert adapter.changes == [("p1", "k1")]

        assert router.bind_thread("p1", "k1", "ext-1", title="T").title == "T"
        assert router.bind_thread("p1", "k-empty", "ext-2", title="F").title == "F"
        assert adapter.changes == [("p1", "k1"), ("p1", "k1"), ("p1", "k-empty")]

        session = router.session("ext-2")
        assert session is not None and session.thread_id == "t-empty"
        assert core.list_messages("p1", "k1") == []


def test_bind_thread_rejects_conflicts_and_bad_input(tmp_path: Path) -> None:
    with _chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.bind_thread("p1", "k1", "ext-1")
        with pytest.raises(ValueError, match="already bound"):
            router.bind_thread("p1", "k1", "ext-other")
        for project, key in (("p1", "k2"), ("p2", "k1")):
            with pytest.raises(ValueError, match="already bound"):
                router.bind_thread(project, key, "ext-1")
        for args in (("", "k", "s"), ("p", "", "s"), ("p", "k", "")):
            with pytest.raises(ValueError, match="non-empty"):
                router.bind_thread(*args)
        with pytest.raises(TypeError):
            router.bind_thread("p1", "k3", "ext-3", title=cast(Any, 5))
        assert [t.key for t in core.list_threads("p1")] == ["k1"]
        assert core.list_threads("p2") == []


def test_pre_bound_first_turn_injects_open_threads_without_start(
    tmp_path: Path,
) -> None:
    runtime = MockRuntime()
    with _chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k-a", "a", title="Alpha")
        router.bind_thread("p1", "k-b", "ext-1")
        router.on_message("p1", "k-b", "hello")
        router.on_message("p1", "k-b", "again")
        b_msgs = core.list_messages("p1", "k-b")

    assert [sid for sid, _ in runtime.started] == ["sess-1"]
    assert [(sid, prompt) for sid, prompt, _ in runtime.calls[1:]] == [
        (
            "ext-1",
            f"Other open threads in this project:\n- [k-a] Alpha\n\n[{b_msgs[0].id}] hello",
        ),
        ("ext-1", f"[{b_msgs[1].id}] again"),
    ]


def test_bind_during_first_start_keeps_bound_session(tmp_path: Path) -> None:
    router: Router

    class BindingRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            router.bind_thread("p1", "k1", "ext-1")
            return super().start(system_prompt)

    runtime = BindingRuntime()
    with _chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hello")
        wait_until(lambda: bool(runtime.calls))
        m1_id = core.list_messages("p1", "k1")[0].id
        assert runtime.calls[0][:2] == ("ext-1", f"[{m1_id}] hello")
        assert router.session("ext-1") is not None
        assert router.session("sess-1") is None


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        (None, ["k1", "k2", "k3", "k4"]),
        (4, ["k1", "k2", "k3", "k4"]),
        (3, ["k2", "k3", "k1"]),
        (1, ["k2"]),
    ],
)
def test_max_open_threads_keeps_most_recent(
    tmp_path: Path, cap: int | None, expected: list[str]
) -> None:
    store = ThreadStore(tmp_path)
    threads_dir = tmp_path / "p1" / "threads"
    for n, mtime in ((1, 2000.0), (2, 1000.0), (3, 3000.0), (4, 2000.0)):
        thread = Thread(
            id=f"t{n}", key=f"k{n}", title=f"k{n}", session_id="", status="open"
        )
        store.save("p1", thread)
        os.utime(threads_dir / f"t{n}.json", (mtime, mtime))
    # The message log is newer than k2's metadata; k1 and k4 tie on thread id.
    store.append_message("p1", "t2", "user", "hi")
    os.utime(threads_dir / "t2.jsonl", (5000.0, 5000.0))

    runtime = MockRuntime()
    with _chat(tmp_path, MockAdapter(), runtime, max_open_threads=cap) as (
        core,
        router,
    ):
        router.on_message("p1", "k5", "new")
        m1_id = core.list_messages("p1", "k5")[0].id

    assert runtime.calls[0][1] == "\n".join(
        ["Other open threads in this project:"]
        + [f"- [{key}]" for key in expected]
        + ["", f"[{m1_id}] new"]
    )


@pytest.mark.parametrize("cap", [0, -1, True, 1.5, "2"])
def test_max_open_threads_rejects_invalid(tmp_path: Path, cap: object) -> None:
    with pytest.raises(ValueError, match="max_open_threads"):
        Router(
            Core(data_dir=tmp_path, adapter=MockAdapter()),
            runtime=MockRuntime(),
            data_dir=tmp_path,
            max_open_threads=cast(Any, cap),
        )


def test_thread_mtime_uses_latest_file(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    assert store.thread_mtime("p1", "t1") == 0.0
    store.save("p1", Thread(id="t1", key="k", title="k", session_id="", status="open"))
    os.utime(tmp_path / "p1" / "threads" / "t1.json", (100.0, 100.0))
    assert store.thread_mtime("p1", "t1") == 100.0
    store.append_message("p1", "t1", "user", "hi")
    os.utime(tmp_path / "p1" / "threads" / "t1.jsonl", (50.0, 50.0))
    assert store.thread_mtime("p1", "t1") == 100.0


def test_on_change_fires_after_each_committed_mutation(tmp_path: Path) -> None:
    core_ref: list[Core] = []
    adapter = _change_adapter(core_ref)

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        def cli(cmd: str, **args: object) -> dict[str, Any]:
            return send_command(env[ENV_SOCKET], env[ENV_TOKEN], cmd, dict(args))

        msg_id = cli("post", text="draft", after=last_prompt_id(prompt))["msg_id"]
        cli("edit", msg_id=msg_id, text="final")
        cli("update-thread", status="done")

    with _chat(tmp_path, adapter, MockRuntime(on_turn=on_turn), core_ref) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hi")
        assert adapter.changes == [("p1", "k1")] * 4

        adapter.changes.clear()
        assert core.on_close("p1", "missing") is False
        assert core.on_close("p1", "k1") is True
        assert core.on_rename("p1", "k1", "k2") is True
        (thread,) = ThreadStore(tmp_path).list_all("p1")
        assert core.set_title(thread.id, "New") is True
        assert core.set_title(thread.id, "New") is True
        core.update_thread("p1", "k2", status="open")
        core.post("p1", "k2", "direct")
        assert adapter.changes == [("p1", "k1")] + [("p1", "k2")] * 4


def test_on_change_errors_are_logged_and_do_not_abort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    core_ref: list[Core] = []
    adapter = _change_adapter(core_ref, fail=True)
    runtime = MockRuntime()
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat"),
        _chat(tmp_path, adapter, runtime, core_ref) as (core, router),
    ):
        router.on_message("p1", "k1", "hi")
        assert core.on_close("p1", "k1") is True
        assert router.bind_thread("p1", "k2", "ext-2").key == "k2"

        assert len(runtime.calls) == 1
        assert [m.text for m in core.list_messages("p1", "k1")] == ["hi"]
        assert {t.key: t.status for t in core.list_threads("p1")} == {
            "k1": "done",
            "k2": "open",
        }
    assert len(adapter.changes) == 3
    assert caplog.text.count("Adapter on_change failed") == 3


def test_bind_thread_rejects_pending_rebuild_session(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()
    rebuilt_sid = ""
    calls = 0

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        nonlocal calls, rebuilt_sid
        calls += 1
        if calls == 2:
            raise SessionInvalidError("expired")
        if calls == 3:
            rebuilt_sid = sid
            entered.set()
            assert release.wait(timeout=5.0)

    core_ref: list[Core] = []
    adapter = _change_adapter(core_ref)
    with _chat(tmp_path, adapter, MockRuntime(on_turn=on_turn), core_ref) as (
        _,
        router,
    ):
        router.on_message("p1", "k1", "first")
        worker = threading.Thread(
            target=router.on_message, args=("p1", "k1", "second"), daemon=True
        )
        worker.start()
        assert entered.wait(timeout=5.0)
        try:
            with pytest.raises(ValueError, match="session_id already bound"):
                router.bind_thread("p1", "k2", rebuilt_sid)
        finally:
            release.set()
            worker.join(timeout=5.0)


def test_on_message_rejects_session_claimed_during_start(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    claimed_sid = ""
    core_ref: list[Core] = []
    adapter = _change_adapter(core_ref)

    class _SlowStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            nonlocal claimed_sid
            sid = super().start(system_prompt)
            claimed_sid = sid
            started.set()
            assert release.wait(timeout=5.0)
            return sid

    runtime = _SlowStartRuntime()
    errors: list[ValueError] = []

    def run_turn() -> None:
        try:
            router.on_message("p1", "k1", "hi")
        except ValueError as exc:
            errors.append(exc)

    with _chat(tmp_path, adapter, runtime, core_ref) as (_, router):
        worker = threading.Thread(target=run_turn, daemon=True)
        worker.start()
        assert started.wait(timeout=5.0)
        router.bind_thread("p1", "k2", claimed_sid)
        release.set()
        worker.join(timeout=5.0)
        assert len(errors) == 1
        assert isinstance(errors[0], ValueError)
        assert runtime.calls == []
        assert router.session(claimed_sid) is not None


def test_attach_only_runtime_preserves_session_invalid_error(tmp_path: Path) -> None:
    class _AttachOnlyRuntime(MockRuntime):
        can_start = False

        def start(self, system_prompt: str) -> str:
            raise AssertionError("attach-only runtime should not call start")

        def turn(
            self, session_id: str, input_text: str, env: Mapping[str, str]
        ) -> None:
            raise SessionInvalidError(f"missing {session_id}")

    core_ref: list[Core] = []
    with _chat(tmp_path, _change_adapter(core_ref), _AttachOnlyRuntime(), core_ref) as (
        _,
        router,
    ):
        router.bind_thread("p1", "k1", "ext-1")
        with pytest.raises(SessionInvalidError, match="missing ext-1"):
            router.on_message("p1", "k1", "hi")
