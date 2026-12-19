"""Behavior tests for automatic `PostConflict` rejection and busy-time buffering."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, is_msg_id, last_prompt_id
from support.cli import run_cli, run_t3_cli

from agentkit.chat import Core, MockAdapter, MockRuntime, PostConflict, Router
from agentkit.chat.t3code import T3Bridge
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def sock() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="acbuf-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


def _tid(core: Core, key: str) -> str:
    thread = core.find_thread_by_key("p1", key)
    assert thread is not None
    return thread.id


def _cursor(router: Router, core: Core, key: str, sid: str) -> str | None:
    matches = [
        sub for sub in router.subscribers_of(_tid(core, key)) if sub.session_id == sid
    ]
    assert len(matches) == 1
    return matches[0].cursor_msg_id


def _start(fn: Callable[..., object], *args: object, **kw: object) -> threading.Thread:
    worker = threading.Thread(target=fn, args=args, kwargs=kw)
    worker.start()
    return worker


def _join(worker: threading.Thread) -> None:
    worker.join(5)
    assert not worker.is_alive()


def test_busy_turn_buffers_coalesces_and_flushes_on_idle(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()
    active, overlaps = set[str](), list[str]()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid in active:
            overlaps.append(sid)
        active.add(sid)
        try:
            if prompt.endswith("first"):
                entered.set()
                assert release.wait(5)
        finally:
            active.discard(sid)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        worker = _start(router.on_message, "p1", "k1", "first")
        assert entered.wait(5)
        router.on_message("p1", "k1", "second")
        router.on_message("p1", "k1", "third")
        msgs = core.list_messages("p1", "k1")
        assert [m.text for m in msgs] == ["first", "second", "third"]
        assert len(runtime.calls) == 1
        release.set()
        _join(worker)
        assert overlaps == []
        assert [c[:2] for c in runtime.calls] == [
            ("sess-1", f"[{msgs[0].id}] first"),
            ("sess-1", f"[{msgs[1].id}] second\n\n[{msgs[2].id}] third"),
        ]
        assert _cursor(router, core, "k1", "sess-1") == msgs[2].id


def test_coalescing_preserves_is_first_on_prebound_thread(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "ext" and prompt.endswith("busy"):
            entered.set()
            assert release.wait(5)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k-other", "seed", title="Other")
        router.on_message("p1", "k-busy", "init")
        router.bind_thread("p1", "k-new", "ext")
        router.subscribe("ext", "k-busy")
        worker = _start(router.on_message, "p1", "k-busy", "busy")
        assert entered.wait(5)
        router.on_message("p1", "k-new", "m1")
        router.on_message("p1", "k-new", "m2")
        release.set()
        _join(worker)
        k_new = [
            p
            for sid, p, _ in runtime.calls
            if sid == "ext" and _tid(core, "k-new") in p
        ]
        k_new_msgs = core.list_messages("p1", "k-new")
        assert len(k_new) == 1
        assert "Other open threads in this project:" in k_new[0]
        assert f"[{k_new_msgs[0].id}] m1\n\n[{k_new_msgs[1].id}] m2" in k_new[0]


def test_mid_turn_post_conflict_and_retry_with_new_after_prevents_duplicate_wake(
    tmp_path: Path,
) -> None:
    entered, arrived = threading.Event(), threading.Event()
    conflicts: list[PostConflict] = []
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if not prompt.endswith("hello"):
            return
        m1_id = last_prompt_id(prompt)
        entered.set()
        assert arrived.wait(5)
        session = holder[0].session(sid)
        assert session is not None
        with pytest.raises(PostConflict) as exc:
            session.post("stale reply", after=m1_id)
        conflicts.append(exc.value)
        m2_id = exc.value.unread[-1].id
        m3_id = session.post("revised reply", after=m2_id)
        assert is_msg_id(m3_id, 3)

    adapter, runtime = MockAdapter(), MockRuntime(on_turn)
    with chat(tmp_path, adapter, runtime) as (core, router):
        holder.append(router)
        worker = _start(router.on_message, "p1", "k1", "hello")
        assert entered.wait(5)
        router.on_message("p1", "k1", "actually wait")
        arrived.set()
        _join(worker)
        msgs = core.list_messages("p1", "k1")
        assert [m.text for m in conflicts[0].unread] == ["actually wait"]
        assert str(conflicts[0]) == (
            "post rejected: 1 newer message arrived; "
            "your draft is now stale and must NOT be re-sent unchanged.\n"
            f"[{msgs[1].id}] user: actually wait\n"
            "Read the new message above and compose a fresh reply addressing it, "
            "or skip posting if no longer needed. "
            f"Pass --after {msgs[1].id} when posting."
        )
        assert [m.text for m in adapter.messages] == ["revised reply"]
        assert (
            len(runtime.calls) == 1
            and _cursor(router, core, "k1", "sess-1") == msgs[2].id
        )


def test_message_after_post_flushes_without_redelivering(tmp_path: Path) -> None:
    posted, arrived = threading.Event(), threading.Event()
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if not prompt.endswith("first"):
            return
        session = holder[0].session(sid)
        assert session is not None
        m2_id = session.post("answer", after=last_prompt_id(prompt))
        assert is_msg_id(m2_id, 2)
        posted.set()
        assert arrived.wait(5)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        worker = _start(router.on_message, "p1", "k1", "first")
        assert posted.wait(5)
        router.on_message("p1", "k1", "follow up")
        arrived.set()
        _join(worker)
        msgs = core.list_messages("p1", "k1")
        assert [c[:2] for c in runtime.calls] == [
            ("sess-1", f"[{msgs[0].id}] first"),
            ("sess-1", f"[{msgs[2].id}] follow up"),
        ]
        assert _cursor(router, core, "k1", "sess-1") == msgs[2].id


def test_multi_subscriber_idle_wakes_while_busy_buffers_and_conflicts_on_peer(
    tmp_path: Path,
) -> None:
    entered, release = threading.Event(), threading.Event()
    conflicts: list[PostConflict] = []
    holder: list[Router] = []
    k1_m1: list[str] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        session = holder[0].session(sid)
        assert session is not None
        if sid == "ext" and prompt.endswith("question"):
            session.post("ext says", after=last_prompt_id(prompt))
        elif sid == "sess-1" and prompt.endswith("hold"):
            entered.set()
            assert release.wait(5)
            with pytest.raises(PostConflict) as exc:
                session.post("blind", after=k1_m1[0], thread="k1")
            conflicts.append(exc.value)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        router.on_message("p1", "k1", "hi")
        k1_m1.append(core.list_messages("p1", "k1")[0].id)
        router.on_message("p1", "k2", "init")
        router.unsubscribe("sess-2", "k2")
        router.subscribe("sess-1", "k2")
        router.subscribe("ext", "k1")

        worker = _start(router.on_message, "p1", "k2", "hold")
        assert entered.wait(5)
        router.on_message("p1", "k1", "question")
        msgs = core.list_messages("p1", "k1")
        assert any(
            sid == "ext" and p == f"[{msgs[1].id}] question"
            for sid, p, _ in runtime.calls
        )
        release.set()
        _join(worker)
        assert [(m.id, m.text) for m in conflicts[0].unread] == [
            (msgs[1].id, "question"),
            (msgs[2].id, "ext says"),
        ]
        # PostConflict does not advance cursor, so buffered k1 wake still delivers.
        k1_id = _tid(core, "k1")
        assert any(sid == "sess-1" and k1_id in p for sid, p, _ in runtime.calls[2:])


def test_multi_thread_fifo_flush_and_unsubscribe_drops_pending(tmp_path: Path) -> None:
    entered, queued = threading.Event(), threading.Event()
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("start"):
            m_start = last_prompt_id(prompt)
            entered.set()
            assert queued.wait(5)
            session = holder[0].session(sid)
            assert session is not None and holder[0].unsubscribe(sid, "k4")
            with pytest.raises(PostConflict) as exc:
                session.post("stale", after=m_start, thread="k1")
            session.post("fresh", after=exc.value.unread[-1].id, thread="k1")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        router.on_message("p1", "k1", "a")
        for key in ("k2", "k3", "k4"):
            core.ensure_thread("p1", key)
            router.subscribe("sess-1", key)

        worker = _start(router.on_message, "p1", "k1", "start")
        assert entered.wait(5)
        for key, text in (
            ("k2", "two"),
            ("k3", "three"),
            ("k4", "dropped"),
            ("k1", "interrupted"),
        ):
            router.on_message("p1", key, text)
        queued.set()
        _join(worker)

        drained = [p for sid, p, _ in runtime.calls[2:] if sid == "sess-1"]
        assert len(drained) == 2
        assert drained[0].startswith(f"[thread {_tid(core, 'k2')}]") and drained[
            0
        ].endswith("two")
        assert drained[1].startswith(f"[thread {_tid(core, 'k3')}]") and drained[
            1
        ].endswith("three")


def test_empty_thread_catches_first_message_on_post(tmp_path: Path) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.bind_thread("p1", "k1", "ext")
        _, m1, _, _ = core.receive("p1", "k1", "human first")
        session = router.session("ext")
        assert session is not None
        with pytest.raises(PostConflict) as exc:
            session.post("proactive", after="none")
        assert [m.id for m in exc.value.unread] == [m1.id] and adapter.messages == []
        m2_id = session.post("saw m-1", after=m1.id)
        assert is_msg_id(m2_id, 2)


def test_cli_and_t3_bridge_post_conflict_format_files_and_after_flag(
    tmp_path: Path, sock: Path
) -> None:
    attachment = tmp_path / "note.txt"
    attachment.write_text("payload")
    adapter = RecordingAdapter()
    entered, arrived = threading.Event(), threading.Event()
    results: list[Any] = []

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if not prompt.endswith("start"):
            return
        m1_id = last_prompt_id(prompt)
        entered.set()
        assert arrived.wait(5)
        rej = run_cli(
            ["post", "--after", m1_id, "--file", str(attachment), "stale"], env
        )
        results.append(rej)
        results.append(run_cli(["post", "--expected-last-msg-id", m1_id, "nope"], env))
        latest_id = last_prompt_id(rej.stderr)
        results.append(run_cli(["post", "--after", latest_id, "revised"], env))

    with (
        chat(tmp_path / "data", adapter, MockRuntime(on_turn)) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        worker = _start(router.on_message, "p1", "k1", "start", ext_id="u1")
        assert entered.wait(5)
        router.on_message("p1", "k1", "line 1\nline 2", reply_to_ext_id="u1")
        core.post("p1", "k1", "", files=[str(attachment)], author_id="peer")
        adapter.files.clear()
        adapter.messages.clear()

        fds_before = len(os.listdir("/proc/self/fd"))
        arrived.set()
        _join(worker)
        msgs = core.list_messages("p1", "k1")
        m1_id, m2_id, m3_id, m4_id = [m.id for m in msgs]
        rejected, bad_flag, ok = results
        assert (rejected.returncode, rejected.stdout) == (1, "")
        assert rejected.stderr == (
            "agentkit chat: post rejected: 2 newer messages arrived; "
            "your draft is now stale and must NOT be re-sent unchanged.\n"
            f"[{m2_id} -> {m1_id}] user: line 1\n  line 2\n"
            f"[{m3_id}] agent: [attachment] note.txt\n"
            "Read the new messages above and compose a fresh reply addressing them, "
            "or skip posting if no longer needed. "
            f"Pass --after {m3_id} when posting.\n"
        )
        assert bad_flag.returncode == 2 and (ok.returncode, ok.stdout) == (
            0,
            f"{m4_id}\n",
        )
        assert adapter.files == [()] and attachment.read_text() == "payload"

        router.ingest_message("p1", "k1", "human via bridge")
        m5_id = core.list_messages("p1", "k1")[-1].id
        t3_rej = run_t3_cli(
            [
                "--socket",
                str(sock),
                "post",
                "--after",
                m4_id,
                "--file",
                str(attachment),
                "stale",
            ],
            thread_id="sess-1",
        )
        t3_bad = run_t3_cli(
            ["--socket", str(sock), "post", "--expected-last-msg-id", m4_id, "x"],
            thread_id="sess-1",
        )
        assert (t3_rej.returncode, t3_rej.stdout) == (1, "")
        assert t3_rej.stderr == (
            "agentkit chat t3: post rejected: 1 newer message arrived; "
            "your draft is now stale and must NOT be re-sent unchanged.\n"
            f"[{m5_id}] user: human via bridge\n"
            "Read the new message above and compose a fresh reply addressing it, "
            "or skip posting if no longer needed. "
            f"Pass --after {m5_id} when posting.\n"
        )
        assert (
            t3_bad.returncode == 2
            and adapter.files == [()]
            and attachment.read_text() == "payload"
        )
        assert len(os.listdir("/proc/self/fd")) <= fds_before + 2


def test_router_close_waits_for_active_turn_and_drops_queued_wakes(
    tmp_path: Path,
) -> None:
    turn_hit, release_turn, turn_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("first"):
            turn_hit.set()
            assert release_turn.wait(5)
            turn_done.set()

    runtime = MockRuntime(on_turn)
    with Core(data_dir=tmp_path / "run", adapter=MockAdapter()) as core:
        router = Router(core, runtime=runtime, data_dir=tmp_path / "run")
        worker = _start(router.on_message, "p1", "k1", "first")
        assert turn_hit.wait(5)
        router.on_message("p1", "k1", "queued-dropped-on-close")
        closed = threading.Event()
        closer = _start(lambda: (router.close(), closed.set()))
        assert not closed.wait(0.1)
        release_turn.set()
        _join(worker)
        _join(closer)
        assert closed.is_set() and turn_done.is_set()
        assert not router.snapshot().active_sessions
        # Queued wake was cleared on close and never started a second turn.
        assert len(runtime.calls) == 1
