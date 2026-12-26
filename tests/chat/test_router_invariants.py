"""Regression tests for Router invariants I3 (#327, #329), I4, I11, and I12 read."""

from __future__ import annotations

import errno
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
from support.chat import PausedStart, RecordingAdapter, catch, chat, start_thread
from support.external import FakeExternal

from agentkit import _slots
from agentkit.chat import (
    Channel,
    Core,
    MockAdapter,
    MockRuntime,
    Router,
    SessionInvalidError,
)
from agentkit.chat._attachments import Attachment
from agentkit.chat._router_store import AmbiguousSaveError, RouterStore

_UNGATED_ROUTER_PUBLIC = frozenset(
    {"close", "match_external", "snapshot", "subscribers_of", "subscriptions_for"}
)


def test_i3_issue_329_cold_rebuild_preserves_tail_when_rebuild_from_deleted(
    tmp_path: Path,
) -> None:
    core_ref: list[Core] = []
    deleted_anchor: list[str] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and "peer note" in prompt:
            # Delete rebuild_from (the peer agent message) before cold rebuild runs.
            core_ref[0].delete("p1", "k1", deleted_anchor[0])
            raise SessionInvalidError("expired")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, RecordingAdapter(), runtime) as (core, router):
        core_ref.append(core)
        router.on_message("p1", "k1", "earlier history one")
        router.on_message("p1", "k1", "earlier history two")
        peer_id = core.post("p1", "k1", "peer note", author_id="peer")
        deleted_anchor.append(peer_id)
        router.on_message("p1", "k1", "trigger rebuild")

        rebuild_calls = [p for sid, p, _ in runtime.calls if sid == "sess-2"]
        assert len(rebuild_calls) == 1
        assert "earlier history one" in rebuild_calls[0]
        assert "earlier history two" in rebuild_calls[0]


def test_i3_issue_327_cold_rebuild_advances_cursor_past_deleted_own_post(
    tmp_path: Path,
) -> None:
    holder: list[Router] = []
    core_ref: list[Core] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("expire"):
            raise SessionInvalidError("expired")
        if sid == "sess-3" and "expire" in prompt:
            _, mid_msg, _, _ = core_ref[0].receive("p1", "k2", "mid-turn human")
            session = holder[0].session("sess-3")
            assert session is not None
            own_id = session.post("temp reply", after=mid_msg.id, thread="k2")
            session.delete(own_id, thread="k2")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, RecordingAdapter(), runtime) as (core, router):
        holder.append(router)
        core_ref.append(core)
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "initial k2")
        router.unsubscribe("sess-2", "k2")
        router.subscribe("sess-1", "k2")

        router.on_message("p1", "k1", "expire")
        # Next message on k2 must NOT redeliver "mid-turn human" as unread
        # (it appears only in prior history because k2 is fresh after rebuild).
        router.on_message("p1", "k2", "follow up")
        follow_id = core.list_messages("p1", "k2")[-1].id
        k2_prompts = [
            p for sid, p, _ in runtime.calls if sid == "sess-3" and "follow up" in p
        ]
        assert len(k2_prompts) == 1
        assert k2_prompts[0].split("\n\n")[-1] == f"[{follow_id}] follow up"


def test_i4_every_public_router_action_method_is_marked_gated_and_rejects_after_close(
    tmp_path: Path,
) -> None:
    ungated: list[str] = []
    for name in dir(Router):
        if name.startswith("_") or name in _UNGATED_ROUTER_PUBLIC:
            continue
        attr = getattr(Router, name)
        if isinstance(attr, property) or not callable(attr):
            continue
        if getattr(attr, "__gated__", False) is not True:
            ungated.append(name)
    assert ungated == []

    adapter = RecordingAdapter(channels=(Channel("p1", "Main"),))
    runtime = MockRuntime()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        router = Router(core, runtime=runtime, data_dir=tmp_path)
        ingested = router.ingest_message("p1", "k1", "seed")
        router.dispatch_ingested(ingested)
        before_calls = len(runtime.calls)
        before_notices = len(adapter.notices)
        router.close()

        calls: list[Callable[[], Any]] = [
            lambda: router.session("sess-1"),
            lambda: router.subscribe("sess-1", "k1"),
            lambda: router.unsubscribe("sess-1", "k1"),
            lambda: router.notify_session("sess-1", "late"),
            lambda: router.set_session_busy("sess-1", True),
            lambda: router.reconcile_stale_typing(),
            lambda: router.ingest_message("p1", "k1", "late"),
            lambda: router.wake(ingested.thread.id),
            lambda: router.dispatch_ingested(ingested),
            lambda: router.on_message("p1", "k1", "late"),
            lambda: router.post_for(
                "p1", ingested.thread.id, "sess-1", "late", after="none"
            ),
            lambda: router.open_thread("p1", "Late", "body"),
            lambda: router.bind_thread("p1", "k2", "s2"),
            lambda: router.dispatch_command("sess-1", "list", {}),
            lambda: router.dispatch_command(
                "sess-1", "open-thread", {"title": "T", "text": "x"}
            ),
        ]
        for call in calls:
            with pytest.raises(RuntimeError, match="Router is closed"):
                call()
        assert len(runtime.calls) == before_calls
        assert len(adapter.notices) == before_notices


def test_i4_router_close_waits_for_in_flight_notify_and_spawn_retry(
    tmp_path: Path,
) -> None:
    # 1. notify_session holds Router.close().
    in_notify, release_notify = threading.Event(), threading.Event()

    def slow_notify(_project: str, _key: str, _text: str) -> None:
        in_notify.set()
        assert release_notify.wait(timeout=3.0)

    with Core(
        data_dir=tmp_path / "notify", adapter=RecordingAdapter(on_notify=slow_notify)
    ) as core:
        router = Router(core, runtime=MockRuntime(), data_dir=tmp_path / "notify")
        router.on_message("p1", "k1", "hi")
        worker = threading.Thread(
            target=router.notify_session, args=("sess-1", "heads up")
        )
        worker.start()
        assert in_notify.wait(timeout=3.0)

        close_done = threading.Event()
        closer = threading.Thread(target=lambda: (router.close(), close_done.set()))
        closer.start()
        assert not close_done.wait(timeout=0.08)

        release_notify.set()
        worker.join(timeout=3.0)
        closer.join(timeout=3.0)
        assert close_done.is_set()

    # 2. _start_opened spawn-failure retry runs inside caller's gate.
    first_start_in, release_first = threading.Event(), threading.Event()
    retry_turn_in, release_retry = threading.Event(), threading.Event()

    def fail_first() -> None:
        raise RuntimeError("transient start fail")

    def on_retry_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if "queued reply" in prompt:
            retry_turn_in.set()
            assert release_retry.wait(timeout=3.0)

    with Core(data_dir=tmp_path / "retry", adapter=RecordingAdapter()) as core:
        router = Router(
            core,
            runtime=PausedStart(
                first_start_in,
                release_first,
                on_turn=on_retry_turn,
                once=True,
                on_release=fail_first,
            ),
            data_dir=tmp_path / "retry",
        )
        errors: list[Exception] = []
        opener = start_thread(
            catch,
            errors,
            RuntimeError,
            router.open_thread,
            "p1",
            "Title",
            "opener",
            prompt="go",
        )
        assert first_start_in.wait(timeout=3.0)
        router.on_message("p1", "t-1", "queued reply")
        release_first.set()
        assert retry_turn_in.wait(timeout=3.0)

        close_done = threading.Event()
        closer = threading.Thread(target=lambda: (router.close(), close_done.set()))
        closer.start()
        assert not close_done.wait(timeout=0.08)

        release_retry.set()
        opener.join(timeout=3.0)
        closer.join(timeout=3.0)
        assert close_done.is_set()
        assert len(errors) == 1


def test_i4_session_at_work_cannot_be_bound_elsewhere(
    tmp_path: Path,
) -> None:
    # A session at work cannot be bound, even if it follows no thread any more.
    entered, release = threading.Event(), threading.Event()
    holder: list[Router] = []

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        holder[0].unsubscribe(sid, "k1")
        entered.set()
        assert release.wait(timeout=3.0)

    with chat(tmp_path, MockAdapter(), MockRuntime(on_turn)) as (_, router):
        holder.append(router)
        worker = threading.Thread(target=router.on_message, args=("p1", "k1", "hi"))
        worker.start()
        assert entered.wait(timeout=3.0)
        try:
            with pytest.raises(ValueError, match="session_id already bound"):
                router.bind_thread("p1", "k2", "sess-1")
        finally:
            release.set()
            worker.join(timeout=3.0)


def test_i11_router_maps_stay_bounded_and_prune_when_idle(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path / "router", adapter, MockRuntime()) as (core, router):
        for idx in range(40):
            key = f"k-{idx}"
            router.on_message("p1", key, f"msg {idx}")
            sid = f"sess-{idx + 1}"
            router.set_session_busy(sid, True)
            router.set_session_busy(sid, False)
        snap = router.snapshot()
        assert core.io_lock_count == 0
        assert snap.active_sessions == frozenset()
        assert snap.spawning_threads == frozenset()
        assert snap.emitted_busy_threads == frozenset()
        assert snap.typing_in_flight_threads == frozenset()


def test_i12_read_fallback_isolates_failing_external_backend(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    externals = (
        FakeExternal("broken", "Broken", fail="backend offline"),
        FakeExternal("ok", "OK", texts={"ext-42": "[m-1] user: found"}),
    )
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat._commands"),
        chat(tmp_path, MockAdapter(), MockRuntime(), externals=externals) as (
            _,
            router,
        ),
    ):
        result = router.dispatch_command(None, "read", {"thread": "ext-42"})
        assert result == {"text": "[m-1] user: found"}
        assert "failed during read fallback" in caplog.text

        with pytest.raises(RuntimeError, match="backend offline"):
            router.dispatch_command(
                None, "read", {"channel": "broken", "thread": "ext-42"}
            )


def test_post_replace_fsync_dir_failure_fails_closed_without_diverging_from_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fsync_dir = _slots.fsync_dir

    # 1. Direct router action (`subscribe`) fails closed when fsync_dir fails after os.replace.
    d1 = tmp_path / "subscribe"
    fail_router_fsync = {"on": False}

    def flaky_fsync_dir(path: str | Path) -> None:
        if fail_router_fsync["on"] and Path(path) == d1 / "router":
            raise OSError(errno.EIO, "dir fsync failed")
        real_fsync_dir(path)

    monkeypatch.setattr(_slots, "fsync_dir", flaky_fsync_dir)
    with chat(d1, RecordingAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "seed")
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        fail_router_fsync["on"] = True
        with pytest.raises(AmbiguousSaveError, match="dir fsync failed"):
            router.subscribe("sess-2", thread.id)
        rows, _ = RouterStore(d1).load_v2()
        assert {row.session_id for row in rows} == {"sess-1", "sess-2"}
        assert router.snapshot().closed
        with pytest.raises(RuntimeError, match="has stopped"):
            router.subscribers_of(thread.id)

    # Restarting loads the already-replaced rows cleanly.
    fail_router_fsync["on"] = False
    with chat(d1, RecordingAdapter(), MockRuntime()) as (core, router):
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        assert {sub.session_id for sub in router.subscribers_of(thread.id)} == {
            "sess-1",
            "sess-2",
        }

    # 2. Drain-path save (`finish`) propagates AmbiguousSaveError (not masked by RuntimeError).
    d2 = tmp_path / "finish"
    fail_d2 = {"on": False}

    def flaky_fsync_d2(path: str | Path) -> None:
        if fail_d2["on"] and Path(path) == d2 / "router":
            raise OSError(errno.EIO, "finish dir fsync failed")
        real_fsync_dir(path)

    monkeypatch.setattr(_slots, "fsync_dir", flaky_fsync_d2)
    with chat(d2, RecordingAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "seed")
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        fail_d2["on"] = True
        with pytest.raises(AmbiguousSaveError, match="finish dir fsync failed"):
            router.on_message("p1", "k1", "second")
        rows, _ = RouterStore(d2).load_v2()
        assert [row.cur for row in rows if row.session_id == "sess-1"] == [1]
        assert router.snapshot().closed
        with pytest.raises(RuntimeError, match="has stopped"):
            router.subscribers_of(thread.id)

    # 3. Ambiguous `claim` save does not discard the session already written to disk.
    d3 = tmp_path / "claim"
    discarded: list[str] = []

    class _DiscardTrackingRuntime(MockRuntime):
        def discard(self, session_id: str) -> None:
            discarded.append(session_id)

    monkeypatch.setattr(_slots, "fsync_dir", real_fsync_dir)
    with chat(d3, RecordingAdapter(), _DiscardTrackingRuntime()) as (_core, router):
        ing = router.ingest_message("p1", "k1", "first")
        calls = {"n": 0}

        def fail_second_fsync(path: str | Path) -> None:
            if Path(path) == d3 / "router":
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError(errno.EIO, "claim dir fsync failed")
            real_fsync_dir(path)

        monkeypatch.setattr(_slots, "fsync_dir", fail_second_fsync)
        with pytest.raises(AmbiguousSaveError, match="claim dir fsync failed"):
            router.dispatch_ingested(ing)
        assert discarded == []
        rows, _ = RouterStore(d3).load_v2()
        assert {row.session_id for row in rows} == {"sess-1"}


def test_concurrent_external_post_during_sync_open_files_does_not_skip_undelivered_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _SyncFileRuntime(MockRuntime):
        max_file_bytes = 32

        def __init__(self) -> None:
            super().__init__()
            self.received: list[list[tuple[str, bytes]]] = []

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            self.received.append([(name, fp.read()) for name, fp in files])
            super().turn(session_id, input_text, env)

    file_path = tmp_path / "a.txt"
    file_path.write_bytes(b"payload")
    runtime = _SyncFileRuntime()
    in_open, release_open = threading.Event(), threading.Event()
    post_done = threading.Event()
    wake_errors: list[Exception] = []
    post_results: list[str] = []

    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "seed")
        ing = router.ingest_message("p1", "k1", "look", files=[str(file_path)])
        real_open_files = core.open_files

        def failing_open_files(
            project: str, tid: str, msg: Any, stack: ExitStack
        ) -> list[Attachment]:
            if msg.id == ing.message.id:
                in_open.set()
                assert release_open.wait(timeout=3.0)
                raise OSError("attachment read failed")
            return real_open_files(project, tid, msg, stack)

        with monkeypatch.context() as patch:
            patch.setattr(core, "open_files", failing_open_files)
            waker = start_thread(
                catch,
                wake_errors,
                OSError,
                router.wake,
                ing.thread.id,
                sync=True,
            )
            assert in_open.wait(timeout=3.0)

            def do_external_post() -> None:
                mid = router.post_for(
                    "p1",
                    ing.thread.id,
                    "sess-1",
                    "external reply",
                    after=ing.message.id,
                )
                post_results.append(mid)
                post_done.set()

            poster = start_thread(do_external_post)
            assert not post_done.wait(timeout=0.08)
            release_open.set()
            waker.join(timeout=3.0)
            poster.join(timeout=3.0)

        assert len(wake_errors) == 1 and "attachment read failed" in str(wake_errors[0])
        assert len(post_results) == 1
        assert runtime.received == [[]]

        # Once the file is readable again, the next wake must still deliver `a.txt`.
        router.on_message("p1", "k1", "next")

    assert runtime.received == [[], [("a.txt", b"payload")]]
    assert "look" in runtime.calls[-1][1]
