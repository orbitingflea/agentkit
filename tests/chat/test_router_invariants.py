"""Regression tests for Router invariants I3 (#327, #329), I4, I11, and I12 read."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat

from agentkit.chat import (
    Channel,
    Core,
    ExternalNotFoundError,
    MockAdapter,
    MockRuntime,
    Router,
    SessionInvalidError,
    Thread,
)
from agentkit.chat._listing import ListStatus
from agentkit.chat._router_automaton import (
    RouterAutomaton,
    Row,
    earlier,
    own_end,
    unread,
)
from agentkit.chat._types import LogEntry, Message, ThreadLog, ThreadPage
from agentkit.chat.testing import RecordingAdapter

_UNGATED_ROUTER_PUBLIC = frozenset(
    {"close", "match_external", "snapshot", "subscribers_of", "subscriptions_for"}
)


def _entry(
    mid: str,
    *,
    role: str = "user",
    text: str = "hi",
    author: str | None = None,
    deleted: bool = False,
) -> LogEntry:
    return LogEntry(
        Message(
            mid,
            "agent" if role == "agent" else "user",
            text,
            "2026-01-01T00:00:00Z",
            author_id=author,
        ),
        deleted=deleted,
    )


def test_i3_pure_thread_log_planners_handle_deleted_anchors_and_own_posts() -> None:
    log = ThreadLog(
        (
            _entry("m-1", text="first"),
            _entry("m-2", text="second"),
            _entry("m-3", role="agent", text="peer", author="peer", deleted=True),
            _entry("m-4", text="fourth"),
            _entry("m-5", role="agent", text="mine", author="s1", deleted=True),
            _entry("m-6", text="sixth"),
        )
    )
    # #329: earlier keeps live messages at or before cursor even across tombstones.
    r_del = Row("t1", "s1", 2, True, "s1", 1)
    assert [m.id for m in earlier(r_del, log)] == ["m-1", "m-2"]
    assert [m.id for m in earlier(Row("t1", "s1", 1, True, "s1", 1), log)] == [
        "m-1",
        "m-2",
    ]

    # #327: own_end walks across deleted posts authored by as_id.
    assert own_end(log, 3, "s1") == 4
    assert own_end(log, 3, "other") == 3

    # unread skips own posts and deleted entries.
    assert [m.id for m in unread(Row("t1", "s1", 2, False, "s1", 1), log)] == [
        "m-4",
        "m-6",
    ]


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
    starts = {"n": 0}

    class _FailFirstStart(MockRuntime):
        def start(self, system_prompt: str) -> str:
            starts["n"] += 1
            if starts["n"] == 1:
                first_start_in.set()
                assert release_first.wait(timeout=3.0)
                raise RuntimeError("transient start fail")
            return super().start(system_prompt)

    def on_retry_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if "queued reply" in prompt:
            retry_turn_in.set()
            assert release_retry.wait(timeout=3.0)

    with Core(data_dir=tmp_path / "retry", adapter=RecordingAdapter()) as core:
        router = Router(
            core,
            runtime=_FailFirstStart(on_retry_turn),
            data_dir=tmp_path / "retry",
        )
        errors: list[Exception] = []

        def open_it() -> None:
            try:
                router.open_thread("p1", "Title", "opener", prompt="go")
            except RuntimeError as exc:
                errors.append(exc)

        opener = threading.Thread(target=open_it)
        opener.start()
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


def test_i4_bindings_enforces_exclusive_ownership_across_all_branches(
    tmp_path: Path,
) -> None:
    auto = RouterAutomaton(
        (
            Row("t1", "s-multi", -1, False, "s-multi", 1),
            Row("t2", "s-multi", -1, False, "s-multi", 2),
        )
    )
    empty = ThreadLog()
    # Idempotent bind_thread on an already-bound thread stays allowed while
    # binding the same session to an unrelated thread is rejected.
    assert auto.bind_thread("t1", "s-multi", empty) is False
    with pytest.raises(ValueError, match="bound or opening"):
        auto.bind_thread("t-other", "s-multi", empty)

    # Active session with no subscription cannot be bound.
    auto.busy.add("s-active")
    with pytest.raises(ValueError, match="bound or opening"):
        auto.bind_thread("t-new", "s-active", empty)

    # Opening reservation blocks binding to a new thread.
    auto.adjust_opening_sub("s-open", 1)
    with pytest.raises(ValueError, match="bound or opening"):
        auto.bind_thread("t-new", "s-open", empty)
    auto.adjust_opening_sub("s-open", -1)

    # End-to-end Router check: active unsubscribed session cannot be bound elsewhere.
    entered, release = threading.Event(), threading.Event()
    holder: list[Router] = []

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        holder[0].unsubscribe(sid, "k1")
        entered.set()
        assert release.wait(timeout=3.0)

    with chat(tmp_path / "e2e", MockAdapter(), MockRuntime(on_turn)) as (_, router):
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


class _FailingExternal:
    prefix = "broken"

    def list_channels(self) -> list[Channel]:
        return [Channel("broken", "Broken")]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        _ = (channel, status, limit)
        raise RuntimeError("backend offline")

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        _ = (ref, channel, limit)
        raise RuntimeError("backend offline")

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        _ = (channel, title, text, request_id)
        raise RuntimeError("backend offline")

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        _ = (ref, channel, text, author, request_id)
        raise RuntimeError("backend offline")


class _HealthyExternal(_FailingExternal):
    prefix = "ok"

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        _ = (channel, limit)
        if ref == "ext-42":
            return "[m-1] user: found on second backend"
        raise ExternalNotFoundError(f"Unknown thread: {ref!r}")


def test_i12_read_fallback_isolates_failing_external_backend(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    externals = (_FailingExternal(), _HealthyExternal())
    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat._commands"),
        chat(tmp_path, MockAdapter(), MockRuntime(), externals=externals) as (
            _,
            router,
        ),
    ):
        result = router.dispatch_command(None, "read", {"thread": "ext-42"})
        assert result == {"text": "[m-1] user: found on second backend"}
        assert "failed during read fallback" in caplog.text

        with pytest.raises(RuntimeError, match="backend offline"):
            router.dispatch_command(
                None, "read", {"channel": "broken", "thread": "ext-42"}
            )
