"""Tests for `Router` cold rebuild races, error isolation, and cursor preservation."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id, last_prompt_id, wait_until

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    SessionInvalidError,
    Subscription,
)
from agentkit.chat.testing import RecordingAdapter

# `sess-1` expires on "expire"; its rebuild starts `sess-3`.
_OLD, _NEW = "sess-1", "sess-3"


def _tid(core: Core, key: str) -> str:
    thread = core.find_thread_by_key("p1", key)
    assert thread is not None
    return thread.id


def _sub(router: Router, core: Core, key: str, sid: str) -> Subscription:
    matches = [
        sub for sub in router.subscribers_of(_tid(core, key)) if sub.session_id == sid
    ]
    assert len(matches) == 1
    return matches[0]


def _subscribe_old_to_two_threads(router: Router) -> None:
    router.on_message("p1", "k1", "hi")
    router.on_message("p1", "k2", "other")
    router.unsubscribe("sess-2", "k2")
    router.subscribe(_OLD, "k2")


def _in_thread(target: Callable[..., object], *args: object) -> threading.Thread:
    worker = threading.Thread(target=target, args=args)
    worker.start()
    return worker


def _join(worker: threading.Thread, timeout: float = 10.0) -> None:
    worker.join(timeout)
    assert not worker.is_alive()


def test_wake_queued_on_replaced_session_reaches_new_session(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == _NEW and "expire" in prompt:
            entered.set()
            assert release.wait(10)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        _subscribe_old_to_two_threads(router)
        b = _tid(core, "k2")
        rebuild = _in_thread(router.on_message, "p1", "k1", "expire")
        assert entered.wait(10)
        # B's message arrives while _NEW is draining k1; drain picks up k2 next.
        router.on_message("p1", "k2", "late")
        assert _NEW in router.snapshot().active_sessions
        assert any(s.thread_id == b for s in router.subscriptions_for(_NEW))
        release.set()
        _join(rebuild)
        assert any(sid == _NEW and "late" in text for sid, text, _ in runtime.calls)
        sub = _sub(router, core, "k2", _NEW)
        assert sub.cursor_msg_id == core.list_messages("p1", "k2")[-1].id
        assert sub.cursor_msg_id is not None and is_msg_id(sub.cursor_msg_id, 2)


def test_turn_on_new_session_waits_for_its_rebuild_turn(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()
    running: set[str] = set()
    overlaps: list[str] = []
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid in running:
            overlaps.append(sid)
        running.add(sid)
        try:
            if sid == _NEW and "expire" in prompt:
                holder[0].subscribe(_NEW, "k2")
                entered.set()
                assert release.wait(10)
        finally:
            running.discard(sid)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "other")
        rebuild = _in_thread(router.on_message, "p1", "k1", "expire")
        assert entered.wait(10)
        human = _in_thread(router.on_message, "p1", "k2", "human")
        _join(human, timeout=5.0)
        # The message logs at once, while `_NEW`'s turn for B waits on the rebuild turn.
        assert [m.text for m in core.list_messages("p1", "k2")] == ["other", "human"]
        assert len([call for call in runtime.calls if call[0] == _NEW]) == 1
        release.set()
        _join(rebuild)
        assert overlaps == []
        new_turns = [text for sid, text, _ in runtime.calls if sid == _NEW]
        assert len(new_turns) == 2 and new_turns[1].endswith("human")
        assert {s.thread_id for s in router.subscriptions_for(_NEW)} == {
            _tid(core, "k1"),
            _tid(core, "k2"),
        }


def test_unsubscribe_during_rebuild_drops_inherited_thread(tmp_path: Path) -> None:
    holder: list[Router] = []
    removed: list[bool] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == _NEW and "expire" in prompt:
            removed.append(holder[0].unsubscribe(_NEW, "k2"))

    with chat(tmp_path, MockAdapter(), MockRuntime(on_turn)) as (core, router):
        holder.append(router)
        _subscribe_old_to_two_threads(router)
        router.on_message("p1", "k1", "expire")
        assert removed == [True]
        assert [s.thread_id for s in router.subscriptions_for(_NEW)] == [
            _tid(core, "k1")
        ]
        assert router.subscriptions_for(_OLD) == []


def test_resubscribed_replaced_session_gets_its_own_wakes(tmp_path: Path) -> None:
    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "other")
        router.on_message("p1", "k1", "expire")
        router.subscribe(_OLD, "k2")
        router.on_message("p1", "k2", "again")
        again_id = core.list_messages("p1", "k2")[-1].id
        assert (_OLD, f"[{again_id}] again") in [call[:2] for call in runtime.calls]
        assert [s.thread_id for s in router.subscriptions_for(_OLD)] == [
            _tid(core, "k2")
        ]


def test_cold_rebuild_validates_posts_and_resolves_replaced_claim(
    tmp_path: Path,
) -> None:
    entered, release = threading.Event(), threading.Event()
    ext_in, ext_release = threading.Event(), threading.Event()
    hold_in, hold_release = threading.Event(), threading.Event()
    holder: list[Router] = []
    conflicts: list[PostConflict] = []
    k2_m1: list[str] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == _NEW and "expire" in prompt:
            k1_expire = last_prompt_id(prompt)
            entered.set()
            assert release.wait(5)
            session = holder[0].session(_NEW)
            assert session is not None
            with pytest.raises(PostConflict) as exc:
                session.post("stale k2", after=k2_m1[0], thread="k2")
            conflicts.append(exc.value)
            assert is_msg_id(
                session.post("ok k2", after=exc.value.unread[-1].id, thread="k2"), 3
            )
            assert is_msg_id(session.post("ok k1", after=k1_expire, thread="k1"), 3)
        elif sid == "ext" and prompt.endswith("late"):
            ext_in.set()
            assert ext_release.wait(5)
        elif sid == _NEW and prompt.endswith("hold"):
            hold_in.set()
            assert hold_release.wait(5)

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        holder.append(router)
        _subscribe_old_to_two_threads(router)
        k2_m1.append(core.list_messages("p1", "k2")[0].id)
        # Subscribe `ext` on k3 with _OLD so fan-out holds a stale `_OLD` claim across rebuild.
        core.ensure_thread("p1", "k3")
        router.subscribe("ext", "k3")
        router.subscribe(_OLD, "k3")

        stale_fanout = _in_thread(router.on_message, "p1", "k3", "late")
        assert ext_in.wait(5)
        wait_until(lambda: _OLD not in router.snapshot().active_sessions)

        rebuild = _in_thread(router.on_message, "p1", "k1", "expire")
        assert entered.wait(5)
        router.on_message("p1", "k2", "mid-rebuild")
        release.set()
        _join(rebuild, timeout=5.0)
        wait_until(lambda: _NEW not in router.snapshot().active_sessions)

        k1_msgs = core.list_messages("p1", "k1")
        k2_msgs = core.list_messages("p1", "k2")
        assert [m.text for m in conflicts[0].unread] == ["mid-rebuild"]
        assert _sub(router, core, "k1", _NEW).cursor_msg_id == k1_msgs[-1].id
        assert _sub(router, core, "k2", _NEW).cursor_msg_id == k2_msgs[-1].id

        # While _NEW is busy on k1, a new k3 message arrives and _NEW drains it next.
        hold_w = _in_thread(router.on_message, "p1", "k1", "hold")
        assert hold_in.wait(5)
        ext_release.set()
        _join(stale_fanout, timeout=5.0)
        router.on_message("p1", "k3", "after-rebuild")
        assert _NEW in router.snapshot().active_sessions
        hold_release.set()
        _join(hold_w, timeout=5.0)
        assert any(
            sid == _NEW and "after-rebuild" in text for sid, text, _ in runtime.calls
        )
        assert any("late" in text for _, text, _ in runtime.calls)


def test_cold_rebuild_isolates_corrupt_inherited_thread_and_cleans_up_pre_commit_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Issue #194: corrupt log in an unrelated inherited thread does not fail rebuild.
    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")

    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat._router_engine"),
        chat(tmp_path / "ok", MockAdapter(), MockRuntime(on_turn)) as (core, router),
    ):
        _subscribe_old_to_two_threads(router)
        k2_log = tmp_path / "ok" / "p1" / "threads" / f"{_tid(core, 'k2')}.jsonl"
        k2_log.write_text("not-valid-json\n", encoding="utf-8")

        router.on_message("p1", "k1", "expire")
        k1_msgs = core.list_messages("p1", "k1")
        k1_sub = _sub(router, core, "k1", _NEW)
        assert (k1_sub.thread_id, k1_sub.session_id, k1_sub.cursor_msg_id) == (
            _tid(core, "k1"),
            _NEW,
            k1_msgs[-1].id,
        )
        assert k1_sub.sub_gen >= 1
        assert "Skipping unreadable log" in caplog.text

    # Spec A I-A5: replacement commits before turn; failed turn releases active cleanly.
    adapter = RecordingAdapter()
    holder: list[Router] = []

    def on_turn_fail(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == _NEW and "expire" in prompt:
            holder[0].set_session_busy(_NEW, True)
            raise RuntimeError("rebuild failed")

    with chat(tmp_path / "fail", adapter, MockRuntime(on_turn_fail)) as (_, router):
        holder.append(router)
        _subscribe_old_to_two_threads(router)
        with pytest.raises(RuntimeError, match="rebuild failed"):
            router.on_message("p1", "k1", "expire")
        snap = router.snapshot()
        assert not snap.active_sessions
        assert ("p1", "k2", True) in adapter.busy
        router.set_session_busy(_NEW, False)
        assert ("p1", "k2", False) in adapter.busy


def test_cold_rebuild_subscribe_preserves_inherited_cursor(tmp_path: Path) -> None:
    # Router.subscribe during cold rebuild returns inherited cursor unchanged,
    # and drain then delivers any unread message on k2 without losing it.
    holder: list[Router] = []
    core_ref: list[Core] = []
    seen_sub: list[Subscription] = []
    m2_ids: list[str] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == _NEW and "expire" in prompt:
            _, m2, _, _ = core_ref[0].receive("p1", "k2", "m2-unread")
            m2_ids.append(m2.id)
            _, _, sub = holder[0].subscribe(_NEW, "k2")
            seen_sub.append(sub)

    with chat(tmp_path, MockAdapter(), MockRuntime(on_turn)) as (core, router):
        holder.append(router)
        core_ref.append(core)
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "m1")
        m1_id = core.list_messages("p1", "k2")[0].id
        router.unsubscribe("sess-2", "k2")
        router.subscribe(_OLD, "k2")

        router.on_message("p1", "k1", "expire")
        assert len(seen_sub) == 1
        assert seen_sub[0].cursor_msg_id == m1_id
        k2_sub = _sub(router, core, "k2", _NEW)
        assert (k2_sub.thread_id, k2_sub.session_id, k2_sub.cursor_msg_id) == (
            _tid(core, "k2"),
            _NEW,
            m2_ids[0],
        )
        assert k2_sub.sub_gen == seen_sub[0].sub_gen


def test_cold_rebuild_corrupt_subscriptions_does_not_hang_close_and_abort_clears_typing(
    tmp_path: Path,
) -> None:
    # 1. Corrupting subscriptions.json mid-turn does not wedge Router.close().
    subs_path = tmp_path / "corrupt" / "router" / "subscriptions.json"

    def on_turn_corrupt(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == _OLD and "expired" in prompt:
            raise SessionInvalidError("expired")
        if sid == "sess-2":
            subs_path.write_text("{", encoding="utf-8")

    with Core(data_dir=tmp_path / "corrupt", adapter=MockAdapter()) as core:
        router = Router(
            core, runtime=MockRuntime(on_turn_corrupt), data_dir=tmp_path / "corrupt"
        )
        router.on_message("p1", "k1", "hello")
        router.on_message("p1", "k1", "expired")
        closer = _in_thread(router.close)
        _join(closer, timeout=3.0)

    # 2. BaseException during rebuild releases active cleanly and typing clears on idle.
    class _Abort(BaseException):
        pass

    adapter = RecordingAdapter()
    holder: list[Router] = []

    def on_turn_abort(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "old":
            raise SessionInvalidError("expired")
        holder[0].set_session_busy(sid, True)
        raise _Abort("interrupted")

    with chat(tmp_path / "abort", adapter, MockRuntime(on_turn_abort)) as (_, router):
        holder.append(router)
        router.bind_thread("p1", "k1", "old")
        with pytest.raises(_Abort):
            router.on_message("p1", "k1", "hello")
        assert not router.snapshot().active_sessions
        router.set_session_busy("sess-1", False)
        assert adapter.busy == [("p1", "k1", True), ("p1", "k1", False)]
