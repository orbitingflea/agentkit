"""Regression tests for concurrent `renew` serialization against `post_for` and `subscribe`."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import pytest
from support.chat import catch, chat, join_thread, start_thread, thread_id_for

from agentkit.chat import (
    MockAdapter,
    MockRuntime,
    SessionInvalidError,
    Subscription,
)
from agentkit.chat.testing import RecordingAdapter


def test_post_for_racing_renew_serializes_and_preserves_in_flight_post(
    tmp_path: Path,
) -> None:
    in_send, release_send = threading.Event(), threading.Event()
    expire = False

    class _SlowSendAdapter(RecordingAdapter):
        def send(
            self,
            project: str,
            key: str,
            text: str = "",
            *,
            reply_to: str | None = None,
            files: Sequence[tuple[str, BinaryIO]] = (),
        ) -> str:
            if key == "k2" and text == "in-flight reply":
                in_send.set()
                assert release_send.wait(5)
            return super().send(project, key, text, reply_to=reply_to, files=files)

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and expire:
            raise SessionInvalidError("gone")

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, _SlowSendAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hi k1")
        t2, _ = core.ensure_thread("p1", "k2")
        router.subscribe("sess-1", "k2")
        _, m1, _, _ = core.receive("p1", "k2", "k2 question")

        post_t = start_thread(
            router.post_for, "p1", t2.id, "sess-1", "in-flight reply", after=m1.id
        )
        assert in_send.wait(5)

        expire = True
        renew_t = start_thread(router.on_message, "p1", "k1", "expire")
        renew_t.join(0.1)
        assert renew_t.is_alive()

        release_send.set()
        join_thread(post_t, timeout=5.0)
        join_thread(renew_t, timeout=5.0)

        router.on_message("p1", "k2", "follow up")
        s2_prompts = [
            p for sid, p, _ in runtime.calls if sid == "sess-2" and "follow up" in p
        ]
        assert len(s2_prompts) == 1
        assert "in-flight reply" in s2_prompts[0]


def test_post_for_after_renew_raises_value_error_not_index_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_renew_log, release_renew = threading.Event(), threading.Event()
    expire = False
    renewing = False
    errors: list[Exception] = []

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        nonlocal renewing
        if sid == "sess-1" and expire:
            renewing = True
            raise SessionInvalidError("gone")

    with chat(tmp_path, RecordingAdapter(), MockRuntime(on_turn)) as (core, router):
        router.on_message("p1", "k1", "hi k1")
        t2, _ = core.ensure_thread("p1", "k2")
        router.subscribe("sess-1", "k2")
        _, m1, _, _ = core.receive("p1", "k2", "k2 msg")

        orig_thread_log = core.thread_log
        paused = False

        def pause_renew_log(project: str, thread_id: str) -> object:
            nonlocal paused
            if renewing and thread_id == t2.id and not paused:
                paused = True
                in_renew_log.set()
                assert release_renew.wait(5)
            return orig_thread_log(project, thread_id)

        monkeypatch.setattr(core, "thread_log", pause_renew_log)

        expire = True
        renew_t = start_thread(router.on_message, "p1", "k1", "expire")
        assert in_renew_log.wait(5)

        post_t = start_thread(
            catch,
            errors,
            Exception,
            router.post_for,
            "p1",
            t2.id,
            "sess-1",
            "late post",
            after=m1.id,
        )
        post_t.join(0.1)
        assert post_t.is_alive()

        release_renew.set()
        join_thread(renew_t, timeout=5.0)
        join_thread(post_t, timeout=5.0)

        assert len(errors) == 1
        assert isinstance(errors[0], ValueError)
        assert "not subscribed" in str(errors[0])


def test_subscribe_racing_renew_never_raises_stop_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_subs, release_subs = threading.Event(), threading.Event()
    expire = False
    sub_result: list[Subscription] = []

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and expire:
            raise SessionInvalidError("gone")

    with chat(tmp_path, RecordingAdapter(), MockRuntime(on_turn)) as (core, router):
        router.on_message("p1", "k1", "hi k1")
        t2, _ = core.ensure_thread("p1", "k2")

        orig_subs = router.subscribers_of
        paused = False

        def pause_subs(thread_id: str) -> list[Subscription]:
            nonlocal paused
            if thread_id == t2.id and not paused:
                paused = True
                in_subs.set()
                assert release_subs.wait(5)
            return orig_subs(thread_id)

        monkeypatch.setattr(router, "subscribers_of", pause_subs)

        sub_t = start_thread(
            lambda: sub_result.append(router.subscribe("sess-1", "k2")[2])
        )
        assert in_subs.wait(5)

        expire = True
        renew_t = start_thread(router.on_message, "p1", "k1", "expire")
        renew_t.join(0.1)
        assert renew_t.is_alive()

        release_subs.set()
        join_thread(sub_t, timeout=5.0)
        join_thread(renew_t, timeout=5.0)

        assert len(sub_result) == 1
        assert sub_result[0].session_id == "sess-1"
        assert {s.thread_id for s in router.subscriptions_for("sess-2")} == {
            thread_id_for(core, "k1"),
            t2.id,
        }


def test_concurrent_renews_on_shared_threads_do_not_deadlock(tmp_path: Path) -> None:
    barrier = threading.Barrier(2, timeout=5)
    expire = False

    class _BarrierRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            sid = super().start(system_prompt)
            if expire:
                barrier.wait()
            return sid

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if sid in ("s-a", "s-b") and expire:
            raise SessionInvalidError("gone")

    with chat(tmp_path, MockAdapter(), _BarrierRuntime(on_turn)) as (core, router):
        t1, _ = core.ensure_thread("p1", "k1")
        t2, _ = core.ensure_thread("p1", "k2")
        router.subscribe("s-a", "k1")
        router.subscribe("s-a", "k2")
        router.subscribe("s-b", "k2")
        router.subscribe("s-b", "k1")

        expire = True
        w1 = start_thread(router.on_message, "p1", "k1", "expire-1")
        w2 = start_thread(router.on_message, "p1", "k2", "expire-2")
        join_thread(w1, timeout=5.0)
        join_thread(w2, timeout=5.0)

        assert router.subscriptions_for("s-a") == []
        assert router.subscriptions_for("s-b") == []
        assert {s.thread_id for s in router.subscriptions_for("sess-1")} == {
            t1.id,
            t2.id,
        }
        assert {s.thread_id for s in router.subscriptions_for("sess-2")} == {
            t1.id,
            t2.id,
        }
