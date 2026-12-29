"""Parallel multi-stream read, cancellation, memory, and timestamp tests for `ZulipReadBackend`."""

from __future__ import annotations

import json
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat import _zulip_read as zulip_read
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient


def test_readonly_multistream_parallel_order_and_cancel_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeZulipServer() as srv:
        srv.add_user(11, "Alice")
        srv.add_stream(10, "ai", invite_only=False, subscribed=True)
        for sid in range(20, 40):
            srv.add_stream(sid, f"pub-{sid}", invite_only=False, subscribed=True)
            srv.add_message(
                sid,
                "shared",
                f"body {sid}",
                sender_id=11,
                emit_event=False,
                timestamp=1_700_000_000 + sid,
            )

        with running(tmp_path, srv, streams=[10], read_public_streams=True) as (
            _,
            _,
            adapter,
            _,
        ):
            ro = adapter.read_backend
            assert ro is not None

            orig_dispatch = srv.dispatch_http
            barrier = threading.Barrier(2, timeout=5.0)
            pair_lock = threading.Lock()
            paired = 0

            def parallel_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                nonlocal paired
                if path.endswith("/topics"):
                    with pair_lock:
                        take = paired < 2
                        if take:
                            paired += 1
                    if take:
                        barrier.wait()
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", parallel_dispatch)
            page = ro.list_threads()
            assert paired == 2
            assert not barrier.broken
            assert len(page.threads) == 20

            monkeypatch.setattr(srv, "dispatch_http", orig_dispatch)
            expected_chans = ", ".join(f"zulip-ro:{sid}" for sid in range(20, 40))
            with pytest.raises(ValueError, match=expected_chans):
                ro.read_thread("shared")

            lock = threading.Lock()
            topic_calls = 0
            started_batch = threading.Barrier(6, timeout=5.0)
            release_20 = threading.Event()

            def rate_limit_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                nonlocal topic_calls
                if path.endswith("/topics"):
                    with lock:
                        topic_calls += 1
                        if topic_calls == 20:
                            release_20.set()
                    sid = int(path.rsplit("/", 2)[-2])
                    if sid <= 25:
                        started_batch.wait()
                    if sid == 21:
                        return 429, {"result": "error", "msg": "rate limited"}
                    if sid == 20:
                        release_20.wait(timeout=0.4)
                    elif sid <= 25:
                        time.sleep(0.03)
                    else:
                        time.sleep(0.015)
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", rate_limit_dispatch)
            with pytest.raises(ZulipApiError) as exc_info:
                ro.list_threads()
            assert exc_info.value.status == 429
            assert topic_calls < 20

            error_barrier = threading.Barrier(2, timeout=5.0)

            def ordered_error_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                if path.endswith("/20/topics"):
                    error_barrier.wait()
                    time.sleep(0.03)
                    return 429, {
                        "result": "error",
                        "msg": "rate limited",
                        "retry-after": 7.5,
                    }
                if path.endswith("/21/topics"):
                    error_barrier.wait()
                    return 500, {"result": "error", "msg": "server error"}
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", ordered_error_dispatch)
            with pytest.raises(ZulipApiError) as err_info:
                ro.list_threads()
            assert err_info.value.status == 429
            assert err_info.value.retry_after == 7.5


def test_readonly_unscoped_read_releases_topic_lists_per_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeZulipServer() as srv:
        srv.add_user(11, "Alice")
        srv.add_stream(10, "ai", invite_only=False, subscribed=True)
        for sid in range(20, 32):
            srv.add_stream(sid, f"pub-{sid}", invite_only=False, subscribed=True)
            if sid == 25:
                srv.add_message(
                    sid,
                    "target-topic",
                    "found target",
                    sender_id=11,
                    emit_event=False,
                    timestamp=1_700_000_025,
                )

        with running(tmp_path, srv, streams=[10], read_public_streams=True) as (
            _,
            _,
            adapter,
            _,
        ):
            ro = adapter.read_backend
            assert ro is not None

            def large_topics(
                self: ZulipClient, stream_id: int, *, timeout: float | None = None
            ) -> list[tuple[str, int]]:
                _ = (self, timeout)
                entries = [
                    (f"filler-{stream_id}-{idx}-{'x' * 400}", idx + 1)
                    for idx in range(300)
                ]
                if stream_id == 25:
                    entries.append(("target-topic", 999))
                return entries

            live_bytes_at_fetch: list[int] = []
            baseline_bytes = 0
            orig_get_messages = ZulipClient.get_messages

            def observe_messages(
                self: ZulipClient, *args: Any, **kwargs: Any
            ) -> tuple[list[dict[str, Any]], bool]:
                live_bytes_at_fetch.append(
                    tracemalloc.get_traced_memory()[0] - baseline_bytes
                )
                return orig_get_messages(self, *args, **kwargs)

            monkeypatch.setattr(ZulipClient, "get_stream_topic_entries", large_topics)
            monkeypatch.setattr(ZulipClient, "get_messages", observe_messages)

            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            try:
                baseline_bytes = tracemalloc.get_traced_memory()[0]
                out = ro.read_thread("target-topic")
            finally:
                if not was_tracing:
                    tracemalloc.stop()

            assert "found target" in out
            assert len(live_bytes_at_fetch) == 1
            assert live_bytes_at_fetch[0] < 500_000


def test_readonly_timestamps_stay_complete_and_deterministic_past_cache_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zulip_read, "_MSG_TS_CACHE_MAX", 4)
    monkeypatch.setattr(zulip_read, "_MAX_FALLBACK_TS_FETCHES", 0)
    with FakeZulipServer() as srv:
        srv.add_user(11, "Alice")
        srv.add_stream(10, "ai", invite_only=False, subscribed=True)
        expected_ts: dict[str, float] = {}
        for sid in range(20, 26):
            srv.add_stream(sid, f"pub-{sid}", invite_only=False, subscribed=True)
            srv.add_message(
                sid,
                f"old-{sid}",
                f"older {sid}",
                sender_id=11,
                emit_event=False,
                timestamp=1_700_000_000 + sid * 10,
            )
            latest_ts = 1_700_000_000 + sid * 10 + 5
            srv.add_message(
                sid,
                f"topic-{sid}",
                f"latest {sid}",
                sender_id=11,
                emit_event=False,
                timestamp=latest_ts,
            )
            expected_ts[f"topic-{sid}"] = float(latest_ts)

        with running(tmp_path, srv, streams=[10], read_public_streams=True) as (
            _,
            _,
            adapter,
            _,
        ):
            ro = adapter.read_backend
            assert ro is not None

            orig_dispatch = srv.dispatch_http
            fallback_fetches = 0
            window_fetches: list[int] = []
            fetch_lock = threading.Lock()
            delay_early = True

            def out_of_order_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                nonlocal fallback_fetches
                if path == "/api/v1/messages" and "narrow" in query:
                    clauses = json.loads(query["narrow"])
                    ops = {c["operator"]: c["operand"] for c in clauses}
                    if "topic" in ops:
                        with fetch_lock:
                            fallback_fetches += 1
                    elif "stream" in ops:
                        sid = int(ops["stream"])
                        with fetch_lock:
                            window_fetches.append(sid)
                        if delay_early and sid in (20, 21):
                            time.sleep(0.04)
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", out_of_order_dispatch)
            page = ro.list_threads()
            by_topic = {row.id: row.active_at for row in page.threads}
            for topic, ts in expected_ts.items():
                assert by_topic[topic] == ts
            assert fallback_fetches == 0

            delay_early = False
            window_fetches.clear()
            ro.list_threads()
            assert sorted(window_fetches) == [20, 21, 22, 23]


def test_run_bounded_on_result_bounds_submissions_during_head_stall() -> None:
    release_first = threading.Event()
    window_completed = threading.Event()
    started: list[int] = []
    finished_later = 0
    state_lock = threading.Lock()
    applied: list[int] = []
    started_during_stall: list[int] = []

    def _work(item: int) -> int:
        nonlocal finished_later
        with state_lock:
            started.append(item)
        if item == 0:
            release_first.wait(timeout=5.0)
            return item
        if item < zulip_read._MAX_READ_WORKERS:
            with state_lock:
                finished_later += 1
                if finished_later == zulip_read._MAX_READ_WORKERS - 1:
                    window_completed.set()
        return item

    def _release_after_window_finishes() -> None:
        assert window_completed.wait(timeout=5.0)
        time.sleep(0.03)
        with state_lock:
            started_during_stall.append(len(started))
        release_first.set()

    releaser = threading.Thread(target=_release_after_window_finishes)
    releaser.start()
    try:
        items = list(range(20))
        out = zulip_read._run_bounded(
            items, _work, on_result=lambda item, res: applied.append(res)
        )
    finally:
        release_first.set()
        releaser.join(timeout=5.0)

    assert started_during_stall == [zulip_read._MAX_READ_WORKERS]
    assert out == []
    assert applied == list(range(20))
