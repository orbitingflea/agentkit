"""Unit tests for Core/Router support seams, RecordingAdapter, and test harnesses."""

from __future__ import annotations

from pathlib import Path

import pytest
from support.chat import chat

from agentkit.chat import MockRuntime
from agentkit.chat.testing import RecordingAdapter


def test_router_notify_session_filters_by_thread_ids(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "one")
        t1 = core.find_thread_by_key("p1", "k1")
        assert t1 is not None
        t2, _, _, _ = core.receive("p1", "k2", "two")
        router.subscribe("sess-1", t2.id)

        router.notify_session("sess-1", "all threads")
        assert [key for _, key, _ in adapter.notices] == ["k1", "k2"]

        adapter.notices.clear()
        router.notify_session("sess-1", "only t2", thread_ids={t2.id})
        assert adapter.notices == [("p1", "k2", "only t2")]

        adapter.notices.clear()
        router.notify_session("sess-1", "none", thread_ids=())
        assert adapter.notices == []

        router.notify_session("sess-1", "unknown", thread_ids={"missing-id"})
        assert adapter.notices == []

        with pytest.raises(TypeError, match="not str"):
            router.notify_session("sess-1", "bad", thread_ids=t1.id)

    with pytest.raises(RuntimeError, match="closed"):
        router.notify_session("sess-1", "after close", thread_ids={t1.id})
