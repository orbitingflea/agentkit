"""Reload and meeting-end chat state tests for `ZoomWebAdapter`."""

from __future__ import annotations

from pathlib import Path

from support.chat import HearingRuntime, chat, wait_until

from agentkit.chat._zoom_web_dom import ZoomChatMessage, ZoomPageState
from agentkit.chat.zoom_web import ZoomWebAdapter


class _FakeDom:
    def __init__(self, state: ZoomPageState | None = None) -> None:
        self.state = state or ZoomPageState()

    def poll_state(self) -> ZoomPageState:
        return self.state

    def open_chat(self) -> bool:
        return True

    def send_chat(self, text: str) -> None:
        pass


def _poll(adapter: ZoomWebAdapter) -> None:
    adapter.poll_once()
    adapter.tick_audio()


def test_require_in_meeting_false_reload_resets_live_chat_and_preserves_initial_join(
    tmp_path: Path,
) -> None:
    dom = _FakeDom(
        ZoomPageState(
            in_meeting=False,
            chat_messages=(ZoomChatMessage("dom-init-0", "Alice", "initial history"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(dom=dom, meeting_key="zoom-1", require_in_meeting=False)
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-init-0", "Alice", "initial history"),
                ZoomChatMessage("dom-live-1", "Bob", "first live message"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "first live message" in runtime.calls[0][1]

        dom.state = ZoomPageState(in_meeting=False, has_ended=False)
        _poll(adapter)

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-reload-0", "Alice", "initial history"),
                ZoomChatMessage("dom-reload-1", "Bob", "first live message"),
            ),
        )
        _poll(adapter)
        assert len(runtime.calls) == 1

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("dom-reload-0", "Alice", "initial history"),
                ZoomChatMessage("dom-reload-1", "Bob", "first live message"),
                ZoomChatMessage("dom-reload-2", "Carol", "live after reload"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 2)
        assert "live after reload" in runtime.calls[1][1]

        dom.state = ZoomPageState(in_meeting=False, has_ended=False)
        _poll(adapter)
        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=True,
            chat_messages=(ZoomChatMessage("dom-final-3", "Dan", "final message"),),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 3)
        assert "final message" in runtime.calls[2][1]
        msgs = core.list_messages("zoom-web", "zoom-1")
        assert [m.addressed for m in msgs] == [False, True, False, False, True, True]

    dom2 = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before reload"),),
        )
    )
    runtime2 = HearingRuntime()
    adapter2 = ZoomWebAdapter(dom=dom2, meeting_key="zoom-2", require_in_meeting=False)
    with chat(tmp_path / "stay-out", adapter2, runtime2) as (core2, router2):
        adapter2.bind(router2)
        _poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(in_meeting=False, has_ended=False)
        _poll(adapter2)

        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("r0", "Alice", "before reload"),),
        )
        _poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before reload"),
                ZoomChatMessage("r1", "Bob", "live while controls hidden"),
            ),
        )
        _poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 1)
        assert "live while controls hidden" in runtime2.calls[0][1]

        dom2.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before reload"),
                ZoomChatMessage("r1", "Bob", "live while controls hidden"),
                ZoomChatMessage("r2", "Carol", "live when controls return"),
            ),
        )
        _poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 2)
        assert "live when controls return" in runtime2.calls[1][1]
        msgs2 = core2.list_messages("zoom-web", "zoom-2")
        assert [m.addressed for m in msgs2] == [False, False, True, True]


def test_require_in_meeting_false_keeps_live_chat_across_transient_leave_and_pre_end(
    tmp_path: Path,
) -> None:
    dom = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "initial"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-flicker", require_in_meeting=False
    )
    with chat(tmp_path / "flicker", adapter, runtime) as (core, router):
        adapter.bind(router)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(
                ZoomChatMessage("p0", "Alice", "initial"),
                ZoomChatMessage("m1", "Bob", "on leave poll"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "on leave poll" in runtime.calls[0][1]

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(
                ZoomChatMessage("p0", "Alice", "initial"),
                ZoomChatMessage("m1", "Bob", "on leave poll"),
                ZoomChatMessage("m2", "Carol", "while still out"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 2)
        assert "while still out" in runtime.calls[1][1]

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("p0", "Alice", "initial"),
                ZoomChatMessage("m1", "Bob", "on leave poll"),
                ZoomChatMessage("m2", "Carol", "while still out"),
                ZoomChatMessage("m3", "Dan", "back in meeting"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 3)
        assert "back in meeting" in runtime.calls[2][1]
        msgs = core.list_messages("zoom-web", "zoom-flicker")
        assert [m.addressed for m in msgs] == [False, True, True, True]

    dom_end = _FakeDom(ZoomPageState(in_meeting=True, chat_input_ready=True))
    runtime_end = HearingRuntime()
    adapter_end = ZoomWebAdapter(
        dom=dom_end, meeting_key="zoom-pre-end", require_in_meeting=False
    )
    with chat(tmp_path / "pre-end", adapter_end, runtime_end) as (core_end, router_end):
        adapter_end.bind(router_end)
        _poll(adapter_end)

        dom_end.state = ZoomPageState(in_meeting=False, has_ended=False)
        _poll(adapter_end)

        dom_end.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("c-final", "Alice", "bye before banner"),),
        )
        _poll(adapter_end)
        wait_until(lambda: len(runtime_end.calls) == 1)
        assert "bye before banner" in runtime_end.calls[0][1]

        dom_end.state = ZoomPageState(
            in_meeting=False,
            has_ended=True,
            chat_messages=(ZoomChatMessage("c-final", "Alice", "bye before banner"),),
        )
        _poll(adapter_end)
        msgs_end = core_end.list_messages("zoom-web", "zoom-pre-end")
        assert [m.addressed for m in msgs_end] == [True]


def test_require_in_meeting_false_first_chat_snapshot_on_leave_advances_to_live(
    tmp_path: Path,
) -> None:
    dom = _FakeDom(ZoomPageState(in_meeting=True, chat_input_ready=False))
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-first", require_in_meeting=False
    )
    with chat(tmp_path, adapter, runtime) as (core, router):
        adapter.bind(router)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("h0", "Alice", "initial on leave"),),
        )
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(
                ZoomChatMessage("h0", "Alice", "initial on leave"),
                ZoomChatMessage("m1", "Bob", "next live message"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "next live message" in runtime.calls[0][1]
        msgs = core.list_messages("zoom-web", "zoom-first")
        assert [m.addressed for m in msgs] == [False, True]


def test_require_in_meeting_false_overlay_with_old_chat_still_resets_on_reload(
    tmp_path: Path,
) -> None:
    dom = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before overlay"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-overlay", require_in_meeting=False
    )
    with chat(tmp_path / "direct", adapter, runtime) as (core, router):
        adapter.bind(router)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before overlay"),),
        )
        _poll(adapter)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("r0", "Alice", "before overlay"),),
        )
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before overlay"),
                ZoomChatMessage("r1", "Bob", "live after rejoin"),
            ),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "live after rejoin" in runtime.calls[0][1]
        msgs = core.list_messages("zoom-web", "zoom-overlay")
        assert [m.addressed for m in msgs] == [False, False, True]

    dom2 = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before overlay"),),
        )
    )
    runtime2 = HearingRuntime()
    adapter2 = ZoomWebAdapter(
        dom=dom2, meeting_key="zoom-overlay-closed", require_in_meeting=False
    )
    with chat(tmp_path / "closed", adapter2, runtime2) as (core2, router2):
        adapter2.bind(router2)
        _poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before overlay"),),
        )
        _poll(adapter2)

        dom2.state = ZoomPageState(in_meeting=True, chat_input_ready=False)
        _poll(adapter2)

        dom2.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("r0", "Alice", "before overlay"),),
        )
        _poll(adapter2)
        assert runtime2.calls == []

        dom2.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "before overlay"),
                ZoomChatMessage("r1", "Bob", "live after chat reopens"),
            ),
        )
        _poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 1)
        assert "live after chat reopens" in runtime2.calls[0][1]
        msgs2 = core2.list_messages("zoom-web", "zoom-overlay-closed")
        assert [m.addressed for m in msgs2] == [False, False, True]


def test_require_in_meeting_false_direct_reload_and_stale_page_ids(
    tmp_path: Path,
) -> None:
    dom = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("p0", "Alice", "before reload"),),
        )
    )
    runtime = HearingRuntime()
    adapter = ZoomWebAdapter(
        dom=dom, meeting_key="zoom-direct-reload", require_in_meeting=False
    )
    with chat(tmp_path / "direct-reload", adapter, runtime) as (core, router):
        adapter.bind(router)
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("r0", "Alice", "before reload"),),
        )
        _poll(adapter)
        assert runtime.calls == []

        dom.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("r1", "Bob", "scrolled live message"),),
        )
        _poll(adapter)
        wait_until(lambda: len(runtime.calls) == 1)
        assert "scrolled live message" in runtime.calls[0][1]
        msgs = core.list_messages("zoom-web", "zoom-direct-reload")
        assert [m.addressed for m in msgs] == [False, False, True]

    dom2 = _FakeDom(
        ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("old-0", "Alice", "old page"),),
        )
    )
    runtime2 = HearingRuntime()
    adapter2 = ZoomWebAdapter(
        dom=dom2, meeting_key="zoom-empty-rejoin", require_in_meeting=False
    )
    with chat(tmp_path / "empty-rejoin", adapter2, runtime2) as (core2, router2):
        adapter2.bind(router2)
        _poll(adapter2)
        dom2.state = ZoomPageState(in_meeting=False, has_ended=False)
        _poll(adapter2)
        dom2.state = ZoomPageState(in_meeting=True, chat_input_ready=True)
        _poll(adapter2)
        dom2.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("new-1", "Bob", "after empty rejoin"),),
        )
        _poll(adapter2)
        wait_until(lambda: len(runtime2.calls) == 1)
        assert "after empty rejoin" in runtime2.calls[0][1]
        msgs2 = core2.list_messages("zoom-web", "zoom-empty-rejoin")
        assert [m.addressed for m in msgs2] == [False, True]

    dom3 = _FakeDom(ZoomPageState(in_meeting=True, chat_input_ready=False))
    runtime3 = HearingRuntime()
    adapter3 = ZoomWebAdapter(
        dom=dom3, meeting_key="zoom-first-then-reload", require_in_meeting=False
    )
    with chat(tmp_path / "first-then-reload", adapter3, runtime3) as (core3, router3):
        adapter3.bind(router3)
        _poll(adapter3)
        dom3.state = ZoomPageState(
            in_meeting=False,
            has_ended=False,
            chat_messages=(ZoomChatMessage("h0", "Alice", "first snapshot"),),
        )
        _poll(adapter3)
        dom3.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(ZoomChatMessage("r0", "Alice", "reloaded snapshot"),),
        )
        _poll(adapter3)
        assert runtime3.calls == []
        dom3.state = ZoomPageState(
            in_meeting=True,
            chat_input_ready=True,
            chat_messages=(
                ZoomChatMessage("r0", "Alice", "reloaded snapshot"),
                ZoomChatMessage("r1", "Bob", "live after direct reload"),
            ),
        )
        _poll(adapter3)
        wait_until(lambda: len(runtime3.calls) == 1)
        assert "live after direct reload" in runtime3.calls[0][1]
        msgs3 = core3.list_messages("zoom-web", "zoom-first-then-reload")
        assert [m.addressed for m in msgs3] == [False, False, True]
