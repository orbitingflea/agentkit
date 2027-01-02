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
