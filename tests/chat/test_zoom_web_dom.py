"""Tests for Zoom Web DOM inspection, chat typing over CDP, and meeting helpers."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any, ClassVar, cast

import pytest

from agentkit.chat._types import DeliveryUnknown
from agentkit.chat._voice_connector import split_chat_text
from agentkit.chat._zoom_web_cdp import CdpClient, CdpError
from agentkit.chat._zoom_web_dom import (
    ZoomWebDom,
    derive_meeting_key,
    extract_meeting_id_key,
    normalize_speaker_id,
    parse_sender_label,
)
from tests.chat.support.zoom_web_cdp import FakeCdpServer


def test_meeting_key_speaker_sender_and_chunk_helpers() -> None:
    assert (
        extract_meeting_id_key("https://us05web.zoom.us/j/12345678901?pwd=abc")
        == "zoom-12345678901"
    )
    assert extract_meeting_id_key("https://app.zoom.us/wc/home") is None
    assert (
        derive_meeting_key("https://app.zoom.us/wc/9876543210/join")
        == "zoom-9876543210"
    )
    assert derive_meeting_key("https://zoom.us/my/alice") == derive_meeting_key(
        "https://zoom.us/my/alice?pwd=1#top"
    )
    assert derive_meeting_key("") == "zoom-meeting"

    assert normalize_speaker_id("") == "meeting"
    assert normalize_speaker_id("王 Li") != normalize_speaker_id("张 Li")
    assert normalize_speaker_id("Alice Smith") == normalize_speaker_id(
        "  alice   smith "
    )

    assert parse_sender_label("Alice to Everyone") == ("Alice", False)
    assert parse_sender_label("Welcome to Zoom to Everyone") == (
        "Welcome to Zoom",
        False,
    )
    assert parse_sender_label("Alice (Co-host, me)") == ("Alice", True)
    assert parse_sender_label("Intro to Bio (me)") == ("Intro to Bio", True)
    assert parse_sender_label("Bob (Me)") == ("Bob", True)
    assert parse_sender_label("You to Everyone") == ("You", True)

    assert split_chat_text("def f():\n    return 1", max_chars=10) == [
        "def f():",
        "    return",
        "1",
    ]
    assert split_chat_text("a\n" + " " * 12 + "b", max_chars=10) == ["a", "  b"]
    assert split_chat_text("abcdefghij", max_chars=4) == ["abcd", "efgh", "ij"]
    with pytest.raises(ValueError):
        split_chat_text("hi", max_chars=0)


def test_zoom_web_dom_poll_and_send_chat() -> None:
    page_state: dict[str, Any] = {
        "url": "https://app.zoom.us/wc/1234567890/join",
        "title": "Design Sync - Zoom",
        "inMeeting": True,
        "activeSpeaker": "Alice Smith is talking",
        "selfName": "Intro to Bio (Co-host, me)",
        "chatInputReady": True,
        "chatMessages": [
            {
                "id": "chat-1",
                "sender": "Alice to Everyone",
                "text": "Hi",
                "isSelfNode": False,
            },
            {
                "id": "dom-2",
                "sender": "Bob to Everyone",
                "text": "ok",
                "isSelfNode": False,
            },
            {
                "id": "dom-3",
                "sender": "",
                "text": "follow-up in group",
                "isSelfNode": False,
            },
        ],
    }
    focus_results = ["focused"]
    open_chat_result = False
    submit_result = "empty"
    input_empty_result = True
    cleared = 0

    def on_eval(expr: str) -> Any:
        nonlocal cleared
        if "chatMessages" in expr:
            return page_state
        if "open the chat panel" in expr:
            return open_chat_result
        if "chat-box__send-btn" in expr:
            return submit_result
        if "HTMLTextAreaElement" in expr:
            cleared += 1
            return True
        if "non_empty" in expr:
            return focus_results.pop(0) if len(focus_results) > 1 else focus_results[0]
        return input_empty_result

    with (
        FakeCdpServer(on_evaluate=on_eval) as s,
        CdpClient(s.cdp_url) as client,
    ):
        dom = ZoomWebDom(client)
        st1 = dom.poll_state()
        assert st1.in_meeting and st1.title == "Design Sync"
        assert st1.active_speaker == "Alice Smith" and st1.self_name == "Intro to Bio"
        assert st1.chat_messages[1].id == "dom-2"
        assert st1.chat_messages[2].sender == "Bob"

        dom.send_chat("Line 1\nLine 2")
        assert s.inserted == ["Line 1", "Line 2"]
        downs = [e for e in s.keys if e["type"] == "keyDown"]
        assert [e["modifiers"] for e in downs] == [8, 0]

        focus_results[:] = ["disabled"]
        with pytest.raises(CdpError, match="disabled"):
            dom.send_chat("Chat disabled")

        focus_results[:] = ["non_empty"]
        with pytest.raises(CdpError, match="unsent text"):
            dom.send_chat("Do not clobber draft")

        focus_results[:] = ["missing", "focused"]
        open_chat_result = True
        assert dom.open_chat() is True
        dom.send_chat("After open")
        assert s.inserted[-1] == "After open"

        focus_results[:] = ["focused"]
        submit_result = "clicked"
        input_empty_result = False
        with pytest.raises(DeliveryUnknown):
            dom.send_chat("Stuck")
        assert cleared == 1


def test_a_message_and_its_cleanup_stay_in_one_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared: list[str] = []
    lost_at = "chatMessages"

    def on_eval(name: str) -> Callable[[str], str]:
        def evaluate(expr: str) -> str:
            if lost_at in expr and name == "first":
                raise ConnectionError
            if "HTMLTextAreaElement" in expr:
                cleared.append(name)
            return "empty" if "chat-box__send-btn" in expr else "focused"

        return evaluate

    with (
        FakeCdpServer(on_evaluate=on_eval("first")) as first,
        FakeCdpServer(on_evaluate=on_eval("second")) as second,
    ):
        first.targets = [
            {"type": "page", "url": first.page_url, "webSocketDebuggerUrl": s.ws_url}
            for s in (first, second)
        ]
        with CdpClient(first.cdp_url) as client, ThreadPoolExecutor(1) as pool:
            dom = ZoomWebDom(client)
            polls: list[Future[Any]] = []
            insert_text = client.insert_text

            def insert_then_poll(text: str) -> None:
                insert_text(text)
                polls.append(pool.submit(dom.poll_state))
                wait(polls, timeout=0.3)

            monkeypatch.setattr(client, "insert_text", insert_then_poll)
            dom.send_chat("one\ntwo")
            assert isinstance(polls[0].exception(30), CdpError)
        assert (first.inserted, second.inserted) == (["one", "two"], [])

        lost_at = "chat-box__send-btn"
        with CdpClient(first.cdp_url) as client, pytest.raises(DeliveryUnknown):
            ZoomWebDom(client).send_chat("Hi")
        assert cleared == ["first"]


def test_an_ended_meeting_in_another_tab_is_not_the_end_of_this_one() -> None:
    live: dict[str, Any] = {"inMeeting": True}
    over: dict[str, Any] = {
        "inMeeting": True,
        "hasEnded": True,
        "activeSpeaker": "Old Speaker is talking",
        "selfName": "Old Self (me)",
        "chatInputReady": True,
        "chatMessages": [
            {"id": "old-1", "sender": "Old Alice", "text": "stale chat"},
        ],
    }

    class TwoTabs:
        tab = "old"
        pages: ClassVar[dict[str, dict[str, Any]]] = {"old": over, "new": live}

        def connect(self) -> str:
            return self.tab

        def evaluate(self, _expression: str) -> dict[str, Any]:
            return self.pages[self.tab]

        def refresh_target(self) -> bool:
            self.tab = "new" if self.tab == "old" else "old"
            return True

    tabs = TwoTabs()
    dom = ZoomWebDom(cast("CdpClient", tabs))
    assert dom.poll_state().in_meeting and tabs.tab == "new"
    for tabs.pages["new"] in ({}, {}, {}, live):  # The page reloads.
        state = dom.poll_state()
        assert not state.has_ended
        assert state.chat_messages == ()
        assert state.active_speaker == ""
        assert state.self_name == ""
        assert not state.chat_input_ready
    assert dom.poll_state().in_meeting and tabs.tab == "new"
    tabs.pages["new"] = over
    assert dom.poll_state().has_ended
