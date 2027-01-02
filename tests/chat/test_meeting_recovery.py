"""Meetings through restarts, lost replies, late events, and failed joins."""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from support.attendee import FakeAttendee, ended, event, receiver, speech
from support.chat import chat, wait_until

from agentkit.chat._core import Core
from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._router import Router
from agentkit.chat._runtime_port import Attachment
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.testing import MockRuntime

URL = "https://meet.google.com/abc-defg-hij"


class GatedRuntime(MockRuntime):
    """Takes attachments, and holds every turn while `gate` is closed."""

    max_file_bytes = 10_000_000

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()
        self.in_turn = threading.Event()
        self.fails = False

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        del files
        self.in_turn.set()
        assert self.gate.wait(10)
        if self.fails:
            raise RuntimeError("T3 is away")
        super().turn(session_id, input_text, env)


@contextmanager
def meeting(
    data_dir: Path, attendee: FakeAttendee, runtime: MockRuntime
) -> Generator[tuple[MeetingAdapter, Core, Router]]:
    adapter = MeetingAdapter(
        client=AttendeeClient(base_url=attendee.base_url, api_key="att-secret"),
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        max_message_chars=10,
    )
    with chat(data_dir, adapter, runtime) as (core, router):
        adapter.bind(router)
        yield adapter, core, router


def texts(core: Core, bot_id: str = "bot_1") -> list[str]:
    return [msg.text for msg in core.list_messages("meeting", bot_id)]


def speak_until_named(adapter: MeetingAdapter, core: Core) -> None:
    def is_named() -> bool:
        adapter.handle_audio_frame(speech("p_bob"))
        adapter.flush_all()
        return "[voice] Bob" in texts(core)[-1]

    wait_until(is_named)


def test_speaker_names_and_own_name_survive_a_restart(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, _, _):
        adapter.join_meeting(URL, bot_name="Research  Bot")
    saved = attendee.created_bots[0]["metadata"]
    attendee.names = [("p_alice", "Alice"), ("p_bob", "Bob")]

    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        speak_until_named(adapter, core)

        adapter.send("meeting", "bot_1", "On it")
        echo = event("chat_messages.update", sender_name="Research Bot", text="On it")
        adapter.handle_webhook(echo | {"bot_metadata": saved})
        assert not any("[chat]" in text for text in texts(core))


def test_speaker_names_are_asked_for_again_after_a_failure(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentkit.chat.meeting._NAMES_RETRY_S", 0.05)
    attendee.names, attendee.names_fail = [("p_bob", "Bob")], True
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_bob"))
        adapter.flush_all()
        assert "Bob" not in texts(core)[-1]

        attendee.names_fail = False
        speak_until_named(adapter, core)


def test_a_failed_part_keeps_the_parts_before_it(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        attendee.chat_statuses.extend([200, 400])
        with pytest.raises(PartialDelivery):
            core.post("meeting", "bot_1", "firstpart secondpart")
        assert texts(core) == ["firstpart secondpart"]


def test_a_server_error_leaves_the_outcome_unknown(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, _, _):
        adapter.join_meeting(URL)
        for before in ([], [200]):
            attendee.chat_statuses.extend([*before, 502])
            with pytest.raises(DeliveryUnknown) as unknown:
                adapter.send("meeting", "bot_1", "firstpart secondpart")
            assert bool(unknown.value.visible_ext_id) is bool(before)


def test_late_events_do_not_reopen_a_meeting_that_closes(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.gate.clear()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        failure = ended(state="fatal_error")
        closing = [
            threading.Thread(target=adapter.handle_webhook, args=(failure,))
            for _ in range(3)
        ]
        for thread in closing:
            thread.start()
        assert runtime.in_turn.wait(5)
        adapter.handle_audio_frame(speech())
        adapter.tick()
        runtime.gate.set()
        for thread in closing:
            thread.join(10)
        adapter.handle_audio_frame(speech())
        adapter.flush_all()

        assert sum("[meeting] Bot failed" in text for text in texts(core)) == 1
        assert sum("[voice]" in text for text in texts(core)) == 1
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


def test_the_last_words_reach_the_same_session_before_it_joins_again(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.gate.clear()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, _, _):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_webhook(event("chat_messages.update", id="m1", text="Hello"))
        assert runtime.in_turn.wait(5)
        adapter.handle_audio_frame(speech())
        adapter.handle_webhook(ended())
        threading.Timer(0.2, runtime.gate.set).start()
        adapter.join_meeting(URL, session_id=sid)

        assert {call[0] for call in runtime.calls} == {sid}
        assert "[voice]" in runtime.calls[-1][1]


def test_a_slow_answer_about_names_holds_up_no_audio(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = threading.Event()

    def slow_names(_client: AttendeeClient, _bot_id: str) -> dict[str, str]:
        assert answer.wait(30)
        return {}

    monkeypatch.setattr(AttendeeClient, "participant_names", slow_names)
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        adapter.flush_all()
        assert "[voice]" in texts(core)[0]
        answer.set()


def test_last_messages_that_cannot_be_delivered_do_not_stop_the_next_meeting(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.fails = True
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, router):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_webhook(event("chat_messages.update", id="m1", text="Hello"))
        adapter.handle_webhook(ended())
        joined = adapter.join_meeting(URL, session_id=sid)
        [sub] = router.subscriptions_for(sid)
        found = core.find_thread_by_id(sub.thread_id)
        assert found is not None and found[1].key == joined["bot_id"] == "bot_2"


def test_a_failed_last_turn_is_tried_again_after_a_restart(
    tmp_path: Path, attendee: FakeAttendee
) -> None:
    runtime = GatedRuntime()
    runtime.fails = True
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, _):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_audio_frame(speech())
        adapter.handle_webhook(ended())
        assert "[voice]" in texts(core)[0]
    assert not runtime.calls

    runtime.fails = False
    with meeting(tmp_path / "data", attendee, runtime):
        wait_until(lambda: len(runtime.calls) == 1)
        assert runtime.calls[0][0] == sid and "[voice]" in runtime.calls[0][1]


def test_a_bot_that_cannot_be_bound_is_called_back(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    with meeting(tmp_path / "data", attendee, GatedRuntime()) as (adapter, _, router):

        def lose_session(*args: object, **kwargs: object) -> None:
            raise ValueError("session_id already bound")

        monkeypatch.setattr(router, "bind_thread", lose_session)
        with pytest.raises(ValueError, match="already bound"):
            adapter.join_meeting(URL, session_id="s-1")
        assert attendee.left == ["bot_1"]


def test_a_token_that_is_not_ascii_is_refused(sock_dir: Path) -> None:
    with (
        receiver(sock_dir / "m.sock") as server,
        pytest.raises(urllib.error.HTTPError) as refused,
    ):
        url = f"http://127.0.0.1:{server.webhook_port}/hook?token=%C3%A9"
        urllib.request.urlopen(url, data=b"{}", timeout=5)
    assert refused.value.code == 403
