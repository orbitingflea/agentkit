"""Tests for `T3Voice`: what the agents of a meeting say through T3 Code voice calls."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat, wait_until
from support.t3_server import FakeT3, make_t3_runtime
from websockets.exceptions import ConnectionClosed

from agentkit.chat import Core, DeliveryUnknown, PartialDelivery, Router
from agentkit.chat.t3code import T3Voice

_ALOUD = "SPEAK, and never use --after"
_CONTEXT = {
    "version": 1,
    "records": [
        {
            "version": 1,
            "contextId": "fork_live_voice",
            "kind": "fork-live-voice",
            "label": "Live voice",
            "payload": {"replyMode": "spoken", "surface": "meeting"},
        }
    ],
}


@contextmanager
def _meeting(
    fake: FakeT3, tmp_path: Path, *, has_calls: bool = True, **voice_kw: Any
) -> Generator[tuple[Core, Router, RecordingAdapter]]:
    fake.has_calls = has_calls
    runtime = make_t3_runtime(fake, system_prompt="WRITE", reply_hint="HINT")
    adapter = RecordingAdapter()
    voice_kw = {"prompt": _ALOUD, "reconnect_delays": (0.0,), **voice_kw}
    with (
        chat(tmp_path, adapter, runtime) as (core, router),
        T3Voice(router, runtime, **voice_kw),
    ):
        yield core, router, adapter


def _hear(fake: FakeT3, router: Router, text: str) -> dict[str, Any]:
    """Let someone in the meeting say `text`, and return the message that T3 gets."""
    router.on_message("p1", "k1", text)
    return fake.commands("message.dispatch")[-1]


def _say(fake: FakeT3, thread_id: str, *sentences: str) -> dict[str, Any]:
    """Let an agent say the sentences, and return what T3 learns about it."""
    done = len(fake.call_reports())
    utterance_id = f"utt_{done + 1}"
    fake.call_send(
        thread_id,
        {
            "type": "play",
            "utteranceId": utterance_id,
            "text": " ".join(sentences),
            "sentences": sentences,
        },
    )
    wait_until(lambda: len(fake.call_reports()) > done)
    report = fake.call_reports()[-1]
    assert report.pop("threadId") == thread_id
    assert report.pop("utteranceId") == utterance_id
    assert report.pop("clientId").startswith("agentkit-")
    return report


def _sent(adapter: RecordingAdapter) -> list[str]:
    return [message.text for message in adapter.messages]


def test_agents_hear_and_speak_through_the_voice_call(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, adapter):
        first = _hear(fake, router, "hello")
        assert _say(fake, first["threadId"], "Hi.", "What is up?") == {
            "outcome": "completed",
            "spokenSentenceCount": 2,
        }
        second = _hear(fake, router, "again")
        _say(fake, first["threadId"], "Sure.")
        ids = [message.id for message in core.list_messages("p1", "k1")]

    assert _sent(adapter) == ["Hi. What is up?", "Sure."]
    assert first["text"] == f"{_ALOUD}\n\n[{ids[0]}] hello"
    assert second["text"] == f"[{ids[2]}] again"
    assert first["context"] == second["context"] == _CONTEXT
    assert len(fake.calls) == 1


def test_a_server_without_voice_calls_gets_plain_messages(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path, has_calls=False) as (_, router, _):
        first = _hear(fake, router, "hello")
        assert first["text"].startswith("WRITE\n\n")
        assert "context" not in first
        fake.has_calls = True
        second = _hear(fake, router, "again")
        assert second["text"].startswith(f"{_ALOUD}\n\n")
        assert second["context"] == _CONTEXT


def test_a_message_that_the_agents_do_not_have_yet_stops_the_speech(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        newer = router.ingest_message("p1", "k1", "wait")
        assert _say(fake, thread_id, "Hi.") == {
            "outcome": "interrupted",
            "spokenSentenceCount": 0,
            "interruptReason": "barge_in",
        }
        router.dispatch_ingested(newer)
        _say(fake, thread_id, "I wait.")
        assert _sent(adapter) == ["I wait."]


@pytest.mark.parametrize(
    ("failure", "count", "error"),
    [
        (RuntimeError("chat is closed"), 0, "chat is closed"),
        (DeliveryUnknown(OSError("lost")), 0, "Do not send it again"),
        (PartialDelivery("x-1", OSError("lost")), 1, "lost"),
        (PartialDelivery("", OSError("lost")), 0, "lost"),
    ],
)
def test_speech_that_does_not_reach_the_chat_is_an_error(
    fake: FakeT3, tmp_path: Path, failure: Exception, count: int, error: str
) -> None:
    def fail(*_: str) -> None:
        raise failure

    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        adapter.on_send = fail
        report = _say(fake, thread_id, "One.", "Two.")
        adapter.on_send = None
        assert error in report.pop("error")
        assert report == {"outcome": "error", "spokenSentenceCount": count}
        assert _say(fake, thread_id, "Three.")["outcome"] == "completed"


def test_a_lost_connection_joins_the_call_again(fake: FakeT3, tmp_path: Path) -> None:
    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        fake.call_end(thread_id, drop=True)
        _say(fake, thread_id, "Still here.")
        assert _sent(adapter) == ["Still here."]


def test_messages_are_plain_while_the_call_cannot_be_joined_again(
    fake: FakeT3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with _meeting(fake, tmp_path) as (_, router, _):
        thread_id = _hear(fake, router, "hello")["threadId"]
        fake.has_calls = False
        fake.call_end(thread_id, drop=True, reason="SECRET")
        second = _hear(fake, router, "again")
        assert "context" not in second
        assert second["text"].startswith("HINT\n\n")
    assert "Voice call of T3 thread" in caplog.text
    assert "SECRET" not in caplog.text


def test_late_speech_stays_out_of_the_next_meeting(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        old = core.find_thread_by_key("p1", "k1")
        assert old is not None
        router.unsubscribe(thread_id, old.id)
        router.bind_thread("p1", "k2", thread_id)
        assert "no longer follows" in _say(fake, thread_id, "Late.")["error"]

        # T3 does not have the first clip of the new meeting until its upload ends.
        fake.upload_delay = 0.5
        clip = tmp_path / "clip.wav"
        clip.write_bytes(b"RIFF")
        first = router.ingest_message(
            "p1", "k2", "clip", files=[str(clip)], blocks_post=False
        )
        with ThreadPoolExecutor() as pool:
            heard = pool.submit(router.dispatch_ingested, first)
            wait_until(
                lambda: any("createUploadUrl" in tag for tag, _ in fake.requests)
            )
            assert "no longer follows" in _say(fake, thread_id, "Later.")["error"]
            assert len(fake.commands("message.dispatch")) == 1
            heard.result()
        wait_until(lambda: len(fake.commands("message.dispatch")) == 2)
        _say(fake, thread_id, "Welcome.")
        assert _sent(adapter) == ["Welcome."]


def test_an_agent_of_two_chats_gets_plain_messages(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        other = core.ensure_thread("p1", "k2")[0]
        router.subscribe(thread_id, other.id)
        _say(fake, thread_id, "For the first chat.")
        assert [m.text for m in core.list_messages("p1", "k1")][-1:] == _sent(adapter)
        assert "context" not in _hear(fake, router, "again")


def test_a_call_that_ended_starts_again_with_the_next_message(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        fake.call_end(thread_id)

        def rejoined() -> bool:
            _hear(fake, router, "again")
            return thread_id in fake.calls

        wait_until(rejoined)
        _say(fake, thread_id, "Back.")
        assert _sent(adapter) == ["Back."]


def test_an_unused_call_ends_although_t3_still_pings(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path, idle_seconds=0.05) as (_, router, _):
        thread_id = _hear(fake, router, "hello")["threadId"]
        ws, _ = fake.calls[thread_id]

        def ended() -> bool:
            with contextlib.suppress(ConnectionClosed):
                ws.send('{"_tag": "Ping"}')
            return ws not in fake._conns

        wait_until(ended)
        assert _hear(fake, router, "again")["context"] == _CONTEXT
