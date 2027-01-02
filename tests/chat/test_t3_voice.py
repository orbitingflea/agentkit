"""Tests for `T3Voice`: what the agents of a meeting say through T3 Code voice calls."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pytest
from support.chat import RecordingAdapter, chat, wait_until
from support.t3_server import DISPATCH_TAG, PROJECTION_TAG, FakeT3, make_t3_runtime
from websockets.exceptions import ConnectionClosed

from agentkit.chat import Core, DeliveryUnknown, PartialDelivery, Router, _t3_voice
from agentkit.chat._app import open_t3_stack
from agentkit.chat._router import Ingested
from agentkit.chat._voice_part import VoicePart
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


def _hear_part(
    fake: FakeT3,
    router: Router,
    utterance_id: str,
    role: Literal["preliminary", "final"],
) -> tuple[str, dict[str, Any]]:
    """Let T3 get a part of a long utterance; return its message id and voice payload."""
    part = VoicePart(utterance_id, role)
    router.on_message("p1", "k1", role, blocks_post=False, voice_part=part)
    return _last_voice(fake)


def _last_voice(fake: FakeT3) -> tuple[str, dict[str, Any]]:
    command = fake.commands("message.dispatch")[-1]
    return command["messageId"], command["context"]["records"][0]["payload"]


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


def test_parts_of_long_speech_name_the_parts_sent_before(
    fake: FakeT3, tmp_path: Path
) -> None:
    plain = {"replyMode": "spoken", "surface": "meeting"}
    with _meeting(fake, tmp_path) as (_, router, _):
        early = {**plain, "chunkRole": "preliminary"}
        first, voice = _hear_part(fake, router, "u-a", "preliminary")
        assert voice == {**early, "utteranceId": "u-a"}
        other, voice = _hear_part(fake, router, "u-b", "preliminary")
        assert voice == {**early, "utteranceId": "u-b"}
        second, voice = _hear_part(fake, router, "u-a", "preliminary")
        assert voice == {
            **early,
            "utteranceId": "u-a",
            "precedingMessageIds": [first],
        }
        for utterance_id, ids in (("u-a", [first, second]), ("u-b", [other])):
            assert _hear_part(fake, router, utterance_id, "final")[1] == {
                **plain,
                "chunkRole": "final",
                "utteranceId": utterance_id,
                "precedingMessageIds": ids,
            }


def test_parts_that_reach_t3_together_are_one_message(
    fake: FakeT3, tmp_path: Path
) -> None:
    plain = {"replyMode": "spoken", "surface": "meeting"}

    def ingest(text: str, part: VoicePart | None = None) -> Ingested:
        return router.ingest_message("p1", "k1", text, voice_part=part)

    with _meeting(fake, tmp_path) as (_, router, _):
        ingest("early", VoicePart("u-a", "preliminary"))
        router.dispatch_ingested(ingest("rest", VoicePart("u-a", "final")))
        assert _last_voice(fake)[1] == {
            **plain,
            "chunkRole": "final",
            "utteranceId": "u-a",
        }

        ingest("a question")
        router.dispatch_ingested(ingest("early", VoicePart("u-b", "preliminary")))
        assert _last_voice(fake)[1] == plain
        assert _hear_part(fake, router, "u-b", "final")[1] == {
            **plain,
            "chunkRole": "final",
            "utteranceId": "u-b",
        }


def test_a_part_that_t3_did_not_get_goes_with_the_next_one(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (_, router, _):
        _hear(fake, router, "hello")
        count = len(fake.commands("message.dispatch"))
        fake.failures[DISPATCH_TAG] = [
            {
                "_tag": "OrchestrationV2DispatchCommandError",
                "commandId": "c-1",
                "commandType": "message.dispatch",
                "message": "Provider is busy",
            }
        ]
        with pytest.raises(RuntimeError, match="Provider is busy"):
            _hear_part(fake, router, "u-a", "preliminary")
        _, voice = _hear_part(fake, router, "u-a", "final")
        sent = fake.commands("message.dispatch")[count:]
        assert "preliminary" in sent[-1]["text"] and "final" in sent[-1]["text"]
        assert voice["chunkRole"] == "final"
        assert "precedingMessageIds" not in voice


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


def test_destination_change_never_redirects_pending_speech(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        old_ws, _ = fake.calls[thread_id]
        old = core.find_thread_by_key("p1", "k1")
        assert old is not None
        router.unsubscribe(thread_id, old.id)
        router.bind_thread("p1", "k2", thread_id)

        stale = _say(fake, thread_id, "Secret from k1.")
        assert stale["outcome"] == "error"
        assert _sent(adapter) == []

        router.on_message("p1", "k2", "welcome")
        wait_until(lambda: old_ws not in fake._conns)
        assert fake.calls[thread_id][0] is not old_ws
        sub_client_ids = [
            payload["clientId"]
            for tag, payload in fake.requests
            if tag == "fork.spokenCall.subscribe"
        ]
        assert len(sub_client_ids) == 2
        assert sub_client_ids[0] != sub_client_ids[1]

        assert _say(fake, thread_id, "Welcome to k2.")["outcome"] == "completed"
        assert _sent(adapter) == ["Welcome to k2."]


def test_rejected_dispatch_does_not_arm_new_destination_call(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        old = core.find_thread_by_key("p1", "k1")
        assert old is not None
        router.unsubscribe(thread_id, old.id)
        router.bind_thread("p1", "k2", thread_id)
        fake.failures[DISPATCH_TAG] = [
            {"_tag": "DispatchRejected", "message": "Rejected"}
        ]
        with pytest.raises(RuntimeError, match="Rejected"):
            router.on_message("p1", "k2", "welcome")
        late = _say(fake, thread_id, "Late from k1.")
        assert late["outcome"] == "error"
        assert _sent(adapter) == []


def test_unsubscribe_during_upload_never_redirects_voice_to_other_chat(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (core, router, _):
        thread_id = _hear(fake, router, "hello")["threadId"]
        chat_b, _ = core.ensure_thread("p1", "k2")
        router.subscribe(thread_id, chat_b.id)
        chat_a = core.find_thread_by_key("p1", "k1")
        assert chat_a is not None
        fake.upload_delay = 0.25
        clip = tmp_path / "clip.wav"
        clip.write_bytes(b"RIFF")
        ingested = router.ingest_message("p1", "k1", "clip", files=[str(clip)])
        with ThreadPoolExecutor() as pool:
            turn = pool.submit(router.dispatch_ingested, ingested)
            wait_until(
                lambda: any("createUploadUrl" in tag for tag, _ in fake.requests)
            )
            router.unsubscribe(thread_id, chat_a.id)
            turn.result()
        dispatched = fake.commands("message.dispatch")[-1]
        assert "context" not in dispatched


def test_reconnecting_unused_call_still_ends_after_idle_seconds(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path, reconnect_delays=(0.01,), idle_seconds=0.25) as (
        _,
        router,
        _,
    ):
        thread_id = _hear(fake, router, "hello")["threadId"]
        started = time.monotonic()
        reconnections = 0
        while time.monotonic() - started < 0.8:
            current = fake.calls.get(thread_id)
            if current is None or current[0] not in fake._conns:
                break
            ws = current[0]
            time.sleep(0.06)
            if ws not in fake._conns:
                break
            fake.call_end(thread_id, drop=True)
            reconnections += 1
            deadline = time.monotonic() + 0.2
            while time.monotonic() < deadline:
                rejoined = fake.calls.get(thread_id)
                if rejoined is not None and rejoined[0] is not ws:
                    break
                time.sleep(0.01)
            else:
                break
        assert reconnections >= 1
        assert time.monotonic() - started < 0.7
        wait_until(
            lambda: (
                thread_id not in fake.calls
                or fake.calls[thread_id][0] not in fake._conns
            )
        )
        time.sleep(0.1)
        assert (
            thread_id not in fake.calls or fake.calls[thread_id][0] not in fake._conns
        )


def test_retried_preliminary_voice_clip_preserves_preceding_message_id(
    fake: FakeT3, tmp_path: Path
) -> None:
    dropped_once = threading.Event()

    def drop_call_on_first_dispatch(payload: dict[str, Any]) -> None:
        if dropped_once.is_set():
            return
        dropped_once.set()
        fake.call_end(payload["threadId"], drop=True)

    with _meeting(fake, tmp_path, reconnect_delays=(0.01,)) as (_, router, _):
        thread_id = _hear(fake, router, "hello")["threadId"]
        fake.on_dispatch = drop_call_on_first_dispatch
        fake.actions[DISPATCH_TAG] = ["drop"]
        router.on_message(
            "p1",
            "k1",
            "part one",
            voice_part=VoicePart(utterance_id="utt-retry", role="preliminary"),
        )
        prelim = fake.commands("message.dispatch")[-1]
        assert prelim["context"]["records"][0]["payload"]["chunkRole"] == "preliminary"
        fake.on_dispatch = None
        wait_until(
            lambda: thread_id in fake.calls and fake.calls[thread_id][0] in fake._conns
        )
        router.on_message(
            "p1",
            "k1",
            "part two",
            voice_part=VoicePart(utterance_id="utt-retry", role="final"),
        )
        final = fake.commands("message.dispatch")[-1]
        payload = final["context"]["records"][0]["payload"]
        assert payload["chunkRole"] == "final"
        assert payload["precedingMessageIds"] == [prelim["messageId"]]


def test_early_reply_before_dispatch_response_is_delivered(
    fake: FakeT3, tmp_path: Path
) -> None:
    reports: list[dict[str, Any]] = []
    sent_once = threading.Event()

    def reply_before_exit(payload: dict[str, Any]) -> None:
        if sent_once.is_set():
            return
        sent_once.set()
        reports.append(_say(fake, payload["threadId"], "Right away."))

    fake.on_dispatch = reply_before_exit
    fake.actions[DISPATCH_TAG] = ["ok", "drop"]
    with _meeting(fake, tmp_path) as (_, router, adapter):
        router.on_message("p1", "k1", "hello", blocks_post=False)
        assert reports == [{"outcome": "completed", "spokenSentenceCount": 1}]
        assert _sent(adapter) == ["Right away."]


def test_hung_subscribe_without_ready_settles_and_does_not_stall(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_t3_voice, "_JOIN_TIMEOUT", 0.5)
    fake.send_call_ready = False
    with _meeting(fake, tmp_path, reconnect_delays=(5.0,)) as (_, router, _):
        first = _hear(fake, router, "first")
        assert "context" not in first
        stuck_ws, _ = fake.calls[first["threadId"]]
        wait_until(lambda: stuck_ws not in fake._conns)

        started = time.monotonic()
        second = _hear(fake, router, "second")
        elapsed = time.monotonic() - started
        assert "context" not in second
        assert elapsed < 0.35
        assert [tag for tag, _ in fake.requests].count("fork.spokenCall.subscribe") == 1


def test_voice_call_ending_during_upload_falls_back_to_plain(
    fake: FakeT3, tmp_path: Path
) -> None:
    with _meeting(fake, tmp_path) as (_, router, _):
        thread_id = _hear(fake, router, "hello")["threadId"]
        fake.upload_delay = 0.25
        clip = tmp_path / "clip.wav"
        clip.write_bytes(b"RIFF")
        ingested = router.ingest_message("p1", "k1", "clip", files=[str(clip)])
        with ThreadPoolExecutor() as pool:
            turn = pool.submit(router.dispatch_ingested, ingested)
            wait_until(
                lambda: any("createUploadUrl" in tag for tag, _ in fake.requests)
            )
            fake.has_calls = False
            fake.call_end(thread_id, drop=True)
            turn.result()
        second = fake.commands("message.dispatch")[-1]
        assert "context" not in second
        assert second["text"].startswith("HINT\n\n")


def test_open_t3_stack_recovers_unread_messages_through_voice(
    fake: FakeT3, tmp_path: Path, sock_dir: Path
) -> None:
    fake.has_calls = True
    data_dir = tmp_path / "data"
    sock = sock_dir / "bridge.sock"
    fake.failures[PROJECTION_TAG] = [
        {"_tag": "EnvironmentAuthorizationError", "message": "Temporary"}
    ]
    runtime1 = make_t3_runtime(fake, system_prompt="WRITE", reply_hint="HINT")
    with (
        chat(data_dir, RecordingAdapter(), runtime1, system_prompt="WRITE") as (
            _,
            router,
        ),
        pytest.raises(RuntimeError, match="Temporary"),
    ):
        router.on_message("p1", "k1", "pending meeting clip")
    assert fake.commands("message.dispatch") == []

    adapter = RecordingAdapter()
    runtime2 = make_t3_runtime(fake, system_prompt="WRITE", reply_hint="HINT")
    with open_t3_stack(
        data_dir=data_dir,
        adapter=adapter,
        runtime=runtime2,
        socket_path=sock,
        system_prompt="WRITE",
        voice_prompt=_ALOUD,
    ) as handles:
        wait_until(
            lambda: (
                len(fake.commands("message.dispatch")) == 1
                and not handles.router.snapshot().active_sessions
            )
        )
        recovered = fake.commands("message.dispatch")[0]
        assert recovered["context"] == _CONTEXT
        assert recovered["text"].startswith(f"{_ALOUD}\n\n")
        assert _say(fake, recovered["threadId"], "Heard you.")["outcome"] == "completed"
        assert _sent(adapter) == ["Heard you."]


def test_partial_delivery_counts_complete_delivered_sentences(
    fake: FakeT3, tmp_path: Path
) -> None:
    from agentkit.chat._voice_connector import CallChat

    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]

        def send_with_limit(limit: int) -> Any:
            chat_sender = CallChat(max_chars=limit)
            sent_count = 0

            def send_part(_part: str) -> None:
                nonlocal sent_count
                sent_count += 1
                if sent_count > 1:
                    raise OSError("chat dropped")

            def on_send(_project: str, _key: str, text: str) -> str:
                return chat_sender.send(text, send_part)

            return on_send

        adapter.on_send = send_with_limit(10)
        report_two = _say(fake, thread_id, "One.", "Two.", "Three.")
        assert "chat dropped" in report_two.pop("error")
        assert report_two == {"outcome": "error", "spokenSentenceCount": 2}

        adapter.on_send = send_with_limit(6)
        report_zero = _say(fake, thread_id, "Hello world.", "Second.")
        assert "chat dropped" in report_zero.pop("error")
        assert report_zero == {"outcome": "error", "spokenSentenceCount": 0}


def test_delivery_unknown_reports_confirmed_earlier_sentences(
    fake: FakeT3, tmp_path: Path
) -> None:
    from agentkit.chat._voice_connector import CallChat

    with _meeting(fake, tmp_path) as (_, router, adapter):
        thread_id = _hear(fake, router, "hello")["threadId"]
        chat_sender = CallChat(max_chars=10)
        sent_count = 0

        def send_part(_part: str) -> None:
            nonlocal sent_count
            sent_count += 1
            if sent_count > 1:
                raise DeliveryUnknown(TimeoutError("uncertain second part"))

        def on_send(_p: str, _k: str, text: str) -> None:
            chat_sender.send(text, send_part)

        adapter.on_send = on_send
        report = _say(fake, thread_id, "One.", "Two.", "Three.")
        assert "Do not send it again" in report.pop("error")
        assert report == {"outcome": "error", "spokenSentenceCount": 2}


def test_recovered_preliminary_ids_cached_for_subsequent_final(
    fake: FakeT3, tmp_path: Path
) -> None:
    fake.has_calls = True
    data_dir = tmp_path / "restart-window-data"
    runtime1 = make_t3_runtime(fake, system_prompt="WRITE", reply_hint="HINT")
    with (
        chat(data_dir, RecordingAdapter(), runtime1) as (_, router1),
        T3Voice(router1, runtime1, prompt=_ALOUD, reconnect_delays=(0.0,)),
    ):
        first_id, _ = _hear_part(fake, router1, "u-win", "preliminary")
        thread_id = fake.commands("message.dispatch")[-1]["threadId"]

    runtime2 = make_t3_runtime(fake, system_prompt="WRITE", reply_hint="HINT")
    with (
        chat(data_dir, RecordingAdapter(), runtime2, recover=False) as (_, router2),
        T3Voice(router2, runtime2, prompt=_ALOUD, reconnect_delays=(0.0,)),
    ):
        second_id, voice_two = _hear_part(fake, router2, "u-win", "preliminary")
        assert voice_two["precedingMessageIds"] == [first_id]
        fake.messages[thread_id] = []
        _, voice_final = _hear_part(fake, router2, "u-win", "final")
        assert voice_final["precedingMessageIds"] == [first_id, second_id]


def test_preliminary_parts_survive_small_prompt_cache_and_bridge_restart(
    fake: FakeT3, tmp_path: Path
) -> None:
    fake.has_calls = True
    data_dir = tmp_path / "restart-data"
    runtime1 = make_t3_runtime(
        fake, system_prompt="WRITE", reply_hint="HINT", prompt_cache_cap=1
    )
    adapter1 = RecordingAdapter()
    with (
        chat(data_dir, adapter1, runtime1) as (_, router1),
        T3Voice(router1, runtime1, prompt=_ALOUD, reconnect_delays=(0.0,)),
    ):
        first_a, _ = _hear_part(fake, router1, "u-a", "preliminary")
        first_b, _ = _hear_part(fake, router1, "u-b", "preliminary")
        _, voice_b = _hear_part(fake, router1, "u-b", "final")
        assert voice_b["precedingMessageIds"] == [first_b]

        fake.failures[DISPATCH_TAG] = [
            {
                "_tag": "OrchestrationV2DispatchCommandError",
                "commandId": "c-fail",
                "commandType": "message.dispatch",
                "message": "Temporary disconnect",
            }
        ]
        with pytest.raises(RuntimeError, match="Temporary disconnect"):
            _hear_part(fake, router1, "u-a", "final")
        dispatches_before_restart = len(fake.commands("message.dispatch"))

    runtime2 = make_t3_runtime(
        fake, system_prompt="WRITE", reply_hint="HINT", prompt_cache_cap=1
    )
    adapter2 = RecordingAdapter()
    with (
        chat(data_dir, adapter2, runtime2, recover=False) as (core2, router2),
        T3Voice(router2, runtime2, prompt=_ALOUD, reconnect_delays=(0.0,)),
    ):
        thread = core2.find_thread_by_key("p1", "k1")
        assert thread is not None
        router2.wake(thread.id, sync=True)
        assert len(fake.commands("message.dispatch")) == dispatches_before_restart + 1
        _, recovered_voice = _last_voice(fake)
        assert recovered_voice["utteranceId"] == "u-a"
        assert recovered_voice["chunkRole"] == "final"
        assert recovered_voice["precedingMessageIds"] == [first_a]
