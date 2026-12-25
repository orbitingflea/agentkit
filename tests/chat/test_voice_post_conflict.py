"""Tests for orthogonal `blocks_post=False` semantics and live-voice adapters."""

from __future__ import annotations

import array
import base64
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, wait_until
from support.discord_voice_harness import running_voice

from agentkit.chat import MockRuntime, PostConflict
from agentkit.chat._attachments import Attachment
from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat._zoom_web_dom import ZoomChatMessage, ZoomPageState
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.testing import RecordingAdapter
from agentkit.chat.zoom_web import ZoomWebAdapter


def _tone_pcm(duration_ms: int, *, amp: int = 3000, rate: int = 16_000) -> bytes:
    count = round(duration_ms * rate / 1000.0)
    samples = array.array(
        "h",
        (
            int(amp * math.sin(2.0 * math.pi * 440.0 * idx / rate))
            for idx in range(count)
        ),
    )
    return samples.tobytes()


class _StubAttendeeClient(AttendeeClient):
    def __init__(self) -> None:
        self.sent_chats: list[tuple[str, str]] = []

    def create_bot(self, meeting_url: str, **kwargs: Any) -> dict[str, Any]:
        del meeting_url, kwargs
        return {"id": "bot_1"}

    def send_chat_message(self, bot_id: str, message: str) -> dict[str, Any]:
        self.sent_chats.append((bot_id, message))
        return {"id": f"sent_{len(self.sent_chats)}"}


class _StubZoomDom:
    def __init__(self, state: ZoomPageState) -> None:
        self.state = state
        self.sent: list[str] = []

    def poll_state(self) -> ZoomPageState:
        return self.state

    def open_chat(self) -> bool:
        return True

    def send_chat(self, text: str) -> None:
        self.sent.append(text)

    def close(self) -> None:
        pass


def test_blocks_post_false_wakes_reopens_persists_and_preserves_unread(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    clip_ids: list[str] = []
    posted_ids: list[str] = []

    class InTurnReplyRuntime(MockRuntime):
        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            del files
            super().turn(session_id, input_text, env)
            if len(self.calls) == 1:
                msgs = core.list_messages("p1", "k1")
                assert len(msgs) == 2  # passive history + first non-blocking msg
                clip1 = msgs[1]
                assert clip1.addressed is True and clip1.blocks_post is False
                clip_ids.append(clip1.id)
                # Second text-only blocks_post=False message arrives mid-turn.
                router.ingest_message("p1", "k1", "clip 2", blocks_post=False)
                msgs = core.list_messages("p1", "k1")
                assert msgs[-1].addressed is True and msgs[-1].blocks_post is False
                clip_ids.append(msgs[-1].id)
                # Posting after clip 1 succeeds and must not swallow unread clip 2.
                posted_ids.append(
                    router.post_for("p1", tid, session_id, "Reply 1", after=clip1.id)
                )

    runtime = InTurnReplyRuntime()
    with chat(data_dir, RecordingAdapter(), runtime) as (core, router):
        # Truly passive message stays silent and does not wake or block posts.
        router.ingest_message("p1", "k1", "backfill", addressed=False)
        assert runtime.calls == []

        # Mark done; passive message must NOT reopen.
        core.update_thread("p1", "k1", status="done")
        router.ingest_message("p1", "k1", "still passive", addressed=False)
        reloaded = core.find_thread_by_key("p1", "k1")
        assert reloaded is not None and reloaded.status == "done"

        # Invalid type fails fast.
        with pytest.raises(TypeError, match="blocks_post must be a bool"):
            core.receive("p1", "k1", "bad", blocks_post=cast(Any, "no"))

    data_dir2 = tmp_path / "data2"
    with chat(data_dir2, RecordingAdapter(), runtime) as (core, router):
        router.ingest_message("p1", "k1", "passive history", addressed=False)
        found = core.find_thread_by_key("p1", "k1")
        assert found is not None
        tid = found.id
        core.update_thread("p1", "k1", status="done")

        # Non-blocking addressed message reopens done thread and wakes turn 1.
        router.on_message("p1", "k1", "clip 1", blocks_post=False)
        wait_until(lambda: len(runtime.calls) >= 2)
        reopened = core.find_thread_by_key("p1", "k1")
        assert reopened is not None and reopened.status == "open"
        assert len(posted_ids) == 1
        assert clip_ids[1] in runtime.calls[1][1]

        # Competing agent post after clip 1 still raises PostConflict.
        sid = runtime.calls[0][0]
        other_id = core.post("p1", "k1", "Other agent", author_id="other-sid")
        with pytest.raises(PostConflict):
            router.post_for("p1", tid, sid, "Late reply", after=clip_ids[0])

        # Normal addressed blocking message still raises PostConflict.
        router.ingest_message("p1", "k1", "typed chat")
        with pytest.raises(PostConflict):
            router.post_for("p1", tid, sid, "Stale reply", after=other_id)

        # Verify JSONL persistence: blocks_post written only when False.
        log_path = data_dir2 / "p1" / "threads" / f"{tid}.jsonl"
        records = [json.loads(line) for line in log_path.read_text().splitlines()]
        by_text = {r["text"]: r for r in records if r["op"] == "add"}
        assert by_text["passive history"].get("addressed") is False
        assert "blocks_post" not in by_text["passive history"]
        assert "addressed" not in by_text["clip 1"]
        assert by_text["clip 1"].get("blocks_post") is False
        assert "blocks_post" not in by_text["typed chat"]

    # Reload from disk and confirm blocks_post round-trips accurately.
    with chat(data_dir2, RecordingAdapter(), MockRuntime()) as (core2, _):
        by_text_msgs = {m.text: m for m in core2.list_messages("p1", "k1")}
        assert by_text_msgs["passive history"].addressed is False
        assert by_text_msgs["passive history"].blocks_post is True
        assert by_text_msgs["clip 1"].addressed is True
        assert by_text_msgs["clip 1"].blocks_post is False
        assert by_text_msgs["typed chat"].addressed is True
        assert by_text_msgs["typed chat"].blocks_post is True


def test_meeting_continuous_audio_avoids_post_conflict_and_preserves_unread(
    tmp_path: Path,
) -> None:
    client = _StubAttendeeClient()
    adapter = MeetingAdapter(
        client=client,
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        voice_config=VoiceSegmenterConfig(
            min_speech_s=0.3,
            pause_check_s=0.25,
            silence_commit_s=0.5,
        ),
    )

    def emit_clip(speaker_uuid: str) -> None:
        pcm = base64.b64encode(_tone_pcm(600)).decode("ascii")
        adapter.handle_audio_frame(
            {
                "bot_id": "bot_1",
                "trigger": "realtime_audio.per_participant",
                "data": {
                    "chunk": pcm,
                    "participant_uuid": speaker_uuid,
                    "sample_rate": 16_000,
                },
            }
        )
        adapter.tick(now=time.monotonic() + 5.0)

    posted_ids: list[str] = []
    clip_ids: list[str] = []

    class InTurnReplyRuntime(MockRuntime):
        max_file_bytes = 10_000_000

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            del files
            super().turn(session_id, input_text, env)
            if len(self.calls) == 1:
                [clip1] = core_ref.list_messages("meeting", "bot_1")
                assert clip1.addressed is True and clip1.blocks_post is False
                clip_ids.append(clip1.id)
                emit_clip("u_bob")
                msgs = core_ref.list_messages("meeting", "bot_1")
                assert len(msgs) == 2
                assert msgs[1].addressed is True and msgs[1].blocks_post is False
                clip_ids.append(msgs[1].id)
                reply_id = router_ref.post_for(
                    "meeting",
                    thread_ref.id,
                    session_id,
                    "Answering Alice.",
                    after=clip1.id,
                )
                posted_ids.append(reply_id)

    runtime = InTurnReplyRuntime()
    sid = runtime.start("existing")
    with chat(tmp_path / "data", adapter, runtime, system_prompt="SYS") as (
        core_ref,
        router_ref,
    ):
        adapter.bind(router_ref)
        adapter.join_meeting("https://meet.google.com/abc-defg-hij", session_id=sid)
        found = core_ref.find_thread_by_key("meeting", "bot_1")
        assert found is not None
        thread_ref = found

        emit_clip("u_alice")
        wait_until(lambda: len(runtime.calls) >= 2)
        assert len(posted_ids) == 1
        assert client.sent_chats[-1] == ("bot_1", "Answering Alice.")
        assert len(clip_ids) == 2
        assert clip_ids[1] in runtime.calls[1][1]

        other_id = core_ref.post(
            "meeting", "bot_1", "Other agent.", author_id="other-sid"
        )
        with pytest.raises(PostConflict):
            router_ref.post_for(
                "meeting", thread_ref.id, sid, "Duplicate", after=clip_ids[0]
            )

        adapter.handle_webhook(
            {
                "bot_id": "bot_1",
                "trigger": "chat_messages.update",
                "data": {"id": "chat_1", "sender_name": "Carol", "text": "Wait!"},
            }
        )
        wait_until(
            lambda: any(
                "Wait!" in m.text for m in core_ref.list_messages("meeting", "bot_1")
            )
        )
        with pytest.raises(PostConflict):
            router_ref.post_for(
                "meeting", thread_ref.id, sid, "Stale reply", after=other_id
            )


def test_discord_voice_continuous_clips_avoid_post_conflict_while_chat_conflicts(
    tmp_path: Path,
) -> None:
    with running_voice(tmp_path) as h:
        voice = h.join()
        voice.say(h.alice)
        h.now += 2
        wait_until(lambda: len(h.runtime.calls) == 1)

        voice.say(h.bob)
        h.now += 2
        wait_until(lambda: len(h.runtime.calls) == 2)
        msgs = h.core.list_messages(h.project, h.key)
        assert len(msgs) == 2
        assert all(m.addressed is True and m.blocks_post is False for m in msgs)
        assert msgs[1].id in h.runtime.calls[1][1]

        agent = h.router.session(h.runtime.calls[0][0])
        assert agent is not None
        assert agent.post("Answering Alice.", after=msgs[0].id)
        assert h.channel.texts == ["Answering Alice."]

        other_id = h.core.post(h.project, h.key, "Other agent.", author_id="other-sid")
        with pytest.raises(PostConflict):
            agent.post("Duplicate reply.", after=msgs[0].id)

        h.fire("typed interruption", mention=True)
        wait_until(
            lambda: any(
                "typed interruption" in m.text
                for m in h.core.list_messages(h.project, h.key)
            )
        )
        with pytest.raises(PostConflict):
            agent.post("Stale reply.", after=other_id)


def test_zoom_web_voice_clip_is_non_blocking_while_history_stays_passive(
    tmp_path: Path,
) -> None:
    now = [100.0]
    dom = _StubZoomDom(
        ZoomPageState(
            in_meeting=True,
            title="Sync",
            active_speaker="Alice",
            chat_messages=(ZoomChatMessage(id="h1", sender="Alice", text="old chat"),),
            chat_input_ready=True,
        )
    )
    seg_cfg = VoiceSegmenterConfig(
        min_speech_s=0.2,
        pause_check_s=0.2,
        silence_commit_s=0.3,
    )
    adapter = ZoomWebAdapter(
        dom=dom,
        meeting_key="zoom-1",
        meeting_title="Sync",
        segmenter_config=seg_cfg,
        clock=lambda: now[0],
    )

    class AudioRuntime(MockRuntime):
        max_file_bytes = 10_000_000

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            del files
            super().turn(session_id, input_text, env)

    runtime = AudioRuntime()
    with chat(tmp_path / "data", adapter, runtime) as (core, router):
        adapter.bind(router)
        adapter.poll_once()
        assert runtime.calls == []

        silence = b"\x00\x00" * 8_000
        now[0] += 0.4
        adapter.push_audio_pcm(_tone_pcm(300))
        now[0] += 0.5
        adapter.push_audio_pcm(silence)
        wait_until(lambda: len(runtime.calls) == 1)

        dom.state = ZoomPageState(
            in_meeting=True,
            title="Sync",
            active_speaker="Bob",
            chat_messages=dom.state.chat_messages,
            chat_input_ready=True,
        )
        adapter.poll_once()
        now[0] += 0.4
        adapter.push_audio_pcm(_tone_pcm(300))
        now[0] += 0.5
        adapter.push_audio_pcm(silence)
        wait_until(lambda: len(runtime.calls) == 2)

        msgs = core.list_messages("zoom-web", "zoom-1")
        assert [m.addressed for m in msgs] == [False, True, True]
        assert [m.blocks_post for m in msgs] == [True, False, False]

        found = core.find_thread_by_key("zoom-web", "zoom-1")
        assert found is not None
        sid = runtime.calls[0][0]
        reply_id = router.post_for(
            "zoom-web", found.id, sid, "Answering Alice.", after=msgs[1].id
        )
        assert dom.sent == ["Answering Alice."]

        dom.state = ZoomPageState(
            in_meeting=True,
            title="Sync",
            active_speaker="Carol",
            chat_messages=(
                ZoomChatMessage(id="h1", sender="Alice", text="old chat"),
                ZoomChatMessage(id="c2", sender="Carol", text="Hold on"),
            ),
            chat_input_ready=True,
        )
        adapter.poll_once()
        wait_until(
            lambda: any(
                "Hold on" in m.text for m in core.list_messages("zoom-web", "zoom-1")
            )
        )
        with pytest.raises(PostConflict):
            router.post_for("zoom-web", found.id, sid, "Stale", after=reply_id)
