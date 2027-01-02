"""Lifecycle, clip draining, close retry, and shutdown tests for meetings."""

from __future__ import annotations

import subprocess
import threading
import time
import urllib.request
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee, ended, receiver, speech
from support.audio import fake_ffmpeg_m4a
from support.chat import HearingRuntime, chat

from agentkit.chat._core import Core
from agentkit.chat._meeting_attendee import AttendeeClient
from agentkit.chat._router import Router
from agentkit.chat._types import AttachmentRejected
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.testing import MockRuntime

URL = "https://meet.google.com/abc-defg-hij"


@contextmanager
def meeting(
    data_dir: Path,
    attendee: FakeAttendee,
    runtime: MockRuntime,
    *,
    voice_config: VoiceSegmenterConfig | None = None,
) -> Generator[tuple[MeetingAdapter, Core, Router]]:
    adapter = MeetingAdapter(
        client=AttendeeClient(base_url=attendee.base_url, api_key="att-secret"),
        webhook_url="https://meet.example.com/hook",
        websocket_url="wss://meet.example.com/ws",
        max_message_chars=10,
        voice_config=voice_config,
    )
    with chat(data_dir, adapter, runtime) as (core, router):
        adapter.bind(router)
        yield adapter, core, router


def texts(core: Core, bot_id: str = "bot_1") -> list[str]:
    return [msg.text for msg in core.list_messages("meeting", bot_id)]


def test_flush_all_waits_for_closing_meeting_to_save_final_clip_and_close(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoding_started = threading.Event()
    release_encode = threading.Event()
    flush_done = threading.Event()

    def slow_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        encoding_started.set()
        assert release_encode.wait(5)
        return fake_ffmpeg_m4a(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", slow_ffmpeg)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        closer = threading.Thread(
            target=adapter.handle_webhook, args=(ended(),), daemon=True
        )
        closer.start()
        try:
            assert encoding_started.wait(2)
            flusher = threading.Thread(
                target=lambda: (adapter.flush_all(), flush_done.set()), daemon=True
            )
            flusher.start()
            assert not flush_done.wait(0.15)
            release_encode.set()
            assert flush_done.wait(2)
            flusher.join(2)
        finally:
            release_encode.set()
            closer.join(2)
        assert any("[voice]" in text for text in texts(core))
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


def test_close_retry_succeeds_after_store_or_close_error(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    runtime = HearingRuntime()
    with meeting(tmp_path / "data", attendee, runtime) as (adapter, core, router):
        sid = runtime.start("SYS")
        adapter.join_meeting(URL, session_id=sid)
        adapter.handle_audio_frame(speech())

        real_ingest = router.ingest_message
        fail_ingest = True

        def flaky_ingest(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_ingest
            if fail_ingest:
                fail_ingest = False
                raise OSError("temporary store failure")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", flaky_ingest)
        with pytest.raises(OSError, match="temporary store failure"):
            adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        real_on_close = core.on_close
        fail_close = True

        def flaky_close(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_close
            if fail_close:
                fail_close = False
                raise OSError("temporary close failure")
            return real_on_close(*args, **kwargs)

        monkeypatch.setattr(core, "on_close", flaky_close)
        with pytest.raises(OSError, match="temporary close failure"):
            adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        adapter.handle_webhook(ended("bot_1", state="fatal_error"))

        stored = texts(core, "bot_1")
        assert sum("[voice]" in text for text in stored) == 1
        assert sum("[meeting] Bot failed" in text for text in stored) == 1
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"
        assert adapter.join_meeting(URL, session_id=sid)["bot_id"] == "bot_2"


def test_rejected_attachment_and_wake_error_do_not_starve_or_lose_clips(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        router,
    ):
        adapter.join_meeting(URL)
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_alice", "bot_1"))
        adapter.handle_audio_frame(speech("p_carol", "bot_1"))
        adapter.handle_audio_frame(speech("p_bob", "bot_2"))

        real_ingest = router.ingest_message
        real_wake = router.wake
        wake_calls = 0

        def ingest_with_rejected_alice(
            project: str, key: str, text: str, *args: Any, **kwargs: Any
        ) -> Any:
            if key == "bot_1" and "p_alice" in text:
                raise AttachmentRejected("attachment too large")
            return real_ingest(project, key, text, *args, **kwargs)

        def flaky_wake(*args: Any, **kwargs: Any) -> None:
            nonlocal wake_calls
            wake_calls += 1
            if wake_calls == 1:
                raise OSError("temporary wake failure")
            real_wake(*args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", ingest_with_rejected_alice)
        adapter.handle_webhook(ended("bot_1"))
        monkeypatch.setattr(router, "wake", flaky_wake)
        adapter.tick(now=time.monotonic() + 10.0)
        adapter.tick(now=time.monotonic() + 20.0)

        bot1 = core.find_thread_by_key("meeting", "bot_1")
        assert bot1 is not None and bot1.status == "done"
        assert sum("p_carol" in text for text in texts(core, "bot_1")) == 1
        assert wake_calls == 2
        assert sum("[voice]" in text for text in texts(core, "bot_2")) == 1

        adapter.handle_audio_frame(speech("p_bad", "bot_2"))
        adapter.handle_audio_frame(speech("p_good", "bot_2"))

        def fail_bad_speaker(
            project: str, key: str, text: str, *args: Any, **kwargs: Any
        ) -> Any:
            if "p_bad" in text:
                raise UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates")
            return real_ingest(project, key, text, *args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", fail_bad_speaker)
        for offset in (30.0, 40.0):
            adapter.tick(now=time.monotonic() + offset)
        adapter.handle_webhook(ended("bot_2"))
        bot2 = core.find_thread_by_key("meeting", "bot_2")
        assert bot2 is not None and bot2.status == "done"
        assert sum("p_good" in text for text in texts(core, "bot_2")) == 1


def test_close_error_after_store_marks_done_prevents_reopening(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        _router,
    ):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_alice", "bot_1"))
        real_on_close = core.on_close

        def fail_after_save(project: str, key: str) -> bool:
            real_on_close(project, key)
            raise OSError("directory sync failed")

        monkeypatch.setattr(core, "on_close", fail_after_save)
        with pytest.raises(OSError, match="directory sync failed"):
            adapter.handle_webhook(ended("bot_1"))

        adapter.handle_webhook(
            {
                "trigger": "chat_messages.update",
                "bot_id": "bot_1",
                "data": {"id": "c1", "sender_name": "Alice", "text": "late msg"},
            }
        )
        bot1 = core.find_thread_by_key("meeting", "bot_1")
        assert bot1 is not None and bot1.status == "done"
        assert not any("late msg" in text for text in texts(core, "bot_1"))


def test_flush_all_flushes_other_meetings_and_propagates_failure(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        router,
    ):
        adapter.join_meeting(URL)
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_alice", "bot_1"))
        adapter.handle_audio_frame(speech("p_carol", "bot_1"))
        adapter.handle_audio_frame(speech("p_bob", "bot_2"))
        real_ingest = router.ingest_message
        bob_failed_once = False

        def flaky_ingest(
            project: str, key: str, text: str, *args: Any, **kwargs: Any
        ) -> Any:
            nonlocal bob_failed_once
            if key == "bot_1" and "p_alice" in text:
                raise OSError("disk full")
            if key == "bot_2" and not bob_failed_once:
                bob_failed_once = True
                raise OSError("transient glitch")
            return real_ingest(project, key, text, *args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", flaky_ingest)
        with pytest.raises(OSError, match="disk full"):
            adapter.flush_all()

        assert sum("p_carol" in text for text in texts(core, "bot_1")) == 1
        assert sum("[voice]" in text for text in texts(core, "bot_2")) == 1


def test_flush_drains_clip_requeued_after_concurrent_close_failure(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    close_started, allow_close_fail = threading.Event(), threading.Event()
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        router,
    ):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_alice", "bot_1"))
        real_ingest = router.ingest_message
        fail_once = True

        def fail_in_close(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_once
            if fail_once:
                fail_once = False
                close_started.set()
                assert allow_close_fail.wait(5)
                raise OSError("transient close error")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", fail_in_close)
        close_errors: list[Exception] = []

        def run_close() -> None:
            try:
                adapter.handle_webhook(ended("bot_1"))
            except OSError as exc:
                close_errors.append(exc)

        closer = threading.Thread(target=run_close, daemon=True)
        closer.start()
        assert close_started.wait(2)
        flusher = threading.Thread(target=adapter.flush_all, daemon=True)
        flusher.start()
        time.sleep(0.05)
        allow_close_fail.set()
        closer.join(5)
        flusher.join(5)

        assert len(close_errors) == 1
        assert sum("[voice]" in text for text in texts(core, "bot_1")) == 1


def test_receiver_close_waits_for_active_webhook(sock_dir: Path) -> None:
    entered, release, closed = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    status: list[int] = []

    def slow_hook(_payload: Mapping[str, Any]) -> None:
        entered.set()
        assert release.wait(5)

    server = receiver(sock_dir / "m.sock", on_webhook=slow_hook)
    url = f"http://127.0.0.1:{server.webhook_port}/hook?token=tok"

    def post() -> None:
        with urllib.request.urlopen(url, data=b"{}", timeout=5) as resp:
            status.append(resp.status)

    poster = threading.Thread(target=post, daemon=True)
    poster.start()
    try:
        assert entered.wait(2)
        closer = threading.Thread(
            target=lambda: (server.close(), closed.set()), daemon=True
        )
        closer.start()
        assert not closed.wait(0.7)
        release.set()
        assert closed.wait(2)
        closer.join(2)
    finally:
        release.set()
        poster.join(2)
        if not closed.is_set():
            server.close()
    assert status == [200]


def test_concurrent_close_webhook_takes_over_when_first_attempt_fails(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    first_entered, release_first, second_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    first_errors: list[Exception] = []
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        router,
    ):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        real_ingest = router.ingest_message
        fail_once = True

        def fail_first_ingest(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_once
            if fail_once:
                fail_once = False
                first_entered.set()
                assert release_first.wait(5)
                raise OSError("first close failed")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(router, "ingest_message", fail_first_ingest)

        def run_first() -> None:
            try:
                adapter.handle_webhook(ended())
            except OSError as exc:
                first_errors.append(exc)

        t1 = threading.Thread(target=run_first, daemon=True)
        t2 = threading.Thread(
            target=lambda: (adapter.handle_webhook(ended()), second_done.set()),
            daemon=True,
        )
        t1.start()
        try:
            assert first_entered.wait(2)
            t2.start()
            assert not second_done.wait(0.15)
            release_first.set()
            assert second_done.wait(2)
        finally:
            release_first.set()
            t1.join(2)
            t2.join(2)
        assert len(first_errors) == 1
        assert sum("[voice]" in text for text in texts(core)) == 1
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


def test_flush_error_before_close_does_not_leave_meeting_stuck_closing(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (adapter, core, _):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech())
        seg = adapter._meetings["bot_1"].segmenter
        real_flush = seg.flush_all
        fail_once = True

        def flaky_flush() -> list[Any]:
            nonlocal fail_once
            if fail_once:
                fail_once = False
                raise RuntimeError("flush boom")
            return real_flush()

        monkeypatch.setattr(seg, "flush_all", flaky_flush)
        with pytest.raises(RuntimeError, match="flush boom"):
            adapter.handle_webhook(ended())
        adapter.handle_webhook(ended())
        closed = core.find_thread_by_key("meeting", "bot_1")
        assert closed is not None and closed.status == "done"


def test_wake_retry_does_not_reencode_or_reingest_saved_clip(
    tmp_path: Path, attendee: FakeAttendee, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode_calls = 0

    def encode_once_then_fail(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal encode_calls
        encode_calls += 1
        if encode_calls == 1:
            return fake_ffmpeg_m4a(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 1, b"", b"ffmpeg broke")

    monkeypatch.setattr(subprocess, "run", encode_once_then_fail)
    with meeting(tmp_path / "data", attendee, HearingRuntime()) as (
        adapter,
        core,
        router,
    ):
        adapter.join_meeting(URL)
        adapter.handle_audio_frame(speech("p_alice", "bot_1"))
        real_ingest = router.ingest_message
        real_wake = router.wake
        ingest_calls = 0
        wake_calls = 0

        def reject_wav_on_retry(*args: Any, **kwargs: Any) -> Any:
            nonlocal ingest_calls
            ingest_calls += 1
            if ingest_calls > 1:
                raise AttachmentRejected("WAV attachment exceeds runtime limit")
            return real_ingest(*args, **kwargs)

        def fail_first_wake(thread_id: str, **kwargs: Any) -> None:
            nonlocal wake_calls
            wake_calls += 1
            if wake_calls == 1:
                raise OSError("temporary wake failure")
            real_wake(thread_id, **kwargs)

        monkeypatch.setattr(router, "ingest_message", reject_wav_on_retry)
        monkeypatch.setattr(router, "wake", fail_first_wake)

        adapter.tick(now=time.monotonic() + 10.0)
        adapter.tick(now=time.monotonic() + 20.0)

        assert encode_calls == 1
        assert ingest_calls == 1
        assert wake_calls == 2
        assert sum("[voice]" in text for text in texts(core, "bot_1")) == 1


def test_receiver_close_waits_for_active_control_rpc_even_if_unlink_fails(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.chat._rpc import UnixRpcServer, send_command

    entered, release, unlinked, rpc_closed, closed = (
        threading.Event() for _ in range(5)
    )
    control_results: list[dict[str, Any]] = []
    close_errors: list[Exception] = []

    def slow_control(session_id: str, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        assert release.wait(5)
        return {"ok": True, "session_id": session_id, "cmd": cmd, "args": args}

    real_unlink, real_close = UnixRpcServer._unlink_own_socket, UnixRpcServer.close

    def failing_unlink(self: UnixRpcServer) -> None:
        real_unlink(self)
        unlinked.set()
        raise OSError("unlink permission denied")

    def track_close(self: UnixRpcServer) -> None:
        try:
            real_close(self)
        finally:
            rpc_closed.set()

    monkeypatch.setattr(UnixRpcServer, "_unlink_own_socket", failing_unlink)
    monkeypatch.setattr(UnixRpcServer, "close", track_close)

    sock_path = sock_dir / "control.sock"
    server = receiver(sock_path, on_control=slow_control)

    def call_control() -> None:
        control_results.append(send_command(sock_path, "sess-1", "join", {}))

    caller = threading.Thread(target=call_control, daemon=True)
    caller.start()
    try:
        assert entered.wait(2)

        def run_close() -> None:
            try:
                server.close()
            except OSError as exc:
                close_errors.append(exc)
            finally:
                closed.set()

        closer = threading.Thread(target=run_close, daemon=True)
        closer.start()
        assert unlinked.wait(2)
        assert not rpc_closed.wait(0.25)
        release.set()
        assert rpc_closed.wait(2) and closed.wait(2)
        closer.join(2)
    finally:
        release.set()
        caller.join(2)
        if not closed.is_set():
            monkeypatch.undo()
            server.close()

    assert control_results == [
        {"ok": True, "session_id": "sess-1", "cmd": "join", "args": {}}
    ]
    assert len(close_errors) == 1
    assert "unlink permission denied" in str(close_errors[0])
