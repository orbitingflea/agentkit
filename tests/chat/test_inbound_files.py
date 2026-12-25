"""Tests for user attachments on their way from a frontend through Router to a runtime."""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, wait_until
from support.t3_server import UPLOAD_URL_TAG, FakeT3, make_t3_runtime

from agentkit.chat import MockRuntime, SessionInvalidError, _attachments
from agentkit.chat._attachments import Attachment
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


class FileRuntime(MockRuntime):
    max_file_bytes = 8

    def __init__(self) -> None:
        super().__init__()
        self.received: list[list[tuple[str, bytes]]] = []
        self.invalid_turns = 0

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        super().turn(session_id, input_text, env)
        self.received.append([(name, fp.read()) for name, fp in files])
        if self.invalid_turns:
            self.invalid_turns -= 1
            raise SessionInvalidError("gone")


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def test_t3_turn_carries_files_as_they_were_on_arrival(
    fake: FakeT3, tmp_path: Path
) -> None:
    voice = _write(tmp_path / "in/voice.wav", b"RIFF-voice")
    photo = _write(tmp_path / "in/photo.png", b"PNG-photo")
    data_dir = tmp_path / "data"
    with chat(data_dir, RecordingAdapter(), make_t3_runtime(fake)) as (core, router):
        got = router.ingest_message("p1", "k1", "listen", files=[voice, photo])
        Path(voice).unlink()
        _write(Path(photo), b"replaced")
        router.dispatch_ingested(got)
        assert core.list_messages("p1", "k1")[0].files == ("voice.wav", "photo.png")

    (sent,) = fake.commands("message.dispatch")
    wav, png = sent["attachments"]
    assert (wav["type"], wav["name"], wav["sizeBytes"]) == ("file", "voice.wav", 10)
    assert (png["type"], png["name"], png["mimeType"]) == (
        "image",
        "photo.png",
        "image/png",
    )
    assert fake.uploads == {wav["id"]: b"RIFF-voice", png["id"]: b"PNG-photo"}
    (log,) = data_dir.glob("p1/threads/*.jsonl")
    assert str(tmp_path) not in log.read_text()


def test_upload_retry_sends_one_message_without_repeating_done_uploads(
    fake: FakeT3, tmp_path: Path
) -> None:
    files = [_write(tmp_path / "in" / n, n.encode()) for n in ("a.txt", "b.txt")]
    fake.upload_statuses = [204, 503]
    with chat(tmp_path / "data", RecordingAdapter(), make_t3_runtime(fake)) as (_, r):
        r.on_message("p1", "k1", "read", files=files)

    (sent,) = fake.commands("message.dispatch")
    assert [fake.uploads[a["id"]] for a in sent["attachments"]] == [b"a.txt", b"b.txt"]
    minted = [p["name"] for tag, p in fake.requests if tag == UPLOAD_URL_TAG]
    assert minted == ["a.txt", "b.txt", "b.txt"]


@pytest.mark.parametrize(
    ("runtime", "data", "error"),
    [
        (MockRuntime(), b"x", "Runtime does not support file attachments"),
        (FileRuntime(), b"", "size must be 1 to 8 bytes"),
        (FileRuntime(), b"123456789", "size must be 1 to 8 bytes"),
    ],
)
def test_refused_file_stores_nothing(
    tmp_path: Path, runtime: MockRuntime, data: bytes, error: str
) -> None:
    path = _write(tmp_path / "in/a.bin", data)
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        with pytest.raises(ValueError, match=error):
            router.on_message("p1", "k1", "hi", files=[path])
        assert core.find_thread_by_key("p1", "k1") is None
        assert runtime.calls == []


def test_rebuilt_session_gets_same_named_files_again(tmp_path: Path) -> None:
    files = [_write(tmp_path / d / "a.txt", d.encode()) for d in ("one", "two")]
    runtime = FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (_, router):
        router.on_message("p1", "k1", "warm up")
        runtime.invalid_turns = 1
        router.on_message("p1", "k1", "compare", files=files)
        router.on_message("p1", "k1", "thanks")

    pair = [("a.txt", b"one"), ("a.txt", b"two")]
    assert runtime.received == [[], pair, pair, []]


def test_each_upload_has_its_own_deadline(fake: FakeT3, tmp_path: Path) -> None:
    files = [_write(tmp_path / "in" / n, b"x") for n in ("a.txt", "b.txt", "c.txt")]
    fake.upload_delay = 0.5
    runtime = make_t3_runtime(fake, timeout=1.2)
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (_, router):
        router.on_message("p1", "k1", "read", files=files)

    (sent,) = fake.commands("message.dispatch")
    assert len(sent["attachments"]) == 3


@pytest.mark.parametrize(
    ("name", "kind", "mime"),
    [
        ("a.WEBP", "image", "image/webp"),
        ("voice.wav", "file", "audio/wav"),
        ("photo.png.gz", "file", "application/octet-stream"),
    ],
)
def test_attachment_type_follows_last_suffix(
    fake: FakeT3, tmp_path: Path, name: str, kind: str, mime: str
) -> None:
    path = _write(tmp_path / "in" / name, b"x")
    with chat(tmp_path / "data", RecordingAdapter(), make_t3_runtime(fake)) as (_, r):
        r.on_message("p1", "k1", "read", files=[path])

    (sent,) = fake.commands("message.dispatch")
    (record,) = sent["attachments"]
    assert (record["type"], record["mimeType"]) == (kind, mime)


def test_file_passed_by_a_post_still_reaches_runtime(tmp_path: Path) -> None:
    path = _write(tmp_path / "in/a.txt", b"one")
    runtime = FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "start")
        thread, seen, *_ = core.receive("p1", "k1", "", addressed=False, files=[path])
        router.post_for("p1", thread.id, runtime.calls[-1][0], "noted", after=seen.id)
        router.on_message("p1", "k1", "now read it")

    assert runtime.received == [[], [("a.txt", b"one")]]
    assert f"[{seen.id}] [attachment] a.txt" in runtime.calls[-1][1]


def test_other_threads_are_usable_while_a_file_is_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path / "in/a.txt", b"one")
    copy, seen = shutil.copyfileobj, []
    with (
        chat(tmp_path / "data", RecordingAdapter(), FileRuntime()) as (core, router),
        ThreadPoolExecutor(1) as pool,
    ):
        router.on_message("p1", "other", "hi")

        def copy_while_reading(source: Any, target: Any) -> None:
            messages = pool.submit(core.list_messages, "p1", "other").result(5)
            seen.append(messages[0].text)
            copy(source, target)

        monkeypatch.setattr(_attachments.shutil, "copyfileobj", copy_while_reading)
        router.on_message("p1", "k1", "read", files=[path])

    assert seen == ["hi"]


def test_agent_files_are_not_sent_back_to_runtime(tmp_path: Path) -> None:
    report = _write(tmp_path / "in/report.txt", b"report")
    runtime = FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "start")
        core.post("p1", "k1", "done", files=[report])
        router.on_message("p1", "k1", "next")

    assert "done" in runtime.calls[-1][1]
    assert runtime.received == [[], []]


def test_t3_attachment_backlog_over_100_drains_in_bounded_turns(
    fake: FakeT3, tmp_path: Path
) -> None:
    with chat(tmp_path / "data", RecordingAdapter(), make_t3_runtime(fake)) as (
        _,
        router,
    ):
        for i in range(101):
            path = _write(tmp_path / f"in/clip-{i:03d}.wav", f"clip-{i}".encode())
            router.on_message("p1", "k1", f"clip {i}", addressed=False, files=[path])
        router.on_message("p1", "k1", "please summarize")
        router.on_message("p1", "k1", "text only follow-up")

    dispatches = fake.commands("message.dispatch")
    assert [len(d["attachments"]) for d in dispatches] == [100, 1, 0]
    uploaded = [fake.uploads[att["id"]] for d in dispatches for att in d["attachments"]]
    assert uploaded == [f"clip-{i}".encode() for i in range(101)]
    assert "clip 0" in dispatches[0]["text"]
    assert "clip 99" in dispatches[0]["text"]
    assert "clip 100" in dispatches[1]["text"]
    assert "please summarize" in dispatches[1]["text"]
    assert "text only follow-up" in dispatches[2]["text"]


def test_single_message_over_max_turn_files_is_rejected_on_ingest(
    tmp_path: Path,
) -> None:
    class CappedRuntime(FileRuntime):
        max_turn_files = 2

    files = [_write(tmp_path / f"in/f{i}.txt", b"x") for i in range(3)]
    runtime = CappedRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        with pytest.raises(ValueError, match="at most 2 files per turn"):
            router.on_message("p1", "k1", "too many", files=files)
        assert core.find_thread_by_key("p1", "k1") is None
        assert runtime.calls == []


def test_capped_drain_advances_cursor_per_batch_and_preserves_rebuild(
    tmp_path: Path,
) -> None:
    class CappedRuntime(FileRuntime):
        max_turn_files = 2

        def __init__(self) -> None:
            super().__init__()
            self.fail_on_call: int | None = None

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
                self.fail_on_call = None
                raise RuntimeError("transient outage")
            super().turn(session_id, input_text, env, files)

    runtime = CappedRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (_, router):
        router.on_message("p1", "k1", "warm up")
        for i in range(5):
            path = _write(tmp_path / f"in/a{i}.txt", f"d{i}".encode())
            router.ingest_message("p1", "k1", f"m{i}", files=[path])
        # Fail on the second capped batch (call index 2: after warm-up + batch 1).
        runtime.fail_on_call = 2
        thread = router.core.find_thread_by_key("p1", "k1")
        assert thread is not None
        with pytest.raises(RuntimeError, match="transient outage"):
            router.wake(thread.id, sync=True)
        # Batch 1 already advanced the cursor; adding one more message retries only from m2.
        path5 = _write(tmp_path / "in/a5.txt", b"d5")
        runtime.invalid_turns = 1
        router.on_message("p1", "k1", "m5", files=[path5])

    assert runtime.received == [
        [],
        [("a0.txt", b"d0"), ("a1.txt", b"d1")],
        [("a2.txt", b"d2"), ("a3.txt", b"d3")],
        [("a2.txt", b"d2"), ("a3.txt", b"d3")],
        [("a4.txt", b"d4"), ("a5.txt", b"d5")],
    ]


def test_rebuilt_capped_drain_keeps_own_posts_across_all_slices(
    tmp_path: Path,
) -> None:
    class CappedRuntime(FileRuntime):
        max_turn_files = 2

    runtime = CappedRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "initial")
        sid = runtime.calls[-1][0]
        for i in range(4):
            path = _write(tmp_path / f"in/p{i}.txt", f"p{i}".encode())
            core.receive("p1", "k1", f"passive {i}", addressed=False, files=[path])
            core.post("p1", "k1", f"agent reply {i}", author_id=sid)
        runtime.invalid_turns = 1
        router.on_message("p1", "k1", "final question")

    rebuilt_sid = runtime.calls[-1][0]
    assert rebuilt_sid != sid
    rebuilt_prompts = [
        text for call_sid, text, _ in runtime.calls if call_sid == rebuilt_sid
    ]
    assert len(rebuilt_prompts) == 2
    combined = "\n".join(rebuilt_prompts)
    for i in range(4):
        assert f"agent reply {i}" in combined
    assert "agent reply 2" in rebuilt_prompts[1]
    assert "agent reply 3" in rebuilt_prompts[1]
    assert "final question" in rebuilt_prompts[-1]
    assert sum("initial" in p for p in rebuilt_prompts) == 1


def test_rebuilt_capped_drain_survives_restart_without_repeating_history(
    tmp_path: Path,
) -> None:
    class StopAfterFirstRebuiltSlice(FileRuntime):
        max_turn_files = 2

        def __init__(self) -> None:
            super().__init__()
            self.fail_on_slice2 = True

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
            files: Sequence[Attachment] = (),
        ) -> None:
            if (
                self.fail_on_slice2
                and len(self.started) > 1
                and sum(1 for sid, _, _ in self.calls if sid == session_id) >= 1
            ):
                self.fail_on_slice2 = False
                raise RuntimeError("crash before slice 2")
            super().turn(session_id, input_text, env, files)

    runtime = StopAfterFirstRebuiltSlice()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "initial")
        sid = runtime.calls[-1][0]
        for i in range(4):
            path = _write(tmp_path / f"in/r{i}.txt", f"r{i}".encode())
            core.receive("p1", "k1", f"passive {i}", addressed=False, files=[path])
            core.post("p1", "k1", f"agent reply {i}", author_id=sid)
        runtime.invalid_turns = 1
        with pytest.raises(RuntimeError, match="crash before slice 2"):
            router.on_message("p1", "k1", "final question")

    rebuilt_sid = runtime.calls[-1][0]
    assert rebuilt_sid != sid
    slice1 = [text for call_sid, text, _ in runtime.calls if call_sid == rebuilt_sid]
    assert len(slice1) == 1
    assert "initial" in slice1[0]
    assert "agent reply 0" in slice1[0]
    assert "agent reply 1" in slice1[0]

    # Restart after slice 1: slice 2 must keep pre-rebuild own posts without re-sending history.
    runtime2 = StopAfterFirstRebuiltSlice()
    runtime2.fail_on_slice2 = False
    with chat(tmp_path / "data", RecordingAdapter(), runtime2):
        wait_until(lambda: len(runtime2.calls) == 1)

    assert len(runtime2.calls) == 1
    slice2_text = runtime2.calls[0][1]
    assert "initial" not in slice2_text
    assert "agent reply 0" not in slice2_text
    assert "agent reply 2" in slice2_text
    assert "agent reply 3" in slice2_text
    assert "final question" in slice2_text
