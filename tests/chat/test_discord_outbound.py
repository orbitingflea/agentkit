"""Tests for Discord outbound sends, edits, deletes, replies, files, and typing."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, cast

import discord
import pytest
from support.chat import is_msg_id
from support.discord_harness import (
    FakeChannel,
    FakeClient,
    FakeGuild,
    HTTPError,
    running,
    wait_until,
)

import agentkit.chat._discord_chunks as discord_chunks
import agentkit.chat._discord_loop as discord_loop
from agentkit.chat import DeliveryUnknown, PartialDelivery
from agentkit.chat._discord_wire import DISCORD_MAX_CONTENT, split_message
from agentkit.chat.discord import DiscordAdapter


def _files(directory: Path, count: int, size: int = 4) -> list[str]:
    paths = []
    for i in range(count):
        path = directory / f"f{i}.txt"
        path.write_bytes(b"x" * size)
        paths.append(str(path))
    return paths


def test_split_message() -> None:
    assert split_message("hello") == ["hello"]
    assert split_message("") == []
    assert split_message("a" * 4500) == ["a" * 2000, "a" * 2000, "a" * 500]
    lines = "a" * 1500 + "\n" + "b" * 1500
    assert split_message(lines) == ["a" * 1500 + "\n", "b" * 1500]
    text = "".join(f"line {i}\n" for i in range(1000))
    chunks = split_message(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= DISCORD_MAX_CONTENT for chunk in chunks)
    assert all(chunk.endswith("\n") for chunk in chunks)
    assert "".join(chunks) == text
    assert split_message("a" * 10 + "\n" + " " * 10, limit=10) == ["a" * 10]
    assert split_message("abc\ndefgh", limit=4) == ["abc\n", "defg", "h"]


def test_post_and_edit_cross_into_discord(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        msg_id = h.core.post(project, key, "short reply")
        assert thread.texts == ["short reply"]
        h.core.edit(project, key, msg_id, "edited reply")
        first_id = thread.sent[0].id
        assert thread.edits == [(first_id, "edited reply")]
        with pytest.raises(ValueError, match="exceeding the original 1"):
            h.core.edit(project, key, msg_id, "x" * 2001)
        with pytest.raises(ValueError, match="blank"):
            h.core.post(project, key, " \n ")

        long_text = "".join(f"line {i}\n" for i in range(600))
        thread.sent.clear()
        ext_id = h.adapter.send(project, key, long_text)
        assert ext_id == ",".join(str(message.id) for message in thread.sent)
        assert len(thread.sent) > 1
        assert "".join(thread.texts) == long_text
        thread.sent.clear()
        long_msg = h.core.post(project, key, long_text)
        long_ids = [message.id for message in thread.sent]
        assert len(long_ids) > 1
        h.core.edit(project, key, long_msg, "short")
        assert thread.edits[-1] == (long_ids[0], "short")
        assert thread.deletes == long_ids[1:]
        assert h.core.list_message_records(project, key)[-1][1] == str(long_ids[0])
        h.core.delete(project, key, msg_id)
        assert thread.deletes[-1] == first_id
        with pytest.raises(ValueError, match="thread key"):
            h.adapter.send(project, "not-a-thread", "hi")


def test_send_on_event_loop_and_timeout_raise(tmp_path: Path) -> None:
    with running(tmp_path, send_timeout=0.2) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        async def send_on_loop() -> str:
            return h.adapter.send(project, key, "hi")

        with pytest.raises(RuntimeError, match="event loop"):
            asyncio.run_coroutine_threadsafe(send_on_loop(), h.loop).result(5)
        thread.hang = True
        with pytest.raises(DeliveryUnknown, match="timed out") as exc_info:
            h.adapter.send(project, key, "hi")
        assert isinstance(exc_info.value.cause, TimeoutError)
        assert exc_info.value.visible_ext_id is None
        assert not isinstance(exc_info.value, PartialDelivery)
        assert thread.sent == []


def test_set_busy_keeps_typing_until_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_loop, "TYPING_INTERVAL", 0.01)
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        session = h.router.session("sess-1")
        assert session is not None
        session.set_busy(True)
        session.set_busy(True)
        wait_until(lambda: thread.typings >= 3)
        session.set_busy(False)
        h.drain()
        h.drain()
        count = thread.typings
        time.sleep(0.05)
        assert thread.typings == count
        assert thread.sent == []

        # Transient errors keep typing; a missing thread stops it.
        thread.typing_errors = [HTTPError(500), HTTPError(404)]
        h.adapter.set_busy(h.project(), str(thread.id), True)
        wait_until(lambda: thread.typings == count + 2 and not thread.typing_errors)
        h.drain()
        time.sleep(0.05)
        assert thread.typings == count + 2

        h.adapter.set_busy(h.project(), str(thread.id), True)
        wait_until(lambda: thread.typings > count + 2)
    # Shutdown cancels the typing loop that is still running.
    count = thread.typings
    time.sleep(0.05)
    assert thread.typings == count


def test_set_busy_validates_and_replays_queued_busy_on_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_loop, "TYPING_INTERVAL", 0.01)
    client = FakeClient()
    guild = FakeGuild(1)
    channel = FakeChannel(
        client, name="general", guild=guild, kind=discord.ChannelType.text
    )
    thread_a = FakeChannel(
        client,
        name="a",
        guild=guild,
        kind=discord.ChannelType.public_thread,
        parent_id=channel.id,
    )
    thread_b = FakeChannel(
        client,
        name="b",
        guild=guild,
        kind=discord.ChannelType.public_thread,
        parent_id=channel.id,
    )
    client_2 = FakeClient()
    guild_2 = FakeGuild(1)
    FakeChannel(
        client_2,
        name="a",
        guild=guild_2,
        kind=discord.ChannelType.public_thread,
        channel_id=thread_a.id,
        parent_id=channel.id,
    )
    clients = iter([client, client_2])
    adapter = DiscordAdapter(
        token="discord-secret",
        guild_ids=[1],
        client_factory=lambda: next(clients),
    )
    with pytest.raises(ValueError, match="not in an allowed guild"):
        adapter.set_busy("discord-2-5", "123", True)
    with pytest.raises(ValueError, match="thread key"):
        adapter.set_busy("discord-1-5", "nope", True)
    with pytest.raises(TypeError, match="busy must be a bool"):
        adapter.set_busy("discord-1-5", "123", cast(Any, 1))

    project = f"discord-1-{channel.id}"
    adapter.set_busy(project, str(thread_a.id), True)
    adapter.set_busy(project, str(thread_b.id), True)
    adapter.set_busy(project, str(thread_b.id), False)
    assert thread_a.typings == 0 and thread_b.typings == 0

    runner = threading.Thread(target=adapter.run, daemon=True)
    runner.start()
    try:
        assert client.started.wait(5.0)
        wait_until(lambda: thread_a.typings >= 2)
        assert thread_b.typings == 0
    finally:
        adapter.stop()
        runner.join(5.0)
    count = thread_a.typings
    time.sleep(0.05)
    assert thread_a.typings == count

    # Shutdown clears queued busy threads so a subsequent run does not replay them.
    runner_2 = threading.Thread(target=adapter.run, daemon=True)
    runner_2.start()
    try:
        assert client_2.started.wait(5.0)
        time.sleep(0.05)
        assert client_2.channels[thread_a.id].typings == 0
    finally:
        adapter.stop()
        runner_2.join(5.0)


def test_reply_posts_reference_first_chunk_without_mention(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        long_text = "".join(f"line {i}\n" for i in range(600))
        long_id = h.core.post(project, key, long_text)
        first_chunk = thread.sent[0].id
        thread.sent.clear()
        thread.send_kwargs.clear()

        reply_id = h.core.post(project, key, long_text, reply_to=long_id)
        assert len(thread.send_kwargs) > 1
        first, *rest = thread.send_kwargs
        assert set(first) == {"reference", "mention_author"}
        assert first["mention_author"] is False
        reference = first["reference"]
        assert isinstance(reference, discord.MessageReference)
        assert (reference.message_id, reference.channel_id) == (first_chunk, thread.id)
        assert reference.fail_if_not_exists is False
        assert rest == [{}] * len(rest)
        assert h.core.list_messages(project, key)[-1].reply_to == long_id
        assert is_msg_id(reply_id, 3)

        thread.send_kwargs.clear()
        h.core.post(project, key, "plain")
        assert thread.send_kwargs == [{}]
        # Starter message m-1 lives in the parent channel and cannot be replied to.
        m1_id = h.core.list_messages(project, key)[0].id
        with pytest.raises(ValueError, match="cannot be replied to"):
            h.core.post(project, key, "x", reply_to=m1_id)
        with pytest.raises(ValueError, match="reply_to message id"):
            h.adapter.send(project, key, "x", reply_to="abc,1")


def test_post_files_upload_through_discord(tmp_path: Path) -> None:
    assert DiscordAdapter.supports_files is True
    one, two = _files(tmp_path, 2)
    with running(tmp_path / "data") as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        file_only = h.core.post(project, key, files=[one])
        assert [(m.content, m.names) for m in thread.sent] == [(None, ["f0.txt"])]
        h.adapter.send(project, key, " \n ", files=[one])
        assert thread.sent[-1].content is None

        thread.sent.clear()
        long_text = "".join(f"line {i}\n" for i in range(600))
        h.core.post(project, key, long_text, files=[one, two])
        assert len(thread.sent) > 1
        assert "".join(thread.texts) == long_text
        assert [m.names for m in thread.sent[:-1]] == [[]] * (len(thread.sent) - 1)
        assert thread.sent[-1].names == ["f0.txt", "f1.txt"]
        uploads = [upload for message in thread.sent for upload in message.files]
        assert all(upload.fp.closed for upload in uploads)

        h.core.edit(project, key, file_only, "caption")
        assert thread.edits[-1][1] == "caption"
        assert h.core.read(project, key).splitlines()[1:3] == [
            f"[{file_only}] agent: caption",
            "  [attachment] f0.txt",
        ]
        with pytest.raises(ValueError, match="blank"):
            h.adapter.send(project, key, " ")


def test_post_reply_with_files_across_file_only_single_and_multi_chunk(
    tmp_path: Path,
) -> None:
    (one,) = _files(tmp_path, 1)
    with running(tmp_path / "data") as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        target_id = h.core.post(project, key, "target")
        target_ext = thread.sent[0].id
        thread.sent.clear()
        thread.send_kwargs.clear()

        h.core.post(project, key, reply_to=target_id, files=[one])
        assert [(m.content, m.names) for m in thread.sent] == [(None, ["f0.txt"])]
        assert thread.send_kwargs[0]["reference"].message_id == target_ext
        assert thread.send_kwargs[0]["mention_author"] is False

        thread.sent.clear()
        thread.send_kwargs.clear()
        h.core.post(project, key, "short", reply_to=target_id, files=[one])
        assert [(m.content, m.names) for m in thread.sent] == [("short", ["f0.txt"])]
        assert thread.send_kwargs[0]["reference"].message_id == target_ext

        thread.sent.clear()
        thread.send_kwargs.clear()
        long_text = "".join(f"line {i}\n" for i in range(600))
        h.core.post(project, key, long_text, reply_to=target_id, files=[one])
        assert len(thread.sent) > 1
        assert thread.send_kwargs[0]["reference"].message_id == target_ext
        assert thread.send_kwargs[1:] == [{}] * (len(thread.sent) - 1)
        assert [m.names for m in thread.sent[:-1]] == [[]] * (len(thread.sent) - 1)
        assert thread.sent[-1].names == ["f0.txt"]


def test_post_files_reject_invalid_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path / "data") as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        with pytest.raises(ValueError, match="at most 10 files"):
            h.adapter.send(project, key, "x", files=_files(tmp_path, 11))
        with pytest.raises(ValueError, match="not a regular file"):
            h.adapter.send(project, key, "x", files=[str(tmp_path)])
        with pytest.raises(TypeError, match="files must be"):
            h.adapter.send(project, key, "x", files=cast(Any, "a.txt"))

        big = _files(tmp_path, 1, size=6)
        h.guild.filesize_limit = 5
        with pytest.raises(ValueError, match="'f0.txt': 6 bytes exceeds .* 5 bytes"):
            h.core.post(project, key, "x", files=big)
        h.guild.filesize_limit = None
        monkeypatch.setattr(discord_chunks, "DEFAULT_MAX_FILE_BYTES", 5)
        with pytest.raises(ValueError, match="exceeds"):
            h.adapter.send(project, key, "x", files=big)
        # Multi-file total cap must reject before sending any chunk of a long caption.
        h.guild.filesize_limit = 6
        monkeypatch.setattr(discord_chunks, "DEFAULT_MAX_TOTAL_BYTES", 10)
        long_text = "".join(f"line {i}\n" for i in range(600))
        with pytest.raises(ValueError, match="total size 12 bytes exceeds .* 10 bytes"):
            h.core.post(project, key, long_text, files=_files(tmp_path, 2, size=6))
        assert thread.sent == []
        assert len(h.core.list_messages(project, key)) == 1
        # A boosted guild with a higher per-file limit still allows a single file up to it.
        h.guild.filesize_limit = 12
        big_single = _files(tmp_path, 1, size=12)
        assert is_msg_id(h.core.post(project, key, files=big_single), 2)
        assert len(thread.sent) == 1


def test_post_files_timeout_closes_both_caller_and_loop_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (one,) = _files(tmp_path, 1)
    with running(tmp_path / "data", send_timeout=0.05) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        started = threading.Event()
        release = asyncio.Event()
        orig_send = thread.send

        async def gated_send(*args: Any, **kwargs: Any) -> Any:
            thread.pending_files = list(kwargs.get("files") or [])
            started.set()
            await release.wait()
            return await orig_send(*args, **kwargs)

        monkeypatch.setattr(thread, "send", gated_send)
        with Path(one).open("rb") as fh:
            with pytest.raises(DeliveryUnknown, match="timed out"):
                h.adapter.send(project, key, "hi", files=[("f0.txt", fh)])
            # Caller handle was never monkeypatched by discord.File and closes cleanly.
            assert not fh.closed
        assert fh.closed
        assert started.wait(5.0)
        # In-flight upload handle stays open while channel.send is still running.
        assert thread.pending_files and not thread.pending_files[0].fp.closed
        h.loop.call_soon_threadsafe(release.set)
        wait_until(
            lambda: bool(thread.pending_files and thread.pending_files[0].fp.closed)
        )
