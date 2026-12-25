"""Tests for `T3Bridge` Unix socket lifecycle, renames, restarts, and file forwarding."""

from __future__ import annotations

import shutil
import socket
import stat
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id
from support.cli import run_t3_cli
from support.t3_server import FakeT3, make_t3_runtime

from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat._rpc import IPCError, send_command
from agentkit.chat.t3code import T3Bridge, t3_system_prompt
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_bridge_posts_follow_renames_and_skip_reused_key(
    tmp_path: Path, sock_dir: Path
) -> None:
    adapter = MockAdapter()
    runtime = MockRuntime()
    with (
        chat(tmp_path, adapter, runtime) as (core, router),
        T3Bridge(router, socket_path=sock_dir / "bridge.sock") as bridge,
    ):
        router.on_message("p1", "k1", "hello")
        a_m1 = core.list_messages("p1", "k1")[0].id
        session_a = runtime.started[0][0]
        errors: list[IPCError] = []

        def post_many() -> None:
            try:
                for i in range(10):
                    send_command(
                        bridge.socket_path,
                        session_a,
                        "post",
                        {"text": f"a{i}", "after": a_m1},
                    )
            except IPCError as exc:
                errors.append(exc)

        workers = [threading.Thread(target=post_many) for _ in range(4)]
        for worker in workers:
            worker.start()
        for i in range(21):
            old, new = ("k1", "k2") if i % 2 == 0 else ("k2", "k1")
            assert core.on_rename("p1", old, new)
        for worker in workers:
            worker.join()
        assert errors == []

        router.on_message("p1", "k1", "reused key")
        b_m1 = core.list_messages("p1", "k1")[0].id
        session_b = runtime.started[1][0]
        send_command(
            bridge.socket_path, session_a, "post", {"text": "to A", "after": a_m1}
        )
        send_command(
            bridge.socket_path, session_b, "post", {"text": "to B", "after": b_m1}
        )

        assert len(core.list_messages("p1", "k2")) == 1 + 40 + 1
        assert [msg.text for msg in core.list_messages("p1", "k1")] == [
            "reused key",
            "to B",
        ]

    concurrent = adapter.messages[:40]
    assert all(item.key in ("k1", "k2") for item in concurrent)
    assert [(item.key, item.text) for item in adapter.messages[40:]] == [
        ("k2", "to A"),
        ("k1", "to B"),
    ]


def test_bridge_socket_refuses_live_peer_and_recovers_stale_socket(
    tmp_path: Path, sock_dir: Path
) -> None:
    sock = sock_dir / "nested" / "bridge.sock"
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        with T3Bridge(router, socket_path=sock) as live:
            assert stat.S_IMODE(sock.parent.stat().st_mode) == 0o700
            with pytest.raises(RuntimeError, match="already in use"):
                T3Bridge(router, socket_path=sock)
            reply = send_command(
                live.socket_path, "sess-1", "post", {"text": "live", "after": m1_id}
            )
            m2_id = str(reply["msg_id"])
            assert is_msg_id(m2_id, 2)
        assert not sock.exists()

        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock))
        stale.close()
        assert stat.S_ISSOCK(sock.lstat().st_mode)
        with T3Bridge(router, socket_path=sock) as recovered:
            reply = send_command(recovered.socket_path, "sess-1", "read", {"limit": 1})
            assert reply == {"text": f"[{m2_id}] agent: live"}

        sock.write_text("not a socket")
        with pytest.raises(ValueError, match="not a socket"):
            T3Bridge(router, socket_path=sock)
        assert sock.read_text() == "not a socket"

        link = sock_dir / "link.sock"
        link.symlink_to(sock)
        with pytest.raises(ValueError, match="symlink"):
            T3Bridge(router, socket_path=link)


def test_bridge_close_is_idempotent(tmp_path: Path, sock_dir: Path) -> None:
    sock = sock_dir / "bridge.sock"
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router):
        bridge = T3Bridge(router, socket_path=sock)
        bridge.close()
        bridge.close()

    assert not sock.exists()
    with pytest.raises(IPCError, match="IPC connection failed"):
        send_command(str(sock), "sess-1", "read", {})


def test_bridge_close_leaves_replacement_socket(tmp_path: Path, sock_dir: Path) -> None:
    sock = sock_dir / "bridge.sock"
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        old = T3Bridge(router, socket_path=sock)
        sock.unlink()
        with T3Bridge(router, socket_path=sock) as replacement:
            old.close()

            assert stat.S_ISSOCK(sock.lstat().st_mode)
            reply = send_command(replacement.socket_path, "sess-1", "read", {})
            assert reply == {"text": f"[{m1_id}] user: hello"}


def test_restarted_core_and_bridge_serve_async_t3_calls(
    fake: FakeT3, tmp_path: Path, sock_dir: Path
) -> None:
    sock = sock_dir / "bridge.sock"
    prompt = t3_system_prompt(sock)
    with (
        chat(tmp_path, MockAdapter(), make_t3_runtime(fake), system_prompt=prompt) as (
            core,
            router,
        ),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
    t3_thread_id = fake.commands("thread.create")[0]["threadId"]
    assert (
        fake.commands("message.dispatch")[0]["text"] == f"{prompt}\n\n[{m1_id}] hello"
    )

    adapter = MockAdapter()
    with (
        chat(tmp_path, adapter, make_t3_runtime(fake), system_prompt=prompt) as (
            _core,
            router,
        ),
        T3Bridge(router, socket_path=sock),
    ):
        posted = run_t3_cli(
            ["--socket", str(sock), "post", "--after", m1_id, "woke up"],
            thread_id=t3_thread_id,
        )
        assert posted.returncode == 0, posted.stderr
        m2_id = posted.stdout.strip()
        assert is_msg_id(m2_id, 2)
        read = run_t3_cli(["--socket", str(sock), "read"], thread_id=t3_thread_id)
        assert read.stdout == f"[{m1_id}] user: hello\n[{m2_id}] agent: woke up\n"

    assert [(item.key, item.text) for item in adapter.messages] == [("k1", "woke up")]


def test_bridge_forwards_post_files(tmp_path: Path, sock_dir: Path) -> None:
    attachment = tmp_path / "report.txt"
    attachment.write_text("data")
    adapter = RecordingAdapter()
    runtime = MockRuntime()
    sock = sock_dir / "bridge.sock"
    with (
        chat(tmp_path / "data", adapter, runtime) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        session_id = runtime.started[0][0]
        posted = run_t3_cli(
            [
                "--socket",
                str(sock),
                "post",
                "--after",
                m1_id,
                "--file",
                str(attachment),
            ],
            thread_id=session_id,
        )
        assert posted.returncode == 0, posted.stderr
        m2_id = posted.stdout.strip()
        assert is_msg_id(m2_id, 2)
        with attachment.open("rb") as fh:
            reply = send_command(
                str(sock),
                session_id,
                "post",
                {"text": "cap", "after": m1_id, "files": ["report.txt"]},
                fds=[fh.fileno()],
            )
        m3_id = str(reply["msg_id"])
        assert is_msg_id(m3_id, 3)
        # Raw path strings without SCM_RIGHTS fds must be rejected by T3Bridge.
        with pytest.raises(IPCError, match="matching file descriptors"):
            send_command(
                str(sock),
                session_id,
                "post",
                {"text": "cap", "after": m1_id, "files": [str(attachment)]},
            )
        with pytest.raises(IPCError, match="text must be a string"):
            send_command(str(sock), session_id, "post", {})
        assert core.read("p1", "k1") == (
            f"[{m1_id}] user: hello\n"
            f"[{m2_id}] agent: [attachment] report.txt\n"
            f"[{m3_id}] agent: cap\n  [attachment] report.txt"
        )
    assert adapter.files == [(("report.txt", b"data"),)] * 2
    assert [m.text for m in adapter.messages] == ["", "cap"]
