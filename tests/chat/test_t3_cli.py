"""Tests for the `agentkit-chat-t3` CLI commands, errors, replies, and system prompt."""

from __future__ import annotations

import shutil
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id
from support.cli import run_t3_cli

from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat._types import ENV_SOCKET
from agentkit.chat.t3code import (
    ENV_T3_SOCKET,
    ENV_T3_THREAD_ID,
    T3Bridge,
    t3_system_prompt,
)
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_bridge_cli_post_edit_read_update_thread(
    tmp_path: Path, sock_dir: Path
) -> None:
    adapter = MockAdapter()
    runtime = MockRuntime()
    sock = sock_dir / "bridge.sock"
    with (
        chat(tmp_path, adapter, runtime, system_prompt=t3_system_prompt(sock)) as (
            core,
            router,
        ),
        T3Bridge(router, socket_path=sock) as bridge,
    ):
        router.on_message("p1", "sib", "sibling hello")
        router.on_message("p1", "k1", "hello")
        sib_m1 = core.list_messages("p1", "sib")[0].id
        k1_m1 = core.list_messages("p1", "k1")[0].id
        assert runtime.started[0][1] == t3_system_prompt(bridge.socket_path)
        session_id = runtime.started[1][0]
        assert stat.S_IMODE(sock.stat().st_mode) == 0o600

        posted = run_t3_cli(
            ["--socket", str(sock), "post", "--after", k1_m1, "-"],
            thread_id=session_id,
            env_extra={ENV_T3_SOCKET: "/nonexistent.sock"},
            stdin_text="line 1\nline 2",
        )
        assert posted.returncode == 0, posted.stderr
        k1_m2 = posted.stdout.strip()
        assert is_msg_id(k1_m2, 2)

        edited = run_t3_cli(
            ["edit", k1_m2, "fixed"],
            thread_id=session_id,
            env_extra={ENV_T3_SOCKET: str(sock)},
        )
        assert edited.returncode == 0, edited.stderr

        read_self = run_t3_cli(["--socket", str(sock), "read"], thread_id=session_id)
        assert read_self.stdout == f"[{k1_m1}] user: hello\n[{k1_m2}] agent: fixed\n"
        read_sibling = run_t3_cli(
            ["--socket", str(sock), "read", "--thread", "sib"], thread_id=session_id
        )
        assert read_sibling.stdout == f"[{sib_m1}] user: sibling hello\n"
        read_last = run_t3_cli(
            ["--socket", str(sock), "read", "--limit", "1"], thread_id=session_id
        )
        assert read_last.stdout == f"[{k1_m2}] agent: fixed\n"

        muted = run_t3_cli(
            ["--socket", str(sock), "update-thread", "--follow", "off"],
            thread_id=session_id,
        )
        assert muted.returncode == 0, muted.stderr
        k1_thread = core.find_thread_by_key("p1", "k1")
        assert k1_thread is not None and (k1_thread.status, k1_thread.follow) == (
            "open",
            False,
        )

        done = run_t3_cli(
            [
                "--socket",
                str(sock),
                "update-thread",
                "--status",
                "done",
                "--follow",
                "on",
            ],
            thread_id=session_id,
        )
        assert done.returncode == 0, done.stderr
        statuses = {item.key: item.status for item in core.list_threads("p1")}
        assert statuses == {"sib": "open", "k1": "done"}
        k1_thread = core.find_thread_by_key("p1", "k1")
        assert k1_thread is not None and k1_thread.follow is True

    assert [(item.key, item.text) for item in adapter.messages] == [("k1", "fixed")]
    assert [(item.key, item.text) for item in adapter.edits] == [("k1", "fixed")]


def test_bridge_cli_reports_errors(tmp_path: Path, sock_dir: Path) -> None:
    sock = sock_dir / "bridge.sock"
    with (
        chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hello")
        socket_args = ["--socket", str(sock)]

        unknown = run_t3_cli([*socket_args, "post", "x"], thread_id="t3-unknown")
        assert unknown.returncode == 1
        assert unknown.stderr == "agentkit-chat-t3: unknown T3 thread: 't3-unknown'\n"

        bad_edit = run_t3_cli([*socket_args, "edit", "m-9", "x"], thread_id="sess-1")
        assert bad_edit.returncode == 1
        assert "Unknown message id: 'm-9'" in bad_edit.stderr

        bad_limit = run_t3_cli([*socket_args, "read", "--limit", "0"], thread_id="x")
        assert bad_limit.returncode == 2
        assert bad_limit.stderr == "agentkit-chat-t3 read: --limit must be >= 1\n"

        core_socket_only = run_t3_cli(
            ["read"], thread_id="sess-1", env_extra={ENV_SOCKET: str(sock)}
        )
        assert core_socket_only.returncode == 2
        assert core_socket_only.stderr == (
            f"agentkit-chat-t3: pass --socket or set {ENV_T3_SOCKET}\n"
        )

    no_thread = run_t3_cli(["--socket", str(sock), "post", "x"], thread_id=None)
    assert no_thread.returncode == 2
    assert no_thread.stderr == f"agentkit-chat-t3: {ENV_T3_THREAD_ID} must be set\n"


def test_bridge_cli_post_reply_to(tmp_path: Path, sock_dir: Path) -> None:
    adapter = RecordingAdapter()
    sock = sock_dir / "bridge.sock"
    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hello", ext_id="u1")
        m1_id = core.list_messages("p1", "k1")[0].id
        socket_args = ["--socket", str(sock)]
        posted = run_t3_cli(
            [*socket_args, "post", "--after", m1_id, "--reply-to", m1_id, "hi"],
            thread_id="sess-1",
        )
        m2_id = posted.stdout.strip()
        assert posted.returncode == 0 and is_msg_id(m2_id, 2)
        plain = run_t3_cli(
            [*socket_args, "post", "--after", m1_id, "plain"], thread_id="sess-1"
        )
        assert plain.returncode == 0, plain.stderr
        m3_id = plain.stdout.strip()
        assert is_msg_id(m3_id, 3)
        read = run_t3_cli([*socket_args, "read"], thread_id="sess-1")
        assert read.stdout == (
            f"[{m1_id}] user: hello\n"
            f"[{m2_id} -> {m1_id}] agent: hi\n"
            f"[{m3_id}] agent: plain\n"
        )
    assert adapter.reply_tos == ["u1", None]


def test_t3_system_prompt_resolves_relative_socket_path() -> None:
    rel = Path("relative/bridge.sock")
    prompt = t3_system_prompt(rel)
    assert f"agentkit-chat-t3 --socket {rel.absolute()}" in prompt
    assert "never plain `agentkit-chat`" in prompt
