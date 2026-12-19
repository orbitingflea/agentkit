"""Tests for `open-thread` from callers not bound to a chat thread, and T3 helpers."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, is_msg_id
from support.cli import run_t3_cli
from support.t3_server import (
    FAILED_NOTICE,
    SYNCED,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

import agentkit.chat._t3_client as t3_client_mod
from agentkit.chat import MockAdapter, MockRuntime, Router, SessionInvalidError
from agentkit.chat._ipc import IPCError, send_command
from agentkit.chat.t3code import T3Bridge, T3Runtime, t3_reply_hint
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


@pytest.fixture
def sock() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


class _Hooks:
    def __init__(self) -> None:
        self.channels: list[str | None] = []
        self.validated: list[str] = []
        self.dead = {"t3-dead"}

    def resolve(self, channel: str | None) -> str:
        self.channels.append(channel)
        return "pd" if channel is None else f"p{channel}"

    def validate(self, session_id: str) -> None:
        self.validated.append(session_id)
        if session_id in self.dead:
            raise SessionInvalidError(f"T3 thread {session_id} is deleted or archived")


def _bridge(router: Router, sock: Path, hooks: _Hooks) -> T3Bridge:
    return T3Bridge(
        router,
        socket_path=sock,
        resolve_open_project=hooks.resolve,
        validate_bind_session=hooks.validate,
    )


def test_unset_thread_id_opens_threads_in_default_and_explicit_channel(
    tmp_path: Path, sock: Path
) -> None:
    attachment = tmp_path / "a.txt"
    attachment.write_text("a")
    adapter, runtime, hooks = RecordingAdapter(), MockRuntime(), _Hooks()
    cli = ["--socket", str(sock)]
    with (
        chat(tmp_path / "data", adapter, runtime) as (core, router),
        _bridge(router, sock, hooks),
    ):
        lazy = run_t3_cli([*cli, "open-thread", "--title", "A", "hi"], thread_id=None)
        assert (lazy.returncode, lazy.stdout) == (0, "t-1\n"), lazy.stderr
        eager = run_t3_cli(
            [*cli, "open-thread", "--channel", "42", "--title", "B"]
            + ["--prompt", "go", "--file", str(attachment), "body"],
            thread_id=None,
        )
        assert (eager.returncode, eager.stdout) == (0, "t-2\n"), eager.stderr
        assert hooks.channels == [None, "42"]
        t1_m1 = core.list_messages("pd", "t-1")[0].id
        t2_m1 = core.list_messages("p42", "t-2")[0].id
        assert is_msg_id(t1_m1, 1) and is_msg_id(t2_m1, 1)
        assert core.read("pd", "t-1") == f"[{t1_m1}] agent: hi"
        assert core.read("p42", "t-2") == f"[{t2_m1}] agent: body\n  [attachment] a.txt"
        assert len(runtime.started) == 1
        assert runtime.calls[-1][1].endswith("\n\ngo")
        # Other commands still need a bound T3 thread.
        post = run_t3_cli([*cli, "post", "x"], thread_id=None)
        assert post.returncode == 2 and "T3CODE_THREAD_ID must be set" in post.stderr
        unknown = run_t3_cli([*cli, "post", "x"], thread_id="t3-free")
        assert unknown.returncode == 1 and "unknown T3 thread" in unknown.stderr
    assert hooks.validated == []


def test_bind_attaches_live_t3_thread_and_rejects_bad_requests(
    tmp_path: Path, sock: Path
) -> None:
    adapter, runtime, hooks = RecordingAdapter(), MockRuntime(), _Hooks()
    cli = ["--socket", str(sock)]
    with (
        chat(tmp_path, adapter, runtime) as (core, router),
        _bridge(router, sock, hooks),
    ):
        unset = run_t3_cli(
            [*cli, "open-thread", "--bind", "--title", "X", "x"], thread_id=None
        )
        assert unset.returncode == 2 and "must be set" in unset.stderr
        both = run_t3_cli(
            [*cli, "open-thread", "--bind", "--prompt", "go", "--title", "X"],
            thread_id="t3-ext",
        )
        assert both.returncode == 2 and "--prompt" in both.stderr
        with pytest.raises(IPCError, match="cannot be combined with --prompt"):
            send_command(
                str(sock),
                "t3-ext",
                "open-thread",
                {"title": "X", "text": "x", "prompt": "go", "bind": True},
            )
        dead = run_t3_cli(
            [*cli, "open-thread", "--bind", "--title", "X", "x"], thread_id="t3-dead"
        )
        assert dead.returncode == 1 and "deleted or archived" in dead.stderr
        assert adapter.create_log == []
        assert adapter.messages == []

        opened = run_t3_cli(
            [*cli, "open-thread", "--bind", "--channel", "7", "--title", "Bound"]
            + ["status"],
            thread_id="t3-ext",
        )
        assert (opened.returncode, opened.stdout) == (0, "t-1\n"), opened.stderr
        t1_m1 = core.list_messages("p7", "t-1")[0].id
        posted = run_t3_cli(
            [*cli, "post", "--after", t1_m1, "reply"], thread_id="t3-ext"
        )
        t1_m2 = posted.stdout.strip()
        assert posted.returncode == 0 and is_msg_id(t1_m2, 2), posted.stderr
        assert (
            core.read("p7", "t-1") == f"[{t1_m1}] agent: status\n[{t1_m2}] agent: reply"
        )
        assert runtime.started == []

        # One subscription: open-thread defaults to that thread's channel.
        sibling = run_t3_cli(
            [*cli, "open-thread", "--title", "S", "x"], thread_id="t3-ext"
        )
        assert (sibling.returncode, sibling.stdout) == (0, "t-2\n"), sibling.stderr
        t2_m1 = core.list_messages("p7", "t-2")[0].id
        assert core.read("p7", "t-2") == f"[{t2_m1}] agent: x"
        # A subscribed caller may also open and subscribe in another channel.
        other = run_t3_cli(
            [*cli, "open-thread", "--subscribe", "--channel", "8", "--title", "O", "y"],
            thread_id="t3-ext",
        )
        assert (other.returncode, other.stdout) == (0, "t-3\n"), other.stderr
        assert len(router.subscriptions_for("t3-ext")) == 2
        # With two subscriptions, writes name their thread.
        ambiguous = run_t3_cli(
            [*cli, "post", "--after", "none", "z"], thread_id="t3-ext"
        )
        assert ambiguous.returncode == 1 and "needs --thread" in ambiguous.stderr
        t3_m1 = core.list_messages("p8", "t-3")[0].id
        posted = run_t3_cli(
            [*cli, "post", "--thread", "t-3", "--after", t3_m1, "z"],
            thread_id="t3-ext",
        )
        t3_m2 = posted.stdout.strip()
        assert posted.returncode == 0 and is_msg_id(t3_m2, 2), posted.stderr
        assert core.read("p8", "t-3") == f"[{t3_m1}] agent: y\n[{t3_m2}] agent: z"
    assert hooks.channels == ["7", "8"]
    assert hooks.validated == ["t3-dead", "t3-ext", "t3-ext"]


def test_bridge_without_resolver_rejects_external_open(
    tmp_path: Path, sock: Path
) -> None:
    with (
        chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hi")
        for token in ("", "t3-free"):
            for extra in ({}, {"channel": "p1"}):
                with pytest.raises(IPCError, match="unknown T3 thread"):
                    send_command(
                        str(sock), token, "open-thread", {"title": "X", **extra}
                    )
        # A subscribed caller still opens threads.
        result = send_command(
            str(sock), "sess-1", "open-thread", {"title": "Y", "text": "y"}
        )
        assert core.find_thread_by_key("p1", result["key"]) is not None


def test_open_thread_defaults_to_the_one_channel_of_all_subscriptions(
    tmp_path: Path,
) -> None:
    hooks = _Hooks()
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):

        def open_thread(title: str) -> dict[str, Any]:
            return router.dispatch_command(
                "sess-1",
                "open-thread",
                {"title": title, "text": "x"},
                resolve_open_project=hooks.resolve,
            )

        router.on_message("p7", "k1", "a")
        router.on_message("p7", "k2", "b")
        router.subscribe("sess-1", "k2", channel="p7")
        key = open_thread("Same")["key"]
        assert core.find_thread_by_key("p7", key) is not None
        router.on_message("p8", "k3", "c")
        router.subscribe("sess-1", "k3", channel="p8")
        with pytest.raises(ValueError, match="multiple channels"):
            open_thread("Mixed")
    assert hooks.channels == []


def test_validate_session_accepts_only_live_threads(
    fake: FakeT3, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_t3_runtime(fake, retry_delays=())
    fake.threads["live"] = {
        "id": "live",
        "deletedAt": None,
        "archivedAt": None,
        "runtimeMode": "full-access",
    }
    fake.threads["safe"] = {
        "id": "safe",
        "deletedAt": None,
        "archivedAt": None,
        "runtimeMode": "approval-required",
    }
    fake.threads["gone"] = {"id": "gone", "deletedAt": "2026-01-01", "archivedAt": None}
    fake.threads["old"] = {"id": "old", "deletedAt": None, "archivedAt": "2026-01-01"}
    runtime.validate_session("live")
    runtime.validate_session("safe")
    guarded = T3Runtime(
        base_url=fake.base_url,
        project_id="proj-1",
        provider="codex",
        model="gpt",
        token="secret",
        runtime_mode="approval-required",
        retry_delays=(),
    )
    guarded.validate_session("safe")
    with pytest.raises(ValueError, match="runtimeMode"):
        guarded.validate_session("live")
    for session_id in ("gone", "old", "missing"):
        with pytest.raises(SessionInvalidError):
            runtime.validate_session(session_id)
    with pytest.raises(ValueError, match="session_id"):
        runtime.validate_session("")

    def malformed(*_: Any) -> Any:
        return {"thread": None}

    monkeypatch.setattr(t3_client_mod, "rpc", malformed)
    with pytest.raises(RuntimeError, match="malformed thread projection"):
        runtime.validate_session("live")


def test_reply_hint_reaches_prepopulated_bound_thread_once(
    fake: FakeT3, tmp_path: Path
) -> None:
    hint = t3_reply_hint("/tmp/b.sock")
    assert "agentkit-chat-t3 --socket /tmp/b.sock post --after <msg_id|none>" in hint
    runtime = make_t3_runtime(fake, system_prompt="SYS", reply_hint=hint)
    fake.threads["t3-x"] = {"id": "t3-x", "deletedAt": None, "archivedAt": None}
    fake.messages["t3-x"] = [{"id": "u0", "text": "earlier T3 work"}]
    with chat(tmp_path, MockAdapter(), runtime, system_prompt="SYS") as (core, router):
        router.bind_thread("p1", "bound", "t3-x")
        router.on_message("p1", "bound", "first")
        router.on_message("p1", "bound", "second")
        router.on_message("p1", "fresh", "hello")
        router.on_message("p1", "fresh", "again")
        b_msgs = core.list_messages("p1", "bound")
        f_msgs = core.list_messages("p1", "fresh")
    texts = [d["text"] for d in fake.commands("message.dispatch")]
    assert texts[0] == f"{hint}\n\n[{b_msgs[0].id}] first"
    assert texts[1] == f"[{b_msgs[1].id}] second"
    # Threads started through agentkit chat carry the system prompt instead.
    assert texts[2].startswith("SYS\n\n") and texts[2].endswith(
        f"\n\n[{f_msgs[0].id}] hello"
    )
    assert hint not in texts[2] and texts[3] == f"[{f_msgs[1].id}] again"


def test_watcher_covers_bound_threads_in_other_t3_projects(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with watching(fake, tmp_path, settle_delay=0.0, adapter=adapter):
        stale = shell_thread("sess-1", run="old", project="proj-9")
        fake.shell_send(shell_snapshot(1, stale), SYNCED)
        running = shell_thread("sess-2", status="running", project="proj-9")
        fake.shell_send(shell_updated(running, 2))
        assert adapter.wait_busy(1) == [("p1", "k2", True)]
        fake.shell_send(shell_updated(shell_thread("sess-2", project="proj-9"), 3))
        assert adapter.wait_notices(1) == [("p1", "k2", FAILED_NOTICE)]
        assert adapter.busy == [("p1", "k2", True), ("p1", "k2", False)]
