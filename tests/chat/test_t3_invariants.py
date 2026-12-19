"""Regression tests for W3-C invariants (I5, I6, I7, I9) and `T3ChatBackend.list_threads`."""

from __future__ import annotations

import array
import os
import shutil
import socket
import tempfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat
from support.t3_chat_server import FakeT3ChatServer
from support.t3_server import (
    DISPATCH_TAG,
    FAILED_NOTICE,
    SHELL_BASE_PAYLOAD,
    SYNCED,
    USAGE_NOTICE,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
    watching,
)

from agentkit.chat import (
    MockAdapter,
    MockRuntime,
    OutboundLeakError,
    T3ChatBackend,
    _t3_client,
)
from agentkit.chat._ipc import IPCServer, open_regular_file_fd
from agentkit.chat._types import ListedThread, ThreadPage
from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Runtime
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


@pytest.fixture
def t3_server() -> Iterator[FakeT3ChatServer]:
    server = FakeT3ChatServer()
    yield server
    server.close()


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="act3i-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _notices(adapter: RecordingAdapter, count: int) -> list[tuple[str, str]]:
    return [(key, text) for _, key, text in adapter.wait_notices(count)]


def _send_stalled_fd(sock_path: str, sample: Path) -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    _, sent_fd = open_regular_file_fd(str(sample))
    try:
        client.connect(sock_path)
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [sent_fd]))]
        client.sendmsg([b'{"token":"x","cmd":"post"'], anc)
    finally:
        os.close(sent_fd)
    return client


def test_ipc_server_stalled_client_times_out_without_fd_leak(tmp_path: Path) -> None:
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"payload")
    base_fds = _open_fd_count()
    srv = IPCServer(lambda _s, _c, _a: {"ok": True}, io_timeout=0.15)
    client = _send_stalled_fd(srv.socket_path, sample)
    try:
        started = time.monotonic()
        srv.close()
        assert time.monotonic() - started < 1.5
    finally:
        client.close()
    assert _open_fd_count() == base_fds


def test_t3_bridge_stalled_client_times_out_without_fd_leak(
    tmp_path: Path, sock_dir: Path
) -> None:
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"payload")
    sock = sock_dir / "bridge.sock"
    with chat(tmp_path / "data", MockAdapter(), MockRuntime()) as (_, router):
        base_fds = _open_fd_count()
        bridge = T3Bridge(router, socket_path=sock, io_timeout=0.15)
        client = _send_stalled_fd(bridge.socket_path, sample)
        try:
            started = time.monotonic()
            bridge.close()
            assert time.monotonic() - started < 1.5
        finally:
            client.close()
        assert _open_fd_count() == base_fds


def test_runtime_rejected_dispatch_does_not_suppress_reply_hint(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, system_prompt="", reply_hint="HINT")
    thread_id = runtime.start("USE --after TOKEN")
    fake.failures[DISPATCH_TAG] = [
        {"_tag": "OrchestrationV2DispatchCommandError", "message": "Provider busy"}
    ]
    with pytest.raises(RuntimeError, match="Provider busy"):
        runtime.turn(thread_id, "first", {})

    # Even if T3 history later mentions the prompt text, it was never accepted by T3
    # on a successful turn, so reply_hint must still be prepended.
    fake.messages[thread_id] = [{"id": "u-0", "text": "quoted: USE --after TOKEN"}]
    runtime.turn(thread_id, "second", {})
    assert fake.commands("message.dispatch")[-1]["text"] == "HINT\n\nsecond"


def test_runtime_bounds_pending_and_sent_prompt_caches(fake: FakeT3) -> None:
    runtime = T3Runtime(
        base_url=fake.base_url,
        project_id="proj-1",
        provider="codex",
        model="gpt-5-codex",
        token="secret",
        reply_hint="HINT",
        retry_delays=(),
        prompt_cache_cap=2,
    )
    # Pending prompts evict oldest when cap=2 is exceeded.
    t1 = runtime.start("SYS --after 1")
    t2 = runtime.start("SYS --after 2")
    t3 = runtime.start("SYS --after 3")
    runtime.turn(t1, "a", {})
    runtime.turn(t2, "b", {})
    runtime.turn(t3, "c", {})
    dispatches = fake.commands("message.dispatch")
    assert [d["text"] for d in dispatches] == [
        "a",
        "SYS --after 2\n\nb",
        "SYS --after 3\n\nc",
    ]

    # Adding a third sent prompt (t4) evicts t2 from _sent_prompts, keeping t3 and t4.
    t4 = runtime.start("SYS --after 4")
    runtime.turn(t4, "d", {})
    fake.messages[t2] = [{"id": "m-t2", "text": "SYS --after 2"}]
    fake.messages[t3] = [{"id": "m-t3", "text": "SYS --after 3"}]
    fake.messages[t4] = [{"id": "m-t4", "text": "SYS --after 4"}]
    runtime.turn(t2, "after-evict", {})
    runtime.turn(t3, "still-cached", {})
    runtime.turn(t4, "still-cached-4", {})
    assert [d["text"] for d in fake.commands("message.dispatch")[-3:]] == [
        "HINT\n\nafter-evict",
        "still-cached",
        "still-cached-4",
    ]


def test_watcher_ws_1009_clears_replay_cursor_when_idle(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_t3_client, "_OVERSIZE_RETRY_DELAY", 0.05)
    with watching(fake, tmp_path, settle_delay=0.0):
        # Establish sequence 10 with zero busy sessions.
        fake.shell_send(shell_snapshot(10), SYNCED)
        fake.shell_drop(1009, "message too big")
        fake.wait_for(lambda: len(fake.shell_payloads) == 2)
        assert fake.shell_payloads[1] == SHELL_BASE_PAYLOAD


def test_watcher_fire_due_isolates_subscription_lookup_errors(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2"):
            router.on_message("p1", key, "hi")
        real_subs = router.subscriptions_for
        calls = 0

        def flaky_subs(session_id: str) -> Any:
            nonlocal calls
            if session_id == "sess-1":
                calls += 1
                # First call is during _reconcile (succeeds); second is _fire_due (fails).
                if calls == 2:
                    raise ValueError("corrupt subscriptions.json")
            return real_subs(session_id)

        monkeypatch.setattr(router, "subscriptions_for", flaky_subs)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            fake.shell_send(
                shell_updated(shell_thread("sess-1", lastError="boom-1"), 2),
                shell_updated(shell_thread("sess-2", lastError="boom-2"), 3),
            )
            # sess-2 still delivers in the same batch; sess-1 retries and succeeds
            # without killing the watcher or reconnecting the WebSocket.
            assert sorted(_notices(adapter, 2)) == [
                ("k1", FAILED_NOTICE),
                ("k2", FAILED_NOTICE),
            ]
            assert len(fake.shell_payloads) == 1


def test_watcher_usage_limit_new_subscriber_does_not_double_notify_existing(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        core.ensure_thread("p1", "k2")
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.05, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)

            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r1", lastErrorClass="usage_limit"), 2
                )
            )
            assert _notices(adapter, 1) == [("k1", USAGE_NOTICE)]

            # Subscribe k2 while usage_limit is ongoing; next failure notifies only k2.
            router.subscribe("sess-1", "k2", channel="p1")
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r2", lastErrorClass="usage_limit"), 3
                )
            )
            assert _notices(adapter, 2) == [
                ("k1", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
            ]

            # Another consecutive usage_limit notifies neither k1 nor k2; sentinel proves it.
            router.on_message("p1", "k3", "hi")
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-1", run="r3", lastErrorClass="usage_limit"), 4
                ),
                shell_updated(shell_thread("sess-2", run="s1", lastError="done"), 5),
            )
            assert _notices(adapter, 3) == [
                ("k1", USAGE_NOTICE),
                ("k2", USAGE_NOTICE),
                ("k3", FAILED_NOTICE),
            ]


def test_watcher_early_seed_failure_reseeds_without_spamming_stale_failures(
    fake: FakeT3,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        real_subs = router.subscriptions_for
        fail_once = True

        def flaky_seed_subs(session_id: str) -> Any:
            nonlocal fail_once
            if session_id == "sess-2" and fail_once:
                fail_once = False
                raise OSError("transient read error during seed")
            return real_subs(session_id)

        monkeypatch.setattr(router, "subscriptions_for", flaky_seed_subs)
        with T3FailureWatcher(
            router, make_t3_runtime(fake), settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            stale = (
                shell_thread("sess-1", run="old-1", lastError="stale-1"),
                shell_thread(
                    "sess-2",
                    run="old-2",
                    lastError="stale-2",
                    lastErrorClass="usage_limit",
                ),
            )
            fake.shell_send(shell_snapshot(10, *stale), ack=False)
            # Failed initial seed must request a fresh cold snapshot (no afterSequence).
            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert fake.shell_payloads[1] == SHELL_BASE_PAYLOAD

            fake.shell_send(shell_snapshot(10, *stale), SYNCED)
            # Fresh failure on sess-3 notifies without any stale notices for sess-1/2.
            fake.shell_send(
                shell_updated(
                    shell_thread("sess-3", run="new-3", lastError="fresh"), 11
                )
            )
            assert _notices(adapter, 1) == [("k3", FAILED_NOTICE)]


def test_t3_backend_blocks_outbound_leaks_in_title_text_and_author(
    t3_server: FakeT3ChatServer,
) -> None:
    t3_server.seed_thread("thr-1", project_id="proj-a", title="Clean")
    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    secret = "ghp_" + "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX"
    env_dump = (
        'declare -x HOME="/root"\ndeclare -x PATH="/usr/bin"\ndeclare -x USER="root"'
    )

    with pytest.raises(OutboundLeakError) as title_exc:
        backend.open_thread("t3:proj-a", title=f"Title {secret}", text="clean")
    assert secret not in str(title_exc.value)

    with pytest.raises(OutboundLeakError) as open_text_exc:
        backend.open_thread("t3:proj-a", title="Clean", text=f"body {secret}")
    assert secret not in str(open_text_exc.value)

    with pytest.raises(OutboundLeakError) as post_text_exc:
        backend.post("thr-1", "t3", text=f"body {secret}")
    assert secret not in str(post_text_exc.value)

    with pytest.raises(OutboundLeakError) as author_secret_exc:
        backend.post("thr-1", "t3", text="clean", author=f"Bot {secret}")
    assert secret not in str(author_secret_exc.value)

    with pytest.raises(OutboundLeakError) as author_env_exc:
        backend.post("thr-1", "t3", text="clean", author=env_dump)
    assert "/root" not in str(author_env_exc.value)

    assert t3_server.requests == []


def test_t3_backend_list_threads_requests_200_parses_updated_at_and_marks_complete(
    t3_server: FakeT3ChatServer,
) -> None:
    t3_server.seed_thread(
        "thr-1",
        project_id="proj-a",
        project_name="Backend",
        title="Release train",
        busy=True,
    )
    t3_server.threads["thr-1"]["updatedAt"] = "2026-12-07T18:30:00.000Z"
    t3_server.seed_thread(
        "thr-2",
        project_id="proj-b",
        project_name="proj-b",
        title="Archived",
        status="done",
    )
    t3_server.threads["thr-2"]["updatedAt"] = "invalid-timestamp"

    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    page = backend.list_threads("t3", status="all")
    assert t3_server.requests[-1]["query"] == {"status": ["all"], "limit": ["200"]}
    expected_ts = datetime(2026, 12, 7, 18, 30, 0, tzinfo=UTC).timestamp()
    assert page == ThreadPage(
        threads=(
            ListedThread(
                channel_id="t3:proj-a",
                channel_label="Backend",
                id="thr-1",
                key="thr-1",
                status="open",
                title="Release train",
                active_at=expected_ts,
                busy=True,
            ),
            ListedThread(
                channel_id="t3:proj-b",
                channel_label="",
                id="thr-2",
                key="thr-2",
                status="done",
                title="Archived",
                active_at=0.0,
                busy=False,
            ),
        ),
        complete=True,
    )

    scoped = backend.list_threads("t3:proj-a", status="open")
    assert t3_server.requests[-1]["query"] == {
        "status": ["open"],
        "limit": ["200"],
        "projectId": ["proj-a"],
    }
    assert len(scoped.threads) == 1 and scoped.complete is True

    # 200 returned threads mark complete=False (source API cap reached).
    for idx in range(200):
        t3_server.seed_thread(f"bulk-{idx}", project_id="proj-bulk", title=f"T {idx}")
    capped = backend.list_threads("t3:proj-bulk", status="open")
    assert len(capped.threads) == 200
    assert capped.complete is False

    # Caller limit slices rows while still reporting source-cap completeness accurately.
    sliced = backend.list_threads("t3:proj-bulk", status="open", limit=5)
    assert t3_server.requests[-1]["query"]["limit"] == ["200"]
    assert len(sliced.threads) == 5
    assert sliced.complete is False
