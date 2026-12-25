"""Tests for Core and Router lifecycle, close barriers, and start/rebuild errors."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, is_msg_id, last_prompt_id, wait_until

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    Router,
    SessionInvalidError,
    Thread,
)
from agentkit.chat._ipc import send_command
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.testing import RecordingAdapter


def _saved_sessions(data_dir: Path) -> list[str | None]:
    path = data_dir / "router" / "subscriptions.json"
    return [row["session_id"] for row in json.loads(path.read_text())["rows"]]


def _cli(env: Mapping[str, str], cmd: str, **args: object) -> dict[str, object]:
    return send_command(env[ENV_SOCKET], env[ENV_TOKEN], cmd, dict(args))


def _sessions(router: Router, core: Core, project: str, key: str) -> list[str]:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return [sub.session_id for sub in router.subscribers_of(thread.id)]


def _socket_closed(sock_path: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(sock_path)
    except OSError:
        return True
    return False


def test_cold_rebuild_thread_without_jsonl(tmp_path: Path) -> None:
    from agentkit.chat._router_store import RouterStore, Row

    store = ThreadStore(tmp_path)
    store.save(
        "p1",
        Thread(
            id="legacy1",
            key="k-old",
            title="Old",
            session_id="",
            status="open",
        ),
    )
    RouterStore(tmp_path).save(
        (Row("legacy1", "old-sess", -1, False, "old-sess", 1),), 2
    )

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "old-sess":
            raise SessionInvalidError("stale")

    runtime = MockRuntime(on_turn=on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.on_message("p1", "k-old", "resume")
        m1_id = core.list_messages("p1", "k-old")[0].id
    assert runtime.calls[-1][0] == "sess-1"
    assert runtime.calls[-1][1] == (
        "[Session rebuilt after reset. Use `agentkit chat read` to inspect earlier "
        f"messages if needed.]\n\n[{m1_id}] resume"
    )


def test_first_turn_session_invalid_does_not_loop(tmp_path: Path) -> None:
    adapter = MockAdapter()

    def always_invalid(_sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        raise SessionInvalidError("broken runtime")

    runtime = MockRuntime(on_turn=always_invalid)
    with (
        chat(tmp_path, adapter, runtime) as (_, router),
        pytest.raises(SessionInvalidError),
    ):
        router.on_message("p1", "k1", "hello")
    assert len(runtime.started) == 1


def test_close_is_idempotent_and_rejects_post_close_messages(tmp_path: Path) -> None:
    adapter = MockAdapter()
    runtime = MockRuntime()
    core = Core(data_dir=tmp_path, adapter=adapter)
    router = Router(core, runtime=runtime, data_dir=tmp_path)
    router.close()
    router.close()
    core.close()
    core.close()
    with pytest.raises(RuntimeError, match="closed"):
        router.on_message("p1", "k1", "too late")
    assert ThreadStore(tmp_path).list_all("p1") == []
    assert runtime.started == []


def test_retried_first_turn_reopens_closed_thread(tmp_path: Path) -> None:
    adapter = MockAdapter()
    attempts = {"count": 0}

    class FlakyStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("transient start failure")
            return super().start(system_prompt)

    runtime = FlakyStartRuntime()
    with chat(tmp_path, adapter, runtime) as (core, router):
        with pytest.raises(RuntimeError, match="transient"):
            router.on_message("p1", "k1", "first try")
        # Core logs the message before the router starts a session.
        assert [m.text for m in core.list_messages("p1", "k1")] == ["first try"]
        assert core.on_close("p1", "k1") is True
        router.on_message("p1", "k1", "retry")
        assert core.list_threads("p1")[0].status == "open"
        assert [m.text for m in core.list_messages("p1", "k1")] == [
            "first try",
            "retry",
        ]
        # The new session also sees the message whose first start failed.
        msgs = core.list_messages("p1", "k1")
        assert runtime.calls[0][1].endswith(
            f"[{msgs[0].id}] first try\n\n[{msgs[1].id}] retry"
        )


@pytest.mark.parametrize("bad_sid", ["", None, 99])
def test_runtime_start_rejects_empty_or_non_string_session_id(
    tmp_path: Path, bad_sid: object
) -> None:
    class BadStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            _ = system_prompt
            return cast(Any, bad_sid)

    with chat(tmp_path / "start", MockAdapter(), BadStartRuntime()) as (core, router):
        with pytest.raises(ValueError, match="non-empty string session_id"):
            router.on_message("p1", "k1", "hi")
        assert _sessions(router, core, "p1", "k1") == []
        assert [m.text for m in core.list_messages("p1", "k1")] == ["hi"]

    # Also verify cold rebuild rejects invalid session_id without overwriting disk.
    class BadRebuildRuntime(MockRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._n = 0

        def start(self, system_prompt: str) -> str:
            self._n += 1
            if self._n == 2:
                return cast(Any, bad_sid)
            return super().start(system_prompt)

        def turn(
            self,
            session_id: str,
            input_text: str,
            env: Mapping[str, str],
        ) -> None:
            if input_text.endswith("trigger"):
                raise SessionInvalidError("expired")
            return super().turn(session_id, input_text, env)

    with chat(tmp_path / "rebuild", MockAdapter(), BadRebuildRuntime()) as (
        core2,
        router2,
    ):
        router2.on_message("p2", "k2", "first")
        with pytest.raises(ValueError, match="non-empty string session_id"):
            router2.on_message("p2", "k2", "trigger")
        assert _sessions(router2, core2, "p2", "k2") == ["sess-1"]


def test_cold_rebuild_delays_start_and_session_save_until_turn_succeeds(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    rebuild_turn_fails = {"armed": True}
    core_ref: list[Core] = []

    def on_turn(sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if prompt.endswith("initial"):
            return
        if sid == "sess-1":
            raise SessionInvalidError("expired")
        if rebuild_turn_fails["armed"]:
            rebuild_turn_fails["armed"] = False
            raise RuntimeError("transient rebuild turn error")
        # Simulate concurrent rename and status update during rebuild turn.
        assert core_ref[0].on_rename("p1", "k1", "k1-renamed", "Renamed") is True
        _cli(env, "update-thread", status="done")

    runtime = MockRuntime(on_turn=on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        core_ref.append(core)
        router.on_message("p1", "k1", "initial")

        # 1. Spec A I-A5: one replacement commits sess-2 before its turn; failed turn
        # keeps sess-2 with fresh=True so retry delivers try-1 + try-2 without re-spawning.
        with pytest.raises(RuntimeError, match="transient rebuild turn error"):
            router.on_message("p1", "k1", "try-1")
        assert len(runtime.started) == 2
        assert _sessions(router, core, "p1", "k1") == ["sess-2"]

        # 2. Retry delivers both undelivered try-1 and try-2 with history on sess-2,
        # and keeps mid-turn metadata edits.
        router.on_message("p1", "k1", "try-2")
        msgs = core.list_messages("p1", "k1-renamed")
        assert len(runtime.started) == 2
        assert runtime.calls[-1][0] == "sess-2"
        final_prompt = runtime.calls[-1][1]
        assert (
            f"Messages already in this thread:\n[{msgs[0].id}] user: initial\n\n"
            in final_prompt
        )
        assert final_prompt.endswith(
            f"\n\n[{msgs[1].id}] try-1\n\n[{msgs[2].id}] try-2"
        )

        saved = store.find_by_key("p1", "k1-renamed")
        assert saved is not None
        assert _sessions(router, core, "p1", "k1-renamed") == ["sess-2"]
        assert saved.title == "Renamed"
        assert saved.status == "done"


def test_close_during_start_aborts_before_persisting_or_running_turn(
    tmp_path: Path,
) -> None:
    in_start = threading.Event()
    closed = threading.Event()

    class BlockingStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            in_start.set()
            assert closed.wait(timeout=3.0)
            return super().start(system_prompt)

    runtime = BlockingStartRuntime()
    core = Core(data_dir=tmp_path, adapter=MockAdapter())
    router = Router(core, runtime=runtime, data_dir=tmp_path)
    errors: list[BaseException] = []

    def run_msg() -> None:
        try:
            router.on_message("p1", "k1", "hello")
        except RuntimeError as exc:
            errors.append(exc)

    worker = threading.Thread(target=run_msg)
    worker.start()
    assert in_start.wait(timeout=2.0)
    closer = threading.Thread(target=router.close)
    closer.start()
    wait_until(lambda: router.snapshot().closed, timeout=2.0)
    closed.set()
    worker.join(timeout=3.0)
    closer.join(timeout=3.0)
    assert not worker.is_alive() and not closer.is_alive()
    core.close()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0])
    assert runtime.calls == []
    store = ThreadStore(tmp_path)
    saved = store.find_by_key("p1", "k1")
    assert saved is not None
    assert [m.text for m in store.list_messages("p1", saved.id)] == ["hello"]
    assert _saved_sessions(tmp_path) == [None]


def test_close_during_cold_rebuild_start_aborts_before_rebuild_turn(
    tmp_path: Path,
) -> None:
    in_start = threading.Event()
    closed = threading.Event()

    class BlockingRebuildStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            if self.started:
                in_start.set()
                assert closed.wait(timeout=3.0)
            return super().start(system_prompt)

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("second"):
            raise SessionInvalidError("expired")

    runtime = BlockingRebuildStartRuntime(on_turn=on_turn)
    core = Core(data_dir=tmp_path, adapter=MockAdapter())
    router = Router(core, runtime=runtime, data_dir=tmp_path)
    router.on_message("p1", "k1", "first")
    errors: list[BaseException] = []

    def run_second() -> None:
        try:
            router.on_message("p1", "k1", "second")
        except RuntimeError as exc:
            errors.append(exc)

    worker = threading.Thread(target=run_second)
    worker.start()
    assert in_start.wait(timeout=2.0)
    closer = threading.Thread(target=router.close)
    closer.start()
    wait_until(lambda: router.snapshot().closed, timeout=2.0)
    closed.set()
    worker.join(timeout=3.0)
    closer.join(timeout=3.0)
    assert not worker.is_alive() and not closer.is_alive()
    msgs = core.list_messages("p1", "k1")
    core.close()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0])
    assert len(runtime.started) == 2
    assert [(sid, prompt) for sid, prompt, _ in runtime.calls] == [
        ("sess-1", f"[{msgs[0].id}] first"),
        ("sess-1", f"[{msgs[1].id}] second"),
    ]
    assert _saved_sessions(tmp_path) == ["sess-1"]


def test_concurrent_core_close_waits_for_in_flight_adapter_send(
    tmp_path: Path,
) -> None:
    in_send = threading.Event()
    release_send = threading.Event()
    send_done = threading.Event()
    sock_paths: list[str] = []

    def on_send(_project: str, _key: str, _text: str) -> None:
        in_send.set()
        assert release_send.wait(timeout=3.0)
        send_done.set()

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        sock_paths.append(env[ENV_SOCKET])
        _cli(env, "post", text="slow reply", after=last_prompt_id(prompt))

    core = Core(data_dir=tmp_path, adapter=RecordingAdapter(on_send=on_send))
    router = Router(core, runtime=MockRuntime(on_turn=on_turn), data_dir=tmp_path)
    msg_t = threading.Thread(target=router.on_message, args=("p1", "k1", "hi"))
    msg_t.start()
    assert in_send.wait(timeout=2.0)

    c1_done = threading.Event()
    c2_done = threading.Event()
    c1 = threading.Thread(target=lambda: (router.close(), core.close(), c1_done.set()))
    c1.start()
    wait_until(lambda: _socket_closed(sock_paths[0]), timeout=2.0)
    c2 = threading.Thread(target=lambda: (router.close(), core.close(), c2_done.set()))
    c2.start()
    assert not c1_done.wait(timeout=0.08)
    assert not c2_done.wait(timeout=0.08)

    release_send.set()
    c1.join(timeout=3.0)
    c2.join(timeout=3.0)
    msg_t.join(timeout=3.0)
    assert send_done.is_set()
    assert c1_done.is_set()
    assert c2_done.is_set()
    assert not Path(sock_paths[0]).parent.exists()


@pytest.mark.parametrize(
    ("via", "action"),
    [("core", "post"), ("session", "post"), ("session", "notify")],
)
def test_close_drains_in_flight_public_post(
    tmp_path: Path, via: str, action: str
) -> None:
    in_send = threading.Event()
    release_send = threading.Event()
    sock_paths: list[str] = []

    def on_send(_project: str, _key: str, text: str) -> None:
        if text == "slow":
            in_send.set()
            assert release_send.wait(timeout=3.0)

    def on_turn(_sid: str, _prompt: str, env: Mapping[str, str]) -> None:
        sock_paths.append(env[ENV_SOCKET])

    adapter = RecordingAdapter(on_send=on_send, on_notify=on_send)
    core = Core(data_dir=tmp_path, adapter=adapter)
    router = Router(core, runtime=MockRuntime(on_turn=on_turn), data_dir=tmp_path)
    router.on_message("p1", "k1", "hi")
    m1_id = core.list_messages("p1", "k1")[0].id
    session = router.session("sess-1")
    assert session is not None
    results: list[str | None] = []
    calls = {
        ("core", "post"): lambda: core.post("p1", "k1", "slow"),
        ("session", "post"): lambda: session.post("slow", after=m1_id),
        ("session", "notify"): lambda: session.notify("slow"),
    }
    call = calls[(via, action)]
    post_t = threading.Thread(target=lambda: results.append(call()))
    post_t.start()
    assert in_send.wait(timeout=2.0)

    close_done = threading.Event()
    close_t = threading.Thread(
        target=lambda: (router.close(), core.close(), close_done.set())
    )
    close_t.start()
    # IPC shutdown alone can take a poll interval; wait it out so the check
    # below proves close() blocks on the public post itself.
    wait_until(lambda: not Path(sock_paths[0]).parent.exists(), timeout=2.0)
    assert not close_done.wait(timeout=0.08)

    release_send.set()
    close_t.join(timeout=3.0)
    assert close_done.is_set()
    # The in-flight send finished (and a post logged) before close() returned.
    logged = ["hi", "slow"] if action == "post" else ["hi"]
    store = ThreadStore(tmp_path)
    saved = store.find_by_key("p1", "k1")
    assert saved is not None
    assert [m.text for m in store.list_messages("p1", saved.id)] == logged
    post_t.join(timeout=3.0)
    if action == "post":
        assert len(results) == 1 and results[0] is not None and is_msg_id(results[0], 2)
    else:
        assert results == [None]
    for call in (
        lambda: core.post("p1", "k1", "x"),
        lambda: session.post("x"),
        lambda: session.notify("x"),
        lambda: router.session("sess-1"),
    ):
        with pytest.raises(RuntimeError, match="(Core|Router) is closed"):
            call()
