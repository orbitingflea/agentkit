"""Tests for bot-opened sibling threads across Core, CLI, T3 bridge, and autotitle."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, wait_until

from agentkit.chat import Core, MockAdapter, MockRuntime, Router, ThreadSummary
from agentkit.chat._store import ThreadStore
from agentkit.chat.testing import RecordingAdapter, TurnCallback

P = "p1"


def _open_chat(
    tmp_path: Path,
    adapter: MockAdapter | RecordingAdapter | None = None,
    on_turn: TurnCallback | None = None,
) -> tuple[Core, Router, RecordingAdapter, MockRuntime]:
    active = adapter or RecordingAdapter()
    runtime = MockRuntime(on_turn)
    core = Core(data_dir=tmp_path, adapter=active)
    router = Router(core, runtime=runtime, data_dir=tmp_path)
    return core, router, cast(RecordingAdapter, active), runtime


def _session(router: Router, key: str) -> str:
    thread = router.core.find_thread_by_key(P, key)
    assert thread is not None
    subs = router.subscribers_of(thread.id)
    assert len(subs) <= 1
    return subs[0].session_id if subs else ""


def test_lazy_open_seeds_opener_and_siblings_on_first_reply(tmp_path: Path) -> None:
    adapter_ref: list[RecordingAdapter] = []
    adapter = RecordingAdapter(
        on_send=lambda _p, _k, text: adapter_ref[0].create_log.append(f"send {text}"),
    )
    adapter_ref.append(adapter)
    core, router, _, runtime = _open_chat(tmp_path, adapter=adapter)
    with core, router:
        router.on_message(P, "sib", "hello")
        summary = router.open_thread(P, "  Plan\n review ", "Shall we plan?")
        assert summary == ThreadSummary(key="t-1", title="Plan review", status="open")
        assert adapter.create_log == [
            "enter Plan review",
            "send Shall we plan?",
            "exit",
        ]
        assert len(runtime.started) == 1 and _session(router, "t-1") == ""
        m1_id = core.list_messages(P, "t-1")[0].id
        assert core.read(P, "t-1") == f"[{m1_id}] agent: Shall we plan?"

        router.on_message(P, "t-1", "yes")
        router.on_message(P, "t-1", "and then?")
        msgs = core.list_messages(P, "t-1")
        assert [call[1] for call in runtime.calls[1:]] == [
            (
                "Other open threads in this project:\n- [sib]\n\n"
                f"Messages already in this thread:\n[{m1_id}] agent: Shall we plan?\n\n"
                f"[{msgs[1].id}] yes"
            ),
            f"[{msgs[2].id}] and then?",
        ]
        assert runtime.calls[1][0] == runtime.calls[2][0] == _session(router, "t-1")


def test_eager_open_runs_prompt_before_racing_reply(tmp_path: Path) -> None:
    release, entered = threading.Event(), threading.Event()
    adapter_ref: list[RecordingAdapter] = []

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("Do the thing"):
            entered.set()
            assert release.wait(5)

    adapter = RecordingAdapter(
        on_send=lambda _p, _k, text: adapter_ref[0].create_log.append(f"send {text}"),
    )
    adapter_ref.append(adapter)
    core, router, _, runtime = _open_chat(tmp_path, adapter=adapter, on_turn=on_turn)
    with core, router:
        router.on_message(P, "sib", "hello")
        results: list[ThreadSummary] = []
        opener = threading.Thread(
            target=lambda: results.append(
                router.open_thread(P, "Eager", "Kickoff", prompt="Do the thing")
            )
        )
        opener.start()
        assert entered.wait(5)
        assert adapter.create_log == ["enter Eager", "send Kickoff", "exit"]
        replied = threading.Event()
        reply = threading.Thread(
            target=lambda: (router.on_message(P, "t-1", "hi"), replied.set())
        )
        reply.start()
        assert replied.wait(5)
        msgs = core.list_messages(P, "t-1")
        m1_id, m2_id = msgs[0].id, msgs[1].id
        assert core.read(P, "t-1") == f"[{m1_id}] agent: Kickoff\n[{m2_id}] user: hi"
        assert len(runtime.calls) == 2
        release.set()
        opener.join(5)
        reply.join(5)
        assert results[0].key == "t-1"
        wait_until(lambda: len(runtime.calls) == 3)

        session = _session(router, "t-1")
        assert [call[:2] for call in runtime.calls[1:]] == [
            (
                session,
                (
                    "Other open threads in this project:\n- [sib]\n\n"
                    f"Messages already in this thread:\n[{m1_id}] agent: Kickoff\n\n"
                    "Do the thing"
                ),
            ),
            (session, f"Other open threads in this project:\n- [sib]\n\n[{m2_id}] hi"),
        ]
        assert len(runtime.started) == 2
        assert core.read(P, "t-1") == f"[{m1_id}] agent: Kickoff\n[{m2_id}] user: hi"


def test_eager_open_without_opener_and_with_files(tmp_path: Path) -> None:
    attachment = tmp_path / "a.txt"
    attachment.write_text("a")
    core, router, adapter, runtime = _open_chat(tmp_path / "data")
    with core, router:
        assert router.open_thread(P, "Solo", prompt="Start").key == "t-1"
        assert runtime.calls[0][1] == "Start"
        assert core.read(P, "t-1") == ""
        assert router.open_thread(P, "Files", files=[str(attachment)]).key == "t-2"
        assert [tuple(n for n, _ in f) for f in adapter.files] == [("a.txt",)]
        m1_id = core.list_messages(P, "t-2")[0].id
        assert core.read(P, "t-2") == f"[{m1_id}] agent: [attachment] a.txt"


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((P, " \n "), {"text": "x"}, ValueError, "title must be non-empty"),
        (("a/b", "T", "x"), {}, ValueError, "Invalid project"),
        ((P, "T", "  "), {}, ValueError, "needs text, files, or prompt"),
        ((P, "T", "x"), {"prompt": 5}, TypeError, "prompt must be a string"),
        ((P, "T"), {"files": ["/nonexistent/f"]}, ValueError, "Cannot attach"),
        ((P, "T"), {"files": "f"}, TypeError, "files must be a sequence"),
        ((P, "T", "x"), {"session_id": ""}, ValueError, "session_id must be"),
        ((P, "T", "x"), {"session_id": "s", "prompt": "go"}, ValueError, "combined"),
    ],
)
def test_open_thread_rejects_bad_input_before_creating(
    tmp_path: Path,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    error: Any,
    match: str,
) -> None:
    core, router, adapter, _ = _open_chat(tmp_path)
    with core, router, pytest.raises(error, match=match):
        router.open_thread(*args, **kwargs)
    assert adapter.create_log == []
    assert ThreadStore(tmp_path).list_all(P) == []


def test_open_thread_requires_capable_adapter_and_runtime(tmp_path: Path) -> None:
    core, router, _, _ = _open_chat(tmp_path / "a", adapter=MockAdapter())
    with core, router, pytest.raises(ValueError, match="does not support opening"):
        router.open_thread(P, "T", "x")

    core, router, _, _ = _open_chat(
        tmp_path / "b", adapter=RecordingAdapter(supports_files=False)
    )
    with core, router, pytest.raises(ValueError, match="does not support file"):
        router.open_thread(P, "T", files=[str(tmp_path)])

    adapter_ref: list[RecordingAdapter] = []
    rec = RecordingAdapter(
        on_send=lambda _p, _k, text: adapter_ref[0].create_log.append(f"send {text}"),
    )
    adapter_ref.append(rec)
    core, router, adapter, runtime = _open_chat(tmp_path / "c", adapter=rec)
    cast(Any, runtime).can_start = False
    with core, router:
        with pytest.raises(ValueError, match="cannot start"):
            router.open_thread(P, "T", "x")
        assert router.open_thread(P, "T", "x", session_id="ext-1").key == "t-1"
        router.on_message(P, "t-1", "hi")
        assert runtime.started == [] and runtime.calls[0][0] == "ext-1"
        assert adapter.create_log == ["enter T", "send x", "exit"]
        assert [m.text for m in adapter.messages] == ["x"]


def test_session_id_is_reserved_while_opening(tmp_path: Path) -> None:
    seen: list[object] = []
    router_ref: list[Router] = []

    def inside(_p: str, _t: str, _k: str) -> None:
        seen.append(router_ref[0].session("ext-1"))
        with pytest.raises(ValueError, match="already bound"):
            router_ref[0].bind_thread(P, "other", "ext-1")

    adapter = RecordingAdapter(on_create_thread=inside)
    core, router, _, runtime = _open_chat(tmp_path, adapter=adapter)
    router_ref.append(router)
    with core, router:
        router.bind_thread(P, "k0", "ext-0")
        router.open_thread(P, "T", "x", session_id="ext-1")
        assert seen == [None]
        session = router.session("ext-1")
        assert session is not None and session.thread_id != ""
        router.on_message(P, "t-1", "hi")
        m2_id = core.list_messages(P, "t-1")[-1].id
        assert runtime.started == []
        assert runtime.calls[0][:2] == (
            "ext-1",
            f"Other open threads in this project:\n- [k0]\n\n[{m2_id}] hi",
        )
        router.open_thread(P, "T2", "y", session_id="ext-0")
        assert {s.thread_id for s in router.subscriptions_for("ext-0")} == {
            cast(Any, core.find_thread_by_key(P, "k0")).id,
            cast(Any, core.find_thread_by_key(P, "t-2")).id,
        }


def test_failures_after_creation_name_the_key(tmp_path: Path) -> None:
    fail_send = {"armed": True}

    def on_send(_p: str, _k: str, _t: str) -> None:
        if fail_send["armed"]:
            raise RuntimeError("send broke")

    def on_turn(_sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if prompt.endswith("boom"):
            raise RuntimeError("runtime down")

    adapter = RecordingAdapter(on_send=on_send)
    core, router, _, runtime = _open_chat(tmp_path, adapter=adapter, on_turn=on_turn)
    with core, router:
        with pytest.raises(RuntimeError, match="'t-1' but posting .*send broke"):
            router.open_thread(P, "T", "x")
        assert [t.key for t in core.list_threads(P)] == ["t-1"]
        fail_send["armed"] = False

        with pytest.raises(RuntimeError, match="'t-2' but starting .*runtime down"):
            router.open_thread(P, "T", prompt="boom")
        router.on_message(P, "t-2", "retry")
        assert runtime.calls[-1][0] == _session(router, "t-2") != ""

        adapter.next_thread_key = "t-1"
        with pytest.raises(ValueError, match="already exists"):
            router.open_thread(P, "T", "x")
        adapter.next_thread_key = None
        assert adapter.create_log[-1] == "exit"


def test_close_waits_for_in_flight_eager_turn_and_rejects_new_work(
    tmp_path: Path,
) -> None:
    release, entered = threading.Event(), threading.Event()

    def on_turn(_sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        entered.set()
        assert release.wait(5)

    core, router, adapter, _ = _open_chat(tmp_path, on_turn=on_turn)
    opener = threading.Thread(target=lambda: router.open_thread(P, "T", prompt="go"))
    opener.start()
    assert entered.wait(5)
    closer = threading.Thread(target=lambda: (router.close(), core.close()))
    closer.start()
    closer.join(0.15)
    assert closer.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        router.open_thread(P, "T", "x")
    release.set()
    opener.join(5)
    closer.join(5)
    assert not opener.is_alive() and not closer.is_alive()
    assert router.snapshot().active_sessions == frozenset()
    assert adapter.create_log == ["enter T", "exit"]


def test_open_thread_eager_respects_racing_bind_thread(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    class SlowStartRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            started.set()
            assert release.wait(timeout=5)
            return super().start(system_prompt)

    runtime = SlowStartRuntime()
    errors: list[RuntimeError] = []

    def run_open() -> None:
        try:
            router.open_thread(P, "Race", "hi", prompt="work")
        except RuntimeError as exc:
            errors.append(exc)

    with chat(tmp_path, RecordingAdapter(), runtime) as (_, router):
        worker = threading.Thread(target=run_open)
        worker.start()
        assert started.wait(timeout=5)
        router.bind_thread(P, "t-1", "bound-ext")
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert len(errors) == 1
        assert router.session("bound-ext") is not None
        router.on_message(P, "t-1", "hello bound")
        assert runtime.calls[-1][0] == "bound-ext"


def test_open_thread_reserved_session_hidden_until_opener_logged(
    tmp_path: Path,
) -> None:
    seen_during_send: list[Any] = []
    router_ref: list[Router] = []
    adapter = RecordingAdapter(
        on_send=lambda _p, _k, _t: seen_during_send.append(
            router_ref[0].session("ext-1")
        )
    )
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        router_ref.append(router)
        router.open_thread(P, "Bound", "opener", session_id="ext-1")
        assert seen_during_send == [None]
        assert router.session("ext-1") is not None
