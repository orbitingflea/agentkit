"""Behavior tests for `--after` receipts, reply hints, cursors, and history capping."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

import pytest
from support.chat import chat, wait_until
from support.t3_server import FakeT3, make_t3_runtime

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    Subscription,
    _web_cli,
)
from agentkit.chat._cli import build_parser
from agentkit.chat._listing import format_messages
from agentkit.chat.t3code import T3Runtime, t3_reply_hint
from agentkit.chat.testing import RecordingAdapter


def _tid(core: Core, key: str, project: str = "p1") -> str:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return thread.id


def _sub(router: Router, core: Core, key: str, sid: str) -> Subscription:
    matches = [
        sub for sub in router.subscribers_of(_tid(core, key)) if sub.session_id == sid
    ]
    assert len(matches) == 1
    return matches[0]


def _start(fn: Callable[..., object], *args: object, **kw: object) -> threading.Thread:
    worker = threading.Thread(target=fn, args=args, kwargs=kw)
    worker.start()
    return worker


def _join(worker: threading.Thread, *, timeout: float = 30.0) -> None:
    worker.join(timeout)
    assert not worker.is_alive()


def test_web_cli_passes_reply_hint_to_t3_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #192: agentkit chat web configures T3Runtime with reply_hint=t3_reply_hint(...).
    fake = FakeT3(token="")
    try:
        sock = tmp_path / "bridge.sock"
        cfg_path = tmp_path / "web.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "data_dir": str(tmp_path / "data"),
                    "socket_path": str(sock),
                    "port": 0,
                    "t3code": {"base_url": fake.base_url},
                }
            ),
            encoding="utf-8",
        )
        seen_runtimes: list[T3Runtime] = []

        class _DummyCM:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                for arg in args:
                    if isinstance(arg, T3Runtime):
                        seen_runtimes.append(arg)
                if isinstance(kwargs.get("runtime"), T3Runtime):
                    seen_runtimes.append(kwargs["runtime"])
                self.url = "http://127.0.0.1:0"

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        def fake_install_signals(
            stack: contextlib.ExitStack, stop: threading.Event
        ) -> None:
            _ = stack
            stop.set()

        import agentkit.chat.t3code as t3code_mod

        monkeypatch.setattr(_web_cli, "_install_signals", fake_install_signals)
        monkeypatch.setattr(_web_cli, "WebServer", _DummyCM)
        monkeypatch.setattr(t3code_mod, "T3Bridge", _DummyCM)
        monkeypatch.setattr(t3code_mod, "T3FailureWatcher", _DummyCM)
        assert _web_cli.run(["--config", str(cfg_path)]) == 0
        assert seen_runtimes

        fake.threads["t3-1"] = {"id": "t3-1", "deletedAt": None, "archivedAt": None}
        fake.messages["t3-1"] = [{"id": "m0", "text": "prior history"}]
        seen_runtimes[0].turn("t3-1", "[m-1] hi", {})
        assert (
            fake.commands("message.dispatch")[0]["text"]
            == f"{t3_reply_hint(sock)}\n\n[m-1] hi"
        )
    finally:
        fake.close()


def test_t3_runtime_sent_prompts_avoids_redundant_reply_hint_and_bounds_cache(
    tmp_path: Path,
) -> None:
    # New-12: turn-1 pending prompt is cached (bounded LRU) and recognized on turn 2
    # so reply_hint is not redundantly prepended until it falls out of T3's window or cache.
    fake = FakeT3()
    try:
        hint = t3_reply_hint(tmp_path / "bridge.sock")
        rt = make_t3_runtime(fake, system_prompt="", reply_hint=hint)
        with chat(tmp_path, MockAdapter(), rt) as (core, router):
            router.on_message("p1", "k1", "first")
            router.on_message("p1", "k1", "second")
            msgs = core.list_messages("p1", "k1")
            dispatches = fake.commands("message.dispatch")
            assert len(dispatches) == 2
            assert hint not in dispatches[0]["text"]
            # Turn 2 sees turn 1's DEFAULT_SYSTEM_PROMPT in T3 window -> no redundant hint.
            assert dispatches[1]["text"] == f"[{msgs[1].id}] second"

            # When turn 1 falls out of T3's window, reply_hint IS prepended.
            sid = fake.commands("thread.create")[0]["threadId"]
            fake.messages[sid] = [{"id": "m-later", "text": "unrelated history"}]
            router.on_message("p1", "k1", "third")
            msgs = core.list_messages("p1", "k1")
            assert (
                fake.commands("message.dispatch")[2]["text"]
                == f"{hint}\n\n[{msgs[2].id}] third"
            )

        # LRU cache evicts the oldest session once the cap is exceeded.
        rt_cap = make_t3_runtime(
            fake, system_prompt="", reply_hint=hint, prompt_cache_cap=2
        )
        sids: list[str] = []
        for _ in range(3):
            sids.append(rt_cap.start("Use post --after <msg_id>."))
            rt_cap.turn(sids[-1], "[m-1] turn 1", {})
        rt_cap.turn(sids[2], "[m-2] kept", {})
        rt_cap.turn(sids[0], "[m-2] evicted", {})
        recent = fake.commands("message.dispatch")[-2:]
        assert recent[0]["text"] == "[m-2] kept"
        assert recent[1]["text"] == f"{hint}\n\n[m-2] evicted"
    finally:
        fake.close()


def test_custom_system_prompt_without_after_still_sends_reply_hint(
    tmp_path: Path,
) -> None:
    fake = FakeT3()
    try:
        hint = t3_reply_hint(tmp_path / "bridge.sock")
        rt = make_t3_runtime(fake, system_prompt="", reply_hint=hint)
        with (
            Core(data_dir=tmp_path, adapter=MockAdapter()) as core,
            Router(
                core,
                runtime=rt,
                data_dir=tmp_path,
                system_prompt="Answer in one sentence.",
            ) as router,
        ):
            router.on_message("p1", "k1", "first")
            router.on_message("p1", "k1", "second")
            first, second = fake.commands("message.dispatch")
            assert "--after" not in first["text"]
            assert hint in second["text"]
    finally:
        fake.close()


def test_core_check_unread_is_cli_agnostic_while_router_names_after(
    tmp_path: Path,
) -> None:
    # Issue #193: Core delegates to ThreadStore.list_messages_after without --after,
    # while Router translates unknown expected_last_msg_id into --after wording.
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        with pytest.raises(ValueError, match=r"^Unknown message id: 'm-bad'$"):
            core.post("p1", "k1", "x", expected_last_msg_id="m-bad")
        session = router.session("sess-1")
        assert session is not None
        with pytest.raises(ValueError, match=r"^Unknown --after message id: 'm-bad'$"):
            session.post("x", after="m-bad")
        with pytest.raises(ValueError, match=r"^Unknown message id: 'm-bad-reply'$"):
            session.post("x", after=m1_id, reply_to="m-bad-reply")


def test_stale_m1_docs_updated_in_cli_help_and_docstrings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Issue #195: CLI edit help, docstrings, and README use m-1-a1b2c3 / [msg_id].
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["edit", "--help"])
    edit_help = capsys.readouterr().out
    assert "m-1-a1b2c3" in edit_help
    assert "(e.g. m-1)." not in edit_help
    assert format_messages.__doc__ is not None
    assert "[msg_id]" in format_messages.__doc__
    assert "[m-N]" not in format_messages.__doc__
    assert Core.open_thread.__doc__ is not None
    assert "`m-1`" not in Core.open_thread.__doc__
    assert Router.open_thread.__doc__ is not None
    assert "`m-1`" not in Router.open_thread.__doc__


def test_multi_subscription_missing_after_and_post_conflict_include_thread_flag(
    tmp_path: Path,
) -> None:
    # Issue #196: multi-subscription hints include --thread <thread_id>; single does not.
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "a")
        router.on_message("p1", "k2", "b")
        router.unsubscribe("sess-2", "k2")
        router.subscribe("sess-1", "k2")
        k1_id = _tid(core, "k1")
        session = router.session("sess-1")
        assert session is not None

        with pytest.raises(ValueError) as missing:
            session.post("x", thread="k1")
        assert f"run 'read --thread {k1_id}'" in str(missing.value)

        _, m2, _, _ = core.receive("p1", "k1", "newer")
        with pytest.raises(PostConflict) as inline:
            session.post("x", after="none", thread="k1")
        inline_err = str(inline.value)
        assert (
            "your draft is now stale and must NOT be re-sent unchanged." in inline_err
        )
        assert f"Pass --thread {k1_id} --after {m2.id} when posting." in inline_err
        assert inline_err.index(f"[{m2.id}] user: newer") < inline_err.index(
            f"--thread {k1_id} --after {m2.id}"
        )

        for i in range(21):
            core.receive("p1", "k1", f"flood-{i}")
        with pytest.raises(PostConflict) as over:
            session.post("x", after="none", thread="k1")
        assert str(over.value) == (
            "post rejected: 23 unread messages arrived (too large to inline); "
            "your draft is now stale and must NOT be re-sent unchanged. "
            f"Run 'read --thread {k1_id}' to read the new messages, "
            "then compose a fresh reply addressing them, "
            "or skip posting if no longer needed. "
            f"Pass --thread {k1_id} --after <latest_msg_id> when posting."
        )


def test_cursorless_subscribed_thread_delivers_all_more_than_50_buffered_messages(
    tmp_path: Path,
) -> None:
    # Issue #123: cursor is None starts at 0, not len(ids) - 50.
    entered, release = threading.Event(), threading.Event()
    turn_errors: list[BaseException] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "ext" and prompt.endswith("hold"):
            entered.set()
            if not release.wait(60):
                turn_errors.append(TimeoutError("timed out waiting for release"))

    runtime = MockRuntime(on_turn)
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.bind_thread("p1", "k-hold", "ext")
        core.ensure_thread("p1", "k-many")
        router.subscribe("ext", "k-many")
        k_many_id = _tid(core, "k-many")
        sub0 = _sub(router, core, "k-many", "ext")
        assert (sub0.thread_id, sub0.session_id, sub0.cursor_msg_id) == (
            k_many_id,
            "ext",
            None,
        )
        assert sub0.sub_gen >= 1
        worker = _start(router.on_message, "p1", "k-hold", "hold")
        try:
            assert entered.wait(30)
            for idx in range(55):
                router.on_message("p1", "k-many", f"msg-{idx}")
        finally:
            release.set()
            _join(worker)
        assert turn_errors == []
        k_many_turns = [
            p for sid, p, _ in runtime.calls if sid == "ext" and k_many_id in p
        ]
        assert len(k_many_turns) == 1
        assert "msg-0" in k_many_turns[0]
        assert "msg-54" in k_many_turns[0]
        msgs = core.list_messages("p1", "k-many")
        sub1 = _sub(router, core, "k-many", "ext")
        assert (sub1.thread_id, sub1.session_id, sub1.cursor_msg_id) == (
            k_many_id,
            "ext",
            msgs[-1].id,
        )
        assert sub1.sub_gen == sub0.sub_gen


def test_v2_integer_cursor_advances_monotonically_without_corrupt_id_repair(
    tmp_path: Path,
) -> None:
    # In v2, durable cursors are integer positions in L[t], so own posts advance
    # monotonically and never wake on agent-only logs.
    router_dir = tmp_path / "router"
    runtime = MockRuntime()
    with chat(router_dir, MockAdapter(), runtime) as (core, router):
        router.bind_thread("p1", "k1", "s1")
        thread = core.find_thread_by_key("p1", "k1")
        assert thread is not None
        session = router.session("s1")
        assert session is not None
        m1_id = session.post("own post", after="none")
        router.wake(thread.id, sync=True)
        assert runtime.calls == []
        sub = _sub(router, core, "k1", "s1")
        assert (sub.thread_id, sub.session_id, sub.cursor_msg_id) == (
            thread.id,
            "s1",
            m1_id,
        )
        assert sub.sub_gen >= 1


def test_replacement_session_on_user_only_thread_caps_history_at_50_messages(
    tmp_path: Path,
) -> None:
    # Issue #265: when the only subscriber leaves a long user-only thread, the
    # replacement session treats prior delivered messages as capped 50-message
    # history rather than fresh unread input, and a racing subscriber starts at
    # the pre-spawn baseline rather than replaying the full user-only log.
    runtime = MockRuntime()
    with chat(tmp_path / "spawn", MockAdapter(), runtime) as (core, router):
        for idx in range(60):
            router.on_message("p1", "k1", f"msg-{idx:02d}")
        router.unsubscribe("sess-1", "k1")

        router.on_message("p1", "k1", "fresh-60")
        msgs = core.list_messages("p1", "k1")
        sid, prompt, _ = runtime.calls[-1]
        assert sid == "sess-2"
        assert prompt == (
            "Messages already in this thread:\n"
            + format_messages(msgs[10:60])
            + f"\n\n[{msgs[60].id}] fresh-60"
        )

    # Trade-off 4 (Spec A I-A1): mid-turn self-unsubscribe retains pre-turn cur on the
    # vacant row so no human message is stranded; sess-2 spawns with capped 50-message
    # history plus msg-59, and fresh-60 then delivers cleanly to sess-2.
    holder: list[Router] = []

    def on_turn_unsub(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and "msg-59" in prompt:
            holder[0].unsubscribe("sess-1", "k1")

    rt_unsub = MockRuntime(on_turn_unsub)
    with chat(tmp_path / "self_unsub", MockAdapter(), rt_unsub) as (core, router):
        holder.append(router)
        for idx in range(60):
            router.on_message("p1", "k1", f"msg-{idx:02d}")
        wait_until(lambda: any(sid == "sess-2" for sid, _, _ in rt_unsub.calls))
        router.on_message("p1", "k1", "fresh-60")
        wait_until(lambda: sum(sid == "sess-2" for sid, _, _ in rt_unsub.calls) == 2)
        msgs = core.list_messages("p1", "k1")
        s2_prompts = [p for sid, p, _ in rt_unsub.calls if sid == "sess-2"]
        assert s2_prompts == [
            (
                "Messages already in this thread:\n"
                + format_messages(msgs[9:59])
                + f"\n\n[{msgs[59].id}] msg-59"
            ),
            f"[{msgs[60].id}] fresh-60",
        ]

    # Racing subscriber during replacement spawn receives only the new message.
    entered, release = threading.Event(), threading.Event()
    starts = {"n": 0}

    class _PauseSecondStart(MockRuntime):
        def start(self, system_prompt: str) -> str:
            starts["n"] += 1
            if starts["n"] == 2:
                entered.set()
                assert release.wait(5)
            return super().start(system_prompt)

    rt_race = _PauseSecondStart()
    with chat(tmp_path / "race", MockAdapter(), rt_race) as (core, router):
        for idx in range(60):
            router.on_message("p1", "k1", f"msg-{idx:02d}")
        router.unsubscribe("sess-1", "k1")

        w = _start(router.on_message, "p1", "k1", "fresh-60")
        assert entered.wait(5)
        router.subscribe("winner", "k1")
        release.set()
        _join(w)
        wait_until(lambda: any(sid == "winner" for sid, _, _ in rt_race.calls))

        msgs = core.list_messages("p1", "k1")
        winner_prompts = [p for sid, p, _ in rt_race.calls if sid == "winner"]
        assert winner_prompts == [f"[{msgs[60].id}] fresh-60"]
