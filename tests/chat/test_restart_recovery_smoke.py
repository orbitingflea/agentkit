"""In-process Core + Router + MockAdapter + MockRuntime restart-recovery smoke test."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from support.chat import last_prompt_id, wait_until

from agentkit.chat import Core, MockAdapter, MockRuntime, Router, SessionInvalidError
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import Thread
from agentkit.chat.testing import RecordingAdapter


def _tid(core: Core, key: str, project: str = "p1") -> str:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return thread.id


def test_inprocess_core_router_restart_recovery_smoke(tmp_path: Path) -> None:
    """Full lifecycle -> cold rebuild -> dirty disk -> restart recovery -> clean restart."""
    adapter = RecordingAdapter()
    expired = {"done": False}
    holder: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        router = holder[0]
        if "trigger-rebuild" in prompt and not expired["done"]:
            expired["done"] = True
            raise SessionInvalidError("session expired")
        if "hello" in prompt:
            after = last_prompt_id(prompt)
            router.dispatch_command(
                sid, "post", {"text": "initial reply", "after": after}
            )
            router.dispatch_command(sid, "edit", {"last": True, "text": "edited reply"})
        elif "run-prompt" in prompt:
            router.dispatch_command(
                sid, "post", {"text": "prompt reply", "after": "none"}
            )

    rt1 = MockRuntime(on_turn)
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        with Router(core, runtime=rt1, data_dir=tmp_path) as router:
            holder.append(router)
            # 1. Ingest -> spawn -> post --after -> edit --last
            router.on_message("p1", "k1", "hello")
            assert [m.text for m in adapter.messages] == ["edited reply"]
            sub_before = router.subscribers_of(_tid(core, "k1"))
            assert len(sub_before) == 1
            orig_gen = sub_before[0].sub_gen

            # 2. open_thread --prompt (eager session start)
            opened = router.open_thread("p1", "Sibling", prompt="run-prompt")
            assert any(m.text == "prompt reply" for m in adapter.messages)
            assert core.on_close("p1", opened.key) is True

            # 3. SessionInvalidError cold rebuild preserving sub_gen & as_id
            router.on_message("p1", "k1", "trigger-rebuild")
            sub_after = router.subscribers_of(_tid(core, "k1"))
            assert len(sub_after) == 1
            assert sub_after[0].session_id != sub_before[0].session_id
            assert sub_after[0].sub_gen == orig_gen
            rebuilt_sid = sub_after[0].session_id

            # 4. Typing transition before clean shutdown
            router.set_session_busy(rebuilt_sid, True)
            assert _tid(core, "k1") in router.snapshot().emitted_busy_threads

        snap = router.snapshot()
        assert snap.closed
        assert not snap.active_sessions
        assert not snap.spawning_threads
        assert not snap.typing_in_flight_threads

        # 5. Simulate dirty state while Router is down:
        # (a) unread human message in existing subscribed thread k1
        core.receive("p1", "k1", "while-down-unread")
        # (b) B0-crashed open thread with log entries and zero router rows
        store = ThreadStore(tmp_path)
        store.create_empty_log("p1", "b0-open")
        store.append_message("p1", "b0-open", "user", "orphan-open-msg")
        store.save("p1", Thread("b0-open", "k-open", "OpenCrash", "", "open"))
        # (c) Done thread with log entries and zero router rows (must stay quiet)
        store.create_empty_log("p1", "b0-done")
        store.append_message("p1", "b0-done", "user", "orphan-done-msg")
        store.save("p1", Thread("b0-done", "k-done", "DoneCrash", "", "done"))

    # 6. Fresh Core + Router restart recovers unread + B0 open, leaves done quiet
    rt2 = MockRuntime()
    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core2,
        Router(core2, runtime=rt2, data_dir=tmp_path) as router2,
    ):
        wait_until(
            lambda: len(rt2.calls) >= 2 and not router2.snapshot().active_sessions
        )
        prompts = "\n".join(p for _, p, _ in rt2.calls)
        assert "while-down-unread" in prompts
        assert "orphan-open-msg" in prompts
        assert "orphan-done-msg" not in prompts
        assert any(sid == rebuilt_sid for sid, _, _ in rt2.calls)
        k1_sub = router2.subscribers_of(_tid(core2, "k1"))
        assert len(k1_sub) == 1
        assert k1_sub[0].session_id == rebuilt_sid
        assert k1_sub[0].sub_gen == orig_gen
        assert len(router2.subscribers_of("b0-open")) == 1
        assert router2.subscribers_of("b0-done") == []

    # 7. Second clean restart must emit zero wakes / zero turns / zero spawns
    rt3 = MockRuntime()
    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core3,
        Router(core3, runtime=rt3, data_dir=tmp_path) as router3,
    ):
        assert not router3.snapshot().active_sessions
        assert not router3.snapshot().spawning_threads
        assert rt3.started == []
        assert rt3.calls == []
