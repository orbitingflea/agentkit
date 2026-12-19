"""Regression tests for Core, Router, CLI, and T3 Watcher issue fixes."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat, wait_until

from agentkit.chat import Core, MockAdapter, MockRuntime, Router, SessionInvalidError
from agentkit.chat._cli import build_parser, run_cli
from agentkit.chat._ipc import send_command
from agentkit.chat._prompts import format_delta, format_reply_tag
from agentkit.chat._router_store import RouterStore
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN, Thread
from agentkit.chat.testing import RecordingAdapter


def test_cli_list_validation_delegates_to_parse_list_query(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Issue #460: CLI list validation catches --since/--until/--limit via parse_list_query."""
    parser = build_parser()
    for argv, expected in (
        (["list", "--since", "not-a-time"], "Invalid time value"),
        (
            ["list", "--since", "1h", "--until", "2h"],
            "--since must be earlier than --until",
        ),
        (["list", "--limit", "201"], "--limit must be <="),
        (
            ["list", "--all", "--channel", "p1"],
            "--all cannot be combined with --channel",
        ),
    ):
        rc = run_cli(parser.parse_args(argv), socket_path="/nonexistent", token="tok")
        assert rc == 2
        assert expected in capsys.readouterr().err


def test_open_thread_adoption_floor_requires_ascii_digits(tmp_path: Path) -> None:
    """Issue #486: non-ASCII Unicode digits do not become an integer adoption_floor."""
    ad_unicode = RecordingAdapter(next_thread_key="\u0661\u0662\u0663")
    with Core(data_dir=tmp_path / "u", adapter=ad_unicode) as core:
        t_u = core.open_thread("p1", "Arabic digits", "hello")
        assert t_u.adoption_floor is None

    ad_ascii = RecordingAdapter(next_thread_key="123456")
    with Core(data_dir=tmp_path / "a", adapter=ad_ascii) as core:
        t_a = core.open_thread("p1", "ASCII digits", "hello")
        assert t_a.adoption_floor == 123456


def test_ensure_thread_validates_title_auto_before_creating_log(tmp_path: Path) -> None:
    """Issue #487: bad title_auto fails before creating an orphan .jsonl file."""
    with Core(data_dir=tmp_path, adapter=MockAdapter()) as core:
        for bad, exc_type in ((-1, ValueError), (True, TypeError), ("x", TypeError)):
            with pytest.raises(exc_type):
                core.ensure_thread("p1", "k1", title_auto=bad)  # type: ignore[arg-type]
    assert (
        list((tmp_path / "p1" / "threads").glob("*"))
        if (tmp_path / "p1").exists()
        else []
    ) == []


def test_startup_incomplete_scan_preserves_v2_and_blocks_v1_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #521: project-level scan error skips pruning on v2 and refuses v1 migration."""
    # Case 1: v2 subscriptions preserved when a project directory fails to scan
    d_v2 = tmp_path / "v2"
    with chat(d_v2, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        t1 = core.find_thread_by_key("p1", "k1")
        assert t1 is not None

    def failing_scan(
        self: Core, *, project_filter: Callable[[str], bool] | None = None
    ) -> list[tuple[str, str, Thread | Exception]]:
        return [("p1", "", OSError("transient EIO"))]

    monkeypatch.setattr(Core, "scan_threads", failing_scan)
    with (
        Core(data_dir=d_v2, adapter=MockAdapter()) as core2,
        Router(core2, runtime=MockRuntime(), data_dir=d_v2) as router2,
    ):
        assert len(router2.subscribers_of(t1.id)) == 1
    rows, _ = RouterStore(d_v2).load_v2()
    assert any(r.thread_id == t1.id for r in rows)

    # Case 2: v1 subscriptions refuse migration when scan is incomplete
    d_v1 = tmp_path / "v1"
    rdir = d_v1 / "router"
    rdir.mkdir(parents=True)
    v1_body = json.dumps(
        {
            "version": 1,
            "subscriptions": [
                {"thread_id": "t1", "session_id": "s1", "cursor_msg_id": None}
            ],
        }
    )
    sub_file = rdir / "subscriptions.json"
    sub_file.write_text(v1_body, encoding="utf-8")
    with (
        Core(data_dir=d_v1, adapter=MockAdapter()) as core3,
        pytest.raises(RuntimeError, match="incomplete scan"),
    ):
        Router(core3, runtime=MockRuntime(), data_dir=d_v1)
    assert sub_file.read_text(encoding="utf-8") == v1_body
    assert not (rdir / "subscriptions.v1.json").exists()


def test_startup_recovery_turn_can_call_dispatch_command_immediately(
    tmp_path: Path,
) -> None:
    """Issue #522: startup wakes run after Router.__init__ finishes binding attributes."""
    RouterStore(tmp_path).save((), 1)
    store = ThreadStore(tmp_path)
    store.create_empty_log("p1", "t-start")
    store.append_message("p1", "t-start", "user", "wake-me")
    store.save("p1", Thread("t-start", "k-start", "Start", "", "open"))

    dispatched: list[dict[str, Any]] = []

    def on_turn(_sid: str, _prompt: str, env: Mapping[str, str]) -> None:
        dispatched.append(
            send_command(env[ENV_SOCKET], env[ENV_TOKEN], "thread-id", {})
        )

    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core,
        Router(core, runtime=MockRuntime(on_turn), data_dir=tmp_path),
    ):
        wait_until(lambda: len(dispatched) == 1)
        assert dispatched == [{"thread_id": "t-start"}]


def test_reply_tag_consistency_and_supports_reply_false(tmp_path: Path) -> None:
    """Issue #523: reply tags match across receive/delta and respect supports_reply=False."""
    with Core(
        data_dir=tmp_path / "yes", adapter=RecordingAdapter(supports_reply=True)
    ) as core:
        t, m1, _, _ = core.receive("p1", "k1", "first", ext_id="e1")
        _, m2, body2, _ = core.receive(
            "p1",
            "k1",
            "replying",
            ext_id="e2",
            reply_to_ext_id="e1",
            reply_fallback="fallback",
        )
        _, m2_dup, body2_dup, _ = core.receive(
            "p1", "k1", "replying", ext_id="e2", reply_to_ext_id="e1"
        )
        assert m2_dup.id == m2.id
        assert body2 == body2_dup
        log = core.thread_log("p1", t.id)
        assert format_delta((), [m2], log) == body2
        assert format_reply_tag(m2, m1) in body2

    with (
        Core(
            data_dir=tmp_path / "no", adapter=RecordingAdapter(supports_reply=False)
        ) as core,
        Router(core, runtime=MockRuntime(), data_dir=tmp_path / "no") as router,
    ):
        ing = router.ingest_message(
            "p1", "k1", "hi", reply_to_ext_id="e1", reply_fallback="secret quote"
        )
        assert ing.message.reply_hint is None
        assert ing.formatted == f"[{ing.message.id}] hi"


def test_persist_failure_rolls_back_state_discards_session_and_rewakes_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issues #524 & #525: persist failure in spawn/rebuild rolls back, discards, and re-wakes."""
    discarded: list[str] = []

    class DiscardRuntime(MockRuntime):
        def discard(self, session_id: str) -> None:
            discarded.append(session_id)

    # 1. Spawn persist failure -> rollback + discard + recovers once save works
    real_save = RouterStore.save
    fail_once = {"flag": False}

    def flaky_save(self: RouterStore, rows: Any, next_sub_gen: int) -> None:
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise OSError("disk full")
        real_save(self, rows, next_sub_gen)

    monkeypatch.setattr(RouterStore, "save", flaky_save)
    rt = DiscardRuntime()
    with chat(tmp_path / "spawn", MockAdapter(), rt) as (_core, router):
        ing = router.ingest_message("p1", "k1", "first")
        fail_once["flag"] = True
        with pytest.raises(OSError, match="disk full"):
            router.dispatch_ingested(ing)
        assert discarded == ["sess-1"]
        assert router.subscribers_of(ing.thread.id) == []
        assert not router.snapshot().active_sessions
        assert not router.snapshot().spawning_threads
        # Next message succeeds and spawns a fresh session
        router.on_message("p1", "k1", "second")
        assert [s.session_id for s in router.subscribers_of(ing.thread.id)] == [
            "sess-2"
        ]

    # 2. Rebuild persist failure -> rollback + discard + sibling thread re-wakes
    discarded.clear()
    fail_rebuild = {"flag": True}
    holder_r2: list[Router] = []

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and "expire" in prompt:
            if fail_rebuild["flag"]:
                # Ingest sibling message only during k1's expire turn so it cannot be
                # delivered before the rebuild OSError rolls back and re-wakes k2.
                holder_r2[0].ingest_message("p1", "k2", "sibling-msg")
                fail_once["flag"] = True
                fail_rebuild["flag"] = False
            raise SessionInvalidError("gone")

    rt2 = DiscardRuntime(on_turn)
    with chat(tmp_path / "rebuild", MockAdapter(), rt2) as (core2, router2):
        holder_r2.append(router2)
        router2.on_message("p1", "k1", "a")
        router2.on_message("p1", "k2", "b")
        router2.unsubscribe("sess-2", "k2")
        router2.subscribe("sess-1", "k2")
        t1 = core2.find_thread_by_key("p1", "k1")
        t2 = core2.find_thread_by_key("p1", "k2")
        assert t1 is not None and t2 is not None
        with pytest.raises(OSError, match="disk full"):
            router2.on_message("p1", "k1", "expire")
        assert "sess-3" in discarded
        # State rolled back to sess-1, and k2 was re-woken to deliver sibling-msg
        wait_until(lambda: any("sibling-msg" in p for _, p, _ in rt2.calls))
        assert [s.session_id for s in router2.subscribers_of(t1.id)] == ["sess-1"]
        assert [s.session_id for s in router2.subscribers_of(t2.id)] == ["sess-1"]


def test_deliver_prompt_rebuild_retries_on_concurrent_sibling_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #508: sibling wake during prompt rebuild exercises the _rewake retry branch."""
    holder: list[Router] = []
    s2_started = False
    injected = False
    rebuild_log_reads = 0

    class TrackingRuntime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            nonlocal s2_started
            sid = super().start(system_prompt)
            if sid == "sess-2":
                s2_started = True
            return sid

    def on_turn(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and "kickoff" in prompt:
            holder[0].subscribe("sess-1", "k-sib")
            holder[0].unsubscribe("sess-1", "t-1")
            raise SessionInvalidError("expired during prompt")

    rt = TrackingRuntime(on_turn)
    with chat(tmp_path, RecordingAdapter(), rt) as (core, router):
        holder.append(router)
        core.ensure_thread("p1", "k-sib")
        sib = core.find_thread_by_key("p1", "k-sib")
        assert sib is not None
        real_thread_log = core.thread_log

        def hook_thread_log(project: str, thread_id: str) -> Any:
            nonlocal injected, rebuild_log_reads
            res = real_thread_log(project, thread_id)
            if s2_started and thread_id == sib.id:
                rebuild_log_reads += 1
                if not injected:
                    injected = True
                    # Runs AFTER _token_logs(old_sid) reads the empty log and BEFORE
                    # _rebuild reacquires self.lock, forcing old_sid in self._rewake.
                    router.ingest_message("p1", "k-sib", "concurrent-sibling-msg")
                    router.wake(sib.id, sync=False)
            return res

        monkeypatch.setattr(core, "thread_log", hook_thread_log)
        with pytest.raises(RuntimeError, match="Prompt rebuild lost"):
            router.open_thread("p1", "OpenTitle", prompt="kickoff")
        assert rebuild_log_reads >= 2
        wait_until(lambda: any("concurrent-sibling-msg" in p for _, p, _ in rt.calls))
        assert any(
            sid == "sess-2" and "concurrent-sibling-msg" in p for sid, p, _ in rt.calls
        )


def test_background_drain_unhandled_error_is_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #526: unhandled exceptions from background drain futures are logged at ERROR."""
    from agentkit.chat._router_automaton import RouterAutomaton

    def broken_pick(*_a: object, **_kw: object) -> None:
        raise RuntimeError("unhandled drain bug")

    with chat(tmp_path, MockAdapter(), MockRuntime()) as (_, router):
        ing = router.ingest_message("p1", "k1", "hello")
        monkeypatch.setattr(RouterAutomaton, "pick_drain_step", broken_pick)
        with caplog.at_level(logging.ERROR, logger="agentkit.chat._router_engine"):
            router.wake(ing.thread.id, sync=False)
            wait_until(
                lambda: any(
                    "Unhandled background drain error" in r.message
                    for r in caplog.records
                )
            )
            assert any(
                r.levelno == logging.ERROR
                and "Unhandled background drain error" in r.message
                for r in caplog.records
            )


def test_public_opt_and_id_validation_rejects_bad_kwargs_and_none(
    tmp_path: Path,
) -> None:
    """Reject unknown/wrong-variant kwargs and None IDs on public Core/Router methods."""
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        c_any: Any = core
        r_any: Any = router
        t, _, _, _ = core.receive("p1", "k1", "hi")
        core.post_by_id("p1", t.id, "reply")
        with pytest.raises(TypeError, match="unexpected keyword"):
            c_any.post_by_id("p1", t.id, "x", notify=False)
        with pytest.raises(TypeError, match="unexpected keyword"):
            c_any.post("p1", "k1", "x", prior_author_ids=("a",))
        with pytest.raises(TypeError, match="unexpected keyword"):
            c_any.edit_last_by_id("p1", t.id, "x", msg_id="m-1")
        with pytest.raises(TypeError, match="unexpected keyword"):
            c_any.receive_by_id("p1", t.id, "x", key="k1")
        with pytest.raises(TypeError, match="unexpected keyword"):
            r_any.ingest_message("p1", "k1", "x", bogus=1)
        with pytest.raises(TypeError, match="unexpected keyword"):
            r_any.dispatch_command(None, "list", {}, bogus=1)
        with pytest.raises(TypeError):
            c_any.receive("p1", None, "x")
        with pytest.raises(TypeError):
            c_any.receive_by_id("p1", None, "x")
        with pytest.raises(TypeError):
            c_any.edit_by_id("p1", t.id, None, "overwrite")
