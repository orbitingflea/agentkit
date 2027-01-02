"""Tests for `agentkit.chat.autotitle`."""

from __future__ import annotations

import gc
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.names_fakes import AutoTitleEnv as Env
from support.names_fakes import TitleGen as Gen

from agentkit.chat import Core, Message, MockAdapter, Thread
from agentkit.chat import _store_meta as store_meta
from agentkit.chat.autotitle import (
    AutoTitleWatcher,
    CommandTitleGenerator,
    KeepTitle,
    NoResult,
    SetTitle,
    TitleOutcome,
    build_title_prompt,
    count_agent_blocks,
    parse_generated_title,
)

P = "proj"


def _msgs(roles: str) -> list[Message]:
    return [
        Message(id=f"m-{i}", role="user" if r == "U" else "agent", text=r, ts="")
        for i, r in enumerate(roles)
    ]


@pytest.mark.parametrize(
    ("roles", "blocks"),
    [
        ("", 0),
        ("U", 0),
        ("A", 0),
        ("UUAA", 1),
        ("UAUUAA", 2),
        ("AUA", 1),
        ("UAUAUA", 3),
        ("UAAAU", 1),
    ],
)
def test_count_agent_blocks(roles: str, blocks: int) -> None:
    assert count_agent_blocks(_msgs(roles)) == blocks


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("UNCHANGED", KeepTitle()),
        ("  unchanged \n", KeepTitle()),
        ('"UNCHANGED"', KeepTitle()),
        ("", NoResult()),
        ("\n  \n", NoResult()),
        ('"Fix login"', SetTitle("Fix login")),
        ("「修复登录」", SetTitle("修复登录")),
        ("《标题》", SetTitle("标题")),
        ("“Smart quotes”", SetTitle("Smart quotes")),
        ("`code`", SetTitle("code")),
        ("\n  First  line \t here\nSecond", SetTitle("First line here")),
        ("x" * 30, SetTitle("x" * 24)),
        ("a" * 23 + " b", SetTitle("a" * 23)),
        ("修" * 15, SetTitle("修" * 12)),
        ("ab" + "中" * 12, SetTitle("ab" + "中" * 11)),
        ("中" * 11 + " 文", SetTitle("中" * 11)),
        ("Ａ" * 13, SetTitle("Ａ" * 12)),
        ("e\u0301" * 25, SetTitle("e\u0301" * 24)),
        ('""', NoResult()),
    ],
)
def test_parse_generated_title(raw: str, expected: TitleOutcome) -> None:
    assert parse_generated_title(raw) == expected


def test_parse_generated_title_custom_width() -> None:
    assert parse_generated_title("中文", max_chars=1) == NoResult()
    assert parse_generated_title("a中b", max_chars=3) == SetTitle("a中")
    assert parse_generated_title("ab cd", max_chars=3) == SetTitle("ab")
    for bad, error in ((0, ValueError), (-1, ValueError), (True, TypeError)):
        with pytest.raises(error, match="max_chars"):
            parse_generated_title("x", max_chars=bad)


def test_build_title_prompt_formats_and_truncates() -> None:
    msgs = [
        Message(id="1", role="user", text="old", ts=""),
        Message(id="2", role="user", text="line\none", ts="", files=("a.png",)),
        Message(id="3", role="agent", text="reply " * 50, ts=""),
    ]
    prompt = build_title_prompt("Cur\n title", msgs, is_initial=True, max_messages=2)
    assert prompt.startswith("Write a compact sidebar label")
    assert "max 24 half-width units" in prompt
    assert "Current title: Cur title\n" in prompt
    assert "user: line one [attachment] a.png\nagent: reply reply" in prompt
    assert "user: old" not in prompt
    refine = build_title_prompt("T", msgs, is_initial=False, max_chars=80)
    assert refine.startswith("Review the current title")
    transcript = refine.split("Conversation:\n", 1)[1].rstrip("\n")
    assert len(transcript) <= 80
    assert "user: old" in transcript and transcript.endswith("…")
    for initial in (True, False):
        custom = build_title_prompt("T", msgs, is_initial=initial, max_title_chars=10)
        assert "max 10 half-width units" in custom
    bad_limits: list[tuple[Any, type[Exception]]] = [
        (0, ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ]
    for bad, error in bad_limits:
        with pytest.raises(error, match="max_title_chars"):
            build_title_prompt("T", msgs, is_initial=True, max_title_chars=bad)


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _echo(out: str, code: int = 0) -> list[str]:
    return _py(
        "import sys\n"
        "prompt = sys.stdin.read()\n"
        "if 'Current title: Old' not in prompt: sys.exit(9)\n"
        f"sys.stdout.write({out!r})\n"
        f"sys.exit({code})\n"
    )


def test_command_text_mode() -> None:
    gen = CommandTitleGenerator(_echo('  "Fix login bug"  \nmore\n'))
    assert gen("Old", _msgs("UA"), True) == SetTitle("Fix login bug")
    assert gen("Old", _msgs("UA"), is_initial=False) == SetTitle("Fix login bug")
    assert CommandTitleGenerator(_echo("UNCHANGED\n"))("Old", [], True) == KeepTitle()
    assert CommandTitleGenerator(_echo("  \n"))("Old", [], True) == NoResult()
    with pytest.raises(RuntimeError, match="exited 3"):
        CommandTitleGenerator(_echo("boom", 3))("Old", [], True)


def test_command_forwards_max_title_chars() -> None:
    script = (
        "import sys\n"
        "prompt = sys.stdin.read()\n"
        "if 'max {limit} half-width units' not in prompt: sys.exit(9)\n"
        "sys.stdout.write('abcdefghij' * 4)\n"
    )
    custom = CommandTitleGenerator(_py(script.format(limit=10)), max_title_chars=10)
    assert custom("Old", [], True) == SetTitle("abcdefghij")
    assert custom("Old", [], False) == SetTitle("abcdefghij")
    default = CommandTitleGenerator(_py(script.format(limit=24)))
    assert default("Old", [], True) == SetTitle(("abcdefghij" * 3)[:24])


def test_command_stop_and_timeout_are_prompt_and_clean() -> None:
    sleeper = _py("import sys, time\nsys.stdin.read()\ntime.sleep(30)\n")
    stop = threading.Event()
    timer = threading.Timer(0.2, stop.set)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        timer.start()
        started = time.monotonic()
        assert (
            CommandTitleGenerator(sleeper)("Old", [], True, stop_event=stop)
            == NoResult()
        )
        assert time.monotonic() - started < 1.0
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            CommandTitleGenerator(sleeper, timeout=0.3)("Old", [], True)
        assert time.monotonic() - started < 1.5
        gc.collect()
    timer.join()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        ([], {}, ValueError),
        ("echo", {}, TypeError),
        (["echo", ""], {}, ValueError),
        (["echo"], {"timeout": 0}, ValueError),
        (["echo"], {"timeout": True}, TypeError),
        (["echo"], {"timeout": float("inf")}, ValueError),
        (["echo"], {"max_title_chars": 0}, ValueError),
    ],
)
def test_command_validation(args: Any, kwargs: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        CommandTitleGenerator(args, **kwargs)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    e = Env(tmp_path)
    yield e
    e.core.close()


def test_startup_seeding_never_retro_renames(env: Env) -> None:
    # Legacy threads carry no `title_auto`, so they keep their titles.
    env.add("a", "UA", auto=None)
    env.add("b", "UA" * 5, auto=None)
    gen = Gen(SetTitle("A1"), SetTitle("A5"))
    w = env.watcher(gen)
    assert env.poll(w, 100) == 0
    env.add("b", "UA")
    assert env.poll(w) == 0 and env.poll(w, 100) == 0
    env.add("a", "UA" * 4)
    assert env.poll(w) == 0 and env.poll(w, 100) == 0
    assert gen.calls == []
    assert env.title("a") == "a"


def test_parse_preserves_balanced_spans() -> None:
    assert parse_generated_title("`set_title` vs `on_rename`", max_chars=60) == (
        SetTitle("`set_title` vs `on_rename`")
    )
    assert parse_generated_title('"foo" and "bar"') == SetTitle('"foo" and "bar"')
    assert parse_generated_title("「登录」与「注册」") == SetTitle("「登录」与「注册」")


def test_new_thread_lifecycle(env: Env) -> None:
    gen = Gen(SetTitle("Fix login"), KeepTitle())
    w = env.watcher(gen)
    env.add("t", "UU", title="hi there")
    assert env.poll(w, 100) == 0
    env.add("t", "AA")
    assert env.poll(w) == 0 and env.poll(w, 24) == 0
    env.add("t", "UA")  # burst jumps to block 2 before quiet
    assert env.poll(w, 1) == 0 and env.poll(w, 24) == 0
    assert env.poll(w, 1) == 1
    assert gen.calls == [("hi there", 2, True)]
    assert env.title("t") == "Fix login"
    for _ in range(2):  # blocks 3 and 4
        env.add("t", "UA")
        assert env.poll(w) == 0 and env.poll(w, 30) == 0
    assert len(gen.calls) == 1
    env.add("t", "UA")
    assert env.poll(w) == 0 and env.poll(w, 30) == 0
    assert gen.calls[1:] == [("Fix login", 5, False)]
    assert env.title("t") == "Fix login"
    loaded = env.store.load(P, "t")
    assert loaded is not None and loaded.title_auto == 5
    for _ in range(5):
        env.add("t", "UA")
        assert env.poll(w, 30) == 0
    assert len(gen.calls) == 2 and env.errors == []


def test_no_result_backs_off_without_advancing_stage_while_keep_advances(
    env: Env,
) -> None:
    gen = Gen(NoResult(), NoResult(), KeepTitle())
    w = env.watcher(gen, quiet_seconds=0)
    env.add("t", "UA", title="starter")
    assert env.poll(w) == 0 and len(gen.calls) == 1
    loaded = env.store.load(P, "t")
    assert loaded is not None and loaded.title_auto == 0
    # Exponential backoff: 30s then 60s.
    assert env.poll(w, 29) == 0 and len(gen.calls) == 1
    assert env.poll(w, 1) == 0 and len(gen.calls) == 2
    assert env.poll(w, 59) == 0 and len(gen.calls) == 2
    assert env.poll(w, 1) == 0 and len(gen.calls) == 3
    loaded = env.store.load(P, "t")
    assert loaded is not None and loaded.title == "starter" and loaded.title_auto == 1
    # Milestone 1 is now recorded; polling again does not re-run generator.
    assert env.poll(w, 300) == 0 and len(gen.calls) == 3


def test_manual_rename_locks_thread(env: Env) -> None:
    gen = Gen(SetTitle("Auto"), SetTitle("Auto5"))
    w = env.watcher(gen, quiet_seconds=0)
    env.add("pre", "U")
    env.add("t", "U")
    assert env.poll(w) == 0
    env.core.on_rename(P, "k-pre", "k-pre", "Mine first")
    env.add("pre", "A")
    env.add("t", "A")
    assert env.poll(w) == 1
    assert [c[0] for c in gen.calls] == ["t"]
    env.core.on_rename(P, "k-t", "k-t", "Human")
    env.add("pre", "UA" * 4)
    env.add("t", "UA" * 4)
    assert env.poll(w) == 0 and env.poll(w, 30) == 0
    assert len(gen.calls) == 1
    assert (env.title("pre"), env.title("t")) == ("Mine first", "Human")


def test_concurrent_rename_during_generate_locks(env: Env) -> None:
    gen = Gen(SetTitle("Auto"), SetTitle("Auto5"))
    gen.hook = lambda: env.core.on_rename(P, "k-t", "k-t", "Human")
    w = env.watcher(gen, quiet_seconds=0)
    env.add("t", "U")
    env.poll(w)
    env.add("t", "A")
    assert env.poll(w) == 0
    assert env.title("t") == "Human"
    gen.hook = None
    env.add("t", "UA" * 4)
    assert env.poll(w) == 0 and env.poll(w, 1) == 0
    assert len(gen.calls) == 1


def test_closed_threads_are_skipped(env: Env) -> None:
    gen = Gen(SetTitle("Auto"))
    w = env.watcher(gen, quiet_seconds=0)
    env.add("t", "UA", status="done")
    assert env.poll(w) == 0 and env.poll(w, 30) == 0
    assert gen.calls == []


def test_final_milestone_threads_skip_log_reads_and_forget_cache(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = Gen(SetTitle("M1"), KeepTitle(), SetTitle("Active5"))
    w = env.watcher(gen, milestones=(1, 5), quiet_seconds=0)
    env.add("done_later", "UA")
    assert env.poll(w) == 1
    env.add("done_later", "UA" * 4)
    assert env.poll(w) == 0
    loaded = env.store.load(P, "done_later")
    assert loaded is not None and loaded.title_auto == 5

    env.add("at_final", "UA" * 5, auto=5)
    env.add("past_final", "UA" * 6, auto=7)
    env.add("active", "UA", auto=1)

    sig_calls: list[str] = []
    log_calls: list[str] = []
    real_sig = env.core.log_signature
    real_log = env.core.thread_log

    def spy_sig(project: str, tid: str) -> tuple[int, int] | None:
        sig_calls.append(tid)
        return real_sig(project, tid)

    def spy_log(project: str, tid: str) -> Any:
        log_calls.append(tid)
        return real_log(project, tid)

    monkeypatch.setattr(env.core, "log_signature", spy_sig)
    monkeypatch.setattr(env.core, "thread_log", spy_log)

    assert env.poll(w) == 0
    for tid in ("done_later", "at_final", "past_final"):
        env.add(tid, "UA")
    env.add("active", "UA" * 4)
    assert env.poll(w) == 1

    assert set(sig_calls) == {"active"}
    assert set(log_calls) == {"active"}
    assert env.title("active") == "Active5"
    for tid in ("done_later", "at_final", "past_final"):
        assert (P, tid) not in w.tracked_threads
    sig_calls.clear()
    log_calls.clear()
    assert env.poll(w) == 0
    assert sig_calls == [] and log_calls == []
    assert (P, "active") not in w.tracked_threads


def test_project_filter_excludes_out_of_scope_projects(env: Env) -> None:
    gen = Gen(SetTitle("In scope"))
    w = env.watcher(gen, quiet_seconds=0, project_filter=lambda p: p == P)
    env.store.save("other-9-2", Thread("x", "k-x", "secret", "", "open", 0))
    env.store.append_message("other-9-2", "x", "user", "private transcript")
    env.store.append_message("other-9-2", "x", "agent", "private reply")
    env.add("ok", "UA", title="public")
    assert env.poll(w) == 1
    assert [c[0] for c in gen.calls] == ["public"]
    assert env.title("ok") == "In scope"
    other = env.store.load("other-9-2", "x")
    assert other is not None and other.title == "secret"


def test_generator_error_is_isolated(env: Env) -> None:
    gen = Gen(RuntimeError("boom"), SetTitle("Other"), SetTitle("Later"))
    w = env.watcher(gen, quiet_seconds=0)
    env.add("bad", "U")
    env.add("ok", "U")
    env.poll(w)
    env.root.joinpath(P, "threads", "junk.json").write_text("{")
    env.add("bad", "A")
    env.add("ok", "A")
    assert env.poll(w) == 1
    assert (env.title("bad"), env.title("ok")) == ("bad", "Other")
    assert any("boom" in e for e in env.errors)
    assert any("junk" in e for e in env.errors)
    # The failed milestone retries after backoff instead of being skipped.
    assert env.poll(w, 29) == 0 and env.poll(w, 1) == 1
    assert [c[0] for c in gen.calls] == ["bad", "ok", "bad"]
    assert gen.calls[-1] == ("bad", 1, True) and env.title("bad") == "Later"


def test_background_thread_and_close_interrupts_generate(env: Env) -> None:
    started = threading.Event()

    def slow(title: str, msgs: Any, initial: bool, *, stop_event: Any) -> TitleOutcome:
        started.set()
        stop_event.wait(30)
        return NoResult()

    with env.watcher(slow, start=True, interval=0.02, quiet_seconds=0):
        env.add("t", "UA")
        assert started.wait(5)
        began = time.monotonic()
    assert time.monotonic() - began < 1.0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"milestones": ()}, ValueError),
        ({"milestones": (0,)}, ValueError),
        ({"milestones": (True,)}, TypeError),
        ({"milestones": "15"}, TypeError),
        ({"quiet_seconds": -1}, ValueError),
        ({"quiet_seconds": 10**400}, ValueError),
        ({"interval": 0}, ValueError),
        ({"interval": True}, TypeError),
        ({"generate": None}, TypeError),
    ],
)
def test_watcher_validation(
    env: Env, kwargs: dict[str, Any], error: type[Exception]
) -> None:
    kwargs = {"generate": Gen(), "start": False, **kwargs}
    with pytest.raises(error):
        AutoTitleWatcher(env.core, **kwargs)


def test_poll_once_batches_log_signatures_and_skips_thread_cloning(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(4):
        env.add(f"a{i}", "UA", auto=0)
        env.add(f"d{i}", "UA", auto=5)
    w = env.watcher(Gen(KeepTitle()), quiet_seconds=30)
    assert env.poll(w) == 0

    replace_calls = 0
    orig_replace = store_meta.replace

    def spy_replace(*args: Any, **kwargs: Any) -> Any:
        nonlocal replace_calls
        replace_calls += 1
        return orig_replace(*args, **kwargs)

    batch_calls: list[list[tuple[str, str]]] = []
    orig_batch = Core.log_signatures

    def spy_batch(
        self_core: Core, keys: list[tuple[str, str]]
    ) -> list[tuple[int, int] | None]:
        batch_calls.append(list(keys))
        return orig_batch(self_core, keys)

    monkeypatch.setattr(store_meta, "replace", spy_replace)
    monkeypatch.setattr(Core, "log_signatures", spy_batch)
    assert env.poll(w) == 0
    assert replace_calls == 0
    assert len(batch_calls) == 1
    assert sorted(batch_calls[0]) == [(P, f"a{i}") for i in range(4)]

    sigs = env.core.log_signatures([(P, "a0"), (P, "missing")])
    assert sigs == [env.core.log_signature(P, "a0"), None]
    with pytest.raises(ValueError, match="Invalid project"):
        env.core.log_signatures([("../bad", "a0")])
    with pytest.raises(ValueError, match="Invalid thread_id"):
        env.core.log_signatures([(P, "bad\\id")])


def test_poll_once_respects_class_and_subclass_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SubCore(Core):
        def __init__(self, data_dir: Path) -> None:
            super().__init__(data_dir=data_dir, adapter=MockAdapter())
            self.scan_hits = 0
            self.sig_hits: list[str] = []

        def scan_threads(self, *, project_filter: Any = None) -> Any:
            self.scan_hits += 1
            return super().scan_threads(project_filter=project_filter)

        def log_signature(self, project: str, thread_id: str) -> tuple[int, int] | None:
            self.sig_hits.append(thread_id)
            return super().log_signature(project, thread_id)

    with SubCore(tmp_path / "sub") as sub:
        sub.ensure_thread(P, "k1", title="t1", title_auto=0)
        w = AutoTitleWatcher(sub, generate=Gen(KeepTitle()), start=False)
        assert w.poll_once() == 0
        assert sub.scan_hits == 1
        assert len(sub.sig_hits) == 1

    with Core(data_dir=tmp_path / "cls", adapter=MockAdapter()) as core:
        t, _ = core.ensure_thread(P, "k2", title="t2", title_auto=0)
        cls_scans = 0
        cls_sigs: list[str] = []
        orig_scan = Core.scan_threads
        orig_sig = Core.log_signature

        def spy_cls_scan(self_core: Core, *, project_filter: Any = None) -> Any:
            nonlocal cls_scans
            cls_scans += 1
            return orig_scan(self_core, project_filter=project_filter)

        def spy_cls_sig(
            self_core: Core, project: str, thread_id: str
        ) -> tuple[int, int] | None:
            cls_sigs.append(thread_id)
            return orig_sig(self_core, project, thread_id)

        monkeypatch.setattr(Core, "scan_threads", spy_cls_scan)
        monkeypatch.setattr(Core, "log_signature", spy_cls_sig)
        w2 = AutoTitleWatcher(core, generate=Gen(KeepTitle()), start=False)
        assert w2.poll_once() == 0
        assert cls_scans == 1
        assert cls_sigs == [t.id]
