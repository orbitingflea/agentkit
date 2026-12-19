"""Tests for bot-opened sibling threads via CLI, T3 bridge, and autotitle."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from support.chat import chat, is_msg_id
from support.cli import run_cli, run_t3_cli

from agentkit.chat import MockRuntime
from agentkit.chat._store import ThreadStore
from agentkit.chat.autotitle import AutoTitleWatcher, SetTitle, TitleOutcome
from agentkit.chat.t3code import T3Bridge, t3_system_prompt
from agentkit.chat.testing import RecordingAdapter

P = "p1"


def test_cli_open_thread(tmp_path: Path) -> None:
    attachment = tmp_path / "a.txt"
    attachment.write_text("a")
    results: list[Any] = []

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if prompt.endswith("\n\ngo"):
            results.append(run_cli(["post", "--after", "none", "eager reply"], env))
            return
        if not prompt.endswith("hello"):
            return
        results.append(run_cli(["open-thread", "--title", "Lazy", "hi there"], env))
        results.append(
            run_cli(["open-thread", "--title", "Eager", "--prompt", "-"], env, "go")
        )
        results.append(
            run_cli(
                ["open-thread", "--title", "F", "--file", "a.txt"], env, cwd=tmp_path
            )
        )
        results.append(
            run_cli(["open-thread", "--title", "X", "-", "--prompt", "-"], env)
        )
        results.append(run_cli(["open-thread", "--title", "X"], env))
        results.append(run_cli(["open-thread", "body"], env))

    adapter = RecordingAdapter()
    runtime = MockRuntime(on_turn)
    with chat(tmp_path / "data", adapter, runtime) as (core, router):
        router.on_message(P, "k1", "hello")
        t1_m1 = core.list_messages(P, "t-1")[0].id
        t2_m1 = core.list_messages(P, "t-2")[0].id
        t3_m1 = core.list_messages(P, "t-3")[0].id
        assert core.read(P, "t-1") == f"[{t1_m1}] agent: hi there"
        assert core.read(P, "t-2") == f"[{t2_m1}] agent: eager reply"
        assert core.read(P, "t-3") == f"[{t3_m1}] agent: [attachment] a.txt"
    assert [(r.returncode, r.stdout) for r in results[:4]] == [
        (0, "t-1\n"),
        (0, f"{t2_m1}\n"),
        (0, "t-2\n"),
        (0, "t-3\n"),
    ]
    assert is_msg_id(t2_m1, 1)
    assert [r.returncode for r in results[4:]] == [2, 2, 2]
    assert "cannot both read stdin" in results[4].stderr
    assert "pass message text, --file, or --prompt" in results[5].stderr
    assert "--title" in results[6].stderr
    assert tuple(n for n, _ in adapter.files[-1]) == ("a.txt",)
    assert len(runtime.started) == 2


def test_t3_bridge_open_thread(tmp_path: Path) -> None:
    attachment = tmp_path / "a.txt"
    attachment.write_text("a")
    with tempfile.TemporaryDirectory(prefix="act3-") as sock_dir:
        sock = Path(sock_dir) / "bridge.sock"
        runtime = MockRuntime()
        with (
            chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router),
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message(P, "k1", "hello")
            session = runtime.started[0][0]
            opened = run_t3_cli(
                [
                    "--socket",
                    str(sock),
                    "open-thread",
                    "--title",
                    "Side",
                    "--file",
                    str(attachment),
                    "note",
                ],
                thread_id=session,
            )
            assert (opened.returncode, opened.stdout) == (0, "t-1\n"), opened.stderr
            eager = run_t3_cli(
                [
                    "--socket",
                    str(sock),
                    "open-thread",
                    "--title",
                    "Go",
                    "--prompt",
                    "x",
                ],
                thread_id=session,
            )
            assert (eager.returncode, eager.stdout) == (0, "t-2\n"), eager.stderr
            t1_m1 = core.list_messages(P, "t-1")[0].id
            assert core.read(P, "t-1") == f"[{t1_m1}] agent: note\n  [attachment] a.txt"
            assert runtime.calls[-1][1].endswith("\n\nx")
            assert len(runtime.started) == 2
        hint = "open-thread --title <title> [--prompt <instruction>] [--file <path>]"
        assert hint in t3_system_prompt(
            sock, supports_files=True, supports_open_thread=True
        )
        assert "open-thread" not in t3_system_prompt(sock, supports_files=True)


def test_autotitle_skips_opened_threads(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    calls: list[str] = []

    def generate(title: str, _msgs: Sequence[Any], _initial: bool) -> TitleOutcome:
        calls.append(title)
        return SetTitle("Auto")

    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):
        watcher = AutoTitleWatcher(
            core, tmp_path, generate=generate, quiet_seconds=0, start=False
        )
        router.open_thread(P, "Explicit", "opener")
        router.on_message(P, "human", "hello")
        for key in ("t-1", "human"):
            thread = store.find_by_key(P, key)
            assert thread is not None
            store.append_message(P, thread.id, "user", "u")
            store.append_message(P, thread.id, "agent", "a")
        assert watcher.poll_once() == 1 and calls == ["human"]
        assert {t.key: t.title for t in core.list_threads(P)} == {
            "t-1": "Explicit",
            "human": "Auto",
        }
        watcher.close()
        opened = store.find_by_key(P, "t-1")
        assert opened is not None and opened.title_auto is None
        store.append_message(P, opened.id, "user", "u")
        store.append_message(P, opened.id, "agent", "a")
        with AutoTitleWatcher(
            core, tmp_path, generate=generate, quiet_seconds=0, start=False
        ) as again:
            assert again.poll_once() == 0
        assert calls == ["human"]
