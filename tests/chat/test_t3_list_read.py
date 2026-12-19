"""Tests for `agentkit chat t3 list` and cross-channel `read` from bound and unbound callers."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from support.chat import chat
from support.cli import run_t3_cli

from agentkit.chat import Channel, MockRuntime
from agentkit.chat.t3code import T3Bridge, t3_system_prompt
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def sock() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


def test_bound_and_external_callers_list_and_read(tmp_path: Path, sock: Path) -> None:
    adapter = RecordingAdapter(channels=(Channel("p2", "#two"),))
    cli = ["--socket", str(sock)]
    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "here")
        router.on_message("p2", "k2", "over there")
        k1_m1 = core.list_messages("p1", "k1")[0].id
        k2_m1 = core.list_messages("p2", "k2")[0].id
        ids = {t.key: t.id for _, t in core.list_all_threads()}
        p1 = f"p1\n- {ids['k1']} now key=k1\n"
        p2 = f"#two (p2)\n- {ids['k2']} now key=k2\n"

        def run(args: list[str], thread_id: str | None) -> tuple[int, str, str]:
            result = run_t3_cli([*cli, *args], thread_id=thread_id)
            return result.returncode, result.stdout, result.stderr

        # A bound caller lists its own channel unless it asks for more.
        assert run(["list"], "sess-1") == (0, p1, "")
        assert run(["list", "--channel", "p2"], "sess-1") == (0, p2, "")
        bound_all = run(["list", "--all"], "sess-1")
        assert bound_all[0] == 0 and sorted(bound_all[1].split("\n")) == sorted(
            (p1 + p2).split("\n")
        )
        assert run(["read"], "sess-1") == (0, f"[{k1_m1}] user: here\n", "")
        assert run(["read", "--thread", "k2"], "sess-1")[1] == (
            f"[{k2_m1}] user: over there\n"
        )
        code, _, err = run(["read", "--thread", "k2", "--channel", "p1"], "sess-1")
        assert code == 1 and "Unknown thread 'k2' in channel 'p1'" in err

        for thread_id in (None, "t3-free"):
            # Unbound callers have no own channel, so `--all` is the default.
            assert run(["list"], thread_id) == bound_all
            assert run(["list", "--all"], thread_id) == bound_all
            assert run(["list", "--channel", "p2"], thread_id) == (0, p2, "")
            assert run(["list", "--all", "--channel", "p2"], thread_id) == (
                2,
                "",
                "agentkit chat t3 list: --all cannot be combined with --channel\n",
            )
            assert run(["read", "--thread", ids["k2"]], thread_id)[1] == (
                f"[{k2_m1}] user: over there\n"
            )
            assert run(["read", "--thread", "k1", "--limit", "1"], thread_id)[1] == (
                f"[{k1_m1}] user: here\n"
            )
            code, _, err = run(["read"], thread_id)
            assert code == 1 and "read needs --thread" in err

        # Write commands still need a bound T3 thread.
        for args in (
            ["post", "x"],
            ["edit", "m-1", "x"],
            ["thread-id"],
            ["update-thread", "--status", "done"],
        ):
            assert run(args, None) == (
                2,
                "",
                "agentkit chat t3: T3CODE_THREAD_ID must be set\n",
            )
            assert run(args, "t3-free") == (
                1,
                "",
                "agentkit chat t3: unknown T3 thread: 't3-free'\n",
            )
        assert [t.status for _, t in core.list_all_threads()] == ["open", "open"]


def test_t3_system_prompt_mentions_list_and_cross_channel_read(tmp_path: Path) -> None:
    prompt = t3_system_prompt(tmp_path / "b.sock")
    assert "list [--all] [--channel <id>]" in prompt
    assert "read [--thread <id_or_key>] [--limit <N>]" in prompt
    assert "subscribe" not in prompt


def test_t3_bridge_resolves_raw_and_core_channel_ids_consistently(
    tmp_path: Path, sock: Path
) -> None:
    adapter = RecordingAdapter(channels=(Channel("discord-1-555", "#general"),))

    def resolve_channel(raw: str | None) -> str:
        if raw in (None, "555", "discord-1-555"):
            return "discord-1-555"
        raise ValueError(f"bad channel: {raw}")

    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock, resolve_open_project=resolve_channel),
    ):
        router.on_message("discord-1-555", "k1", "hello")
        m1_id = core.list_messages("discord-1-555", "k1")[0].id
        tid = core.list_all_threads()[0][1].id
        expected_list = f"#general (discord-1-555)\n- {tid} now key=k1\n"
        for flag_val in ("555", "discord-1-555"):
            for caller in (None, "sess-1"):
                res_list = run_t3_cli(
                    ["--socket", str(sock), "list", "--channel", flag_val],
                    thread_id=caller,
                )
                assert (res_list.returncode, res_list.stdout, res_list.stderr) == (
                    0,
                    expected_list,
                    "",
                )
                res_read = run_t3_cli(
                    [
                        "--socket",
                        str(sock),
                        "read",
                        "--thread",
                        "k1",
                        "--channel",
                        flag_val,
                    ],
                    thread_id=caller,
                )
                assert (res_read.returncode, res_read.stdout, res_read.stderr) == (
                    0,
                    f"[{m1_id}] user: hello\n",
                    "",
                )
