"""Tests for `T3ChatBackend` external routing, bridge integration, CLI wiring, and list limits."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import pytest
from support.cli import run_t3_cli
from support.t3_chat_server import FakeT3ChatServer

import agentkit.chat.discord
from agentkit.chat import (
    Channel,
    Core,
    MockAdapter,
    MockRuntime,
    Router,
    T3ChatBackend,
)
from agentkit.chat.discord import ENV_DISCORD_CONFIG, ENV_DISCORD_TOKEN, ENV_T3_TOKEN
from agentkit.chat.t3code import T3Bridge
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def t3_server() -> Iterator[FakeT3ChatServer]:
    server = FakeT3ChatServer()
    yield server
    server.close()


@pytest.fixture
def sock() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


def test_router_and_t3_bridge_external_routing_without_local_jsonl(
    tmp_path: Path, sock: Path, t3_server: FakeT3ChatServer
) -> None:
    t3_server.seed_thread(
        "thr-chat-1",
        project_id="proj-a",
        project_name="Backend",
        title="Release train",
        busy=True,
        messages=[
            {"id": "u-1", "role": "user", "text": "status?", "author": "Bob"},
            {
                "id": "chat-reply:1",
                "role": "agent",
                "text": "All green\nline 2",
                "attachments": [
                    {
                        "id": "att-1",
                        "type": "image",
                        "name": "graph.png",
                        "mimeType": "image/png",
                        "sizeBytes": 42,
                        "assetUrl": "/api/assets/tok-abc",
                    }
                ],
            },
        ],
    )
    t3_server.seed_thread(
        "thr-chat-2",
        project_id="proj-b",
        project_name="proj-b",
        title="Archived work",
        status="done",
    )

    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    data_dir = tmp_path / "data"
    adapter = RecordingAdapter(channels=(Channel("discord-1-555", "#general"),))

    def strict_discord_resolver(raw: str | None) -> str:
        if raw in (None, "555", "discord-1-555"):
            return "discord-1-555"
        raise ValueError(f"not a Discord channel: {raw!r}")

    with (
        Core(data_dir=data_dir, adapter=adapter) as core,
        Router(
            core,
            runtime=MockRuntime(),
            data_dir=data_dir,
            externals=(backend,),
        ) as router,
        T3Bridge(
            router,
            socket_path=sock,
            resolve_open_project=strict_discord_resolver,
        ),
    ):
        assert router.externals == (backend,)
        cli = ["--socket", str(sock)]

        listed = run_t3_cli([*cli, "list", "--channel", "t3"], thread_id=None)
        assert listed.returncode == 0, listed.stderr
        assert (
            listed.stdout
            == "Backend (t3:proj-a)\n- thr-chat-1 2026-01-01 [busy] Release train\n"
        )

        listed_all_status = run_t3_cli(
            [*cli, "list", "--channel", "t3", "--status", "all"], thread_id=None
        )
        assert listed_all_status.returncode == 0, listed_all_status.stderr
        assert (
            "- thr-chat-2 2026-01-01 (done) Archived work" in listed_all_status.stdout
        )

        scoped = run_t3_cli(
            [*cli, "list", "--channel", "t3:proj-b", "--status", "done"],
            thread_id="t3-unsub",
        )
        assert scoped.returncode == 0, scoped.stderr
        assert (
            scoped.stdout == "t3:proj-b\n- thr-chat-2 2026-01-01 (done) Archived work\n"
        )

        empty_scoped = run_t3_cli(
            [*cli, "list", "--channel", "t3:proj-empty"], thread_id="t3-unsub"
        )
        assert empty_scoped.returncode == 0
        assert empty_scoped.stdout == "t3:proj-empty\n"

        expected_read = (
            "[u-1] user (Bob): status?\n"
            "[chat-reply:1] agent: All green\n"
            "  line 2\n"
            "  [attachment] graph.png (type=image, url=/api/assets/tok-abc)\n"
        )
        read_explicit = run_t3_cli(
            [*cli, "read", "--channel", "t3", "--thread", "thr-chat-1"], thread_id=None
        )
        assert (read_explicit.returncode, read_explicit.stdout) == (0, expected_read)

        read_fallback = run_t3_cli(
            [*cli, "read", "--thread", "thr-chat-1"], thread_id=None
        )
        assert (read_fallback.returncode, read_fallback.stdout) == (0, expected_read)

        wrong_proj = run_t3_cli(
            [*cli, "read", "--channel", "t3:proj-b", "--thread", "thr-chat-1"],
            thread_id=None,
        )
        assert wrong_proj.returncode == 1 and "Unknown thread" in wrong_proj.stderr

        opened = run_t3_cli(
            [*cli, "open-thread", "--channel", "t3:proj-a", "--title", "New", "hello"],
            thread_id="t3-unsub",
        )
        assert opened.returncode == 0, opened.stderr
        new_tid = opened.stdout.strip()
        assert new_tid == "t3-thr-1"

        bad_bind = run_t3_cli(
            [
                *cli,
                "open-thread",
                "--channel",
                "t3",
                "--bind",
                "--title",
                "NoBind",
                "hi",
            ],
            thread_id="t3-unsub",
        )
        assert bad_bind.returncode == 1 and "--subscribe" in bad_bind.stderr

        posted = run_t3_cli(
            [*cli, "post", "--channel", "t3", "--thread", new_tid, "follow up"],
            thread_id="t3-unsub",
        )
        assert posted.returncode == 0, posted.stderr
        assert posted.stdout.strip().startswith("t3-msg-")

        posted_anon = run_t3_cli(
            [*cli, "post", "--channel", "t3:proj-a", "--thread", new_tid, "from anon"],
            thread_id=None,
        )
        assert posted_anon.returncode == 0, posted_anon.stderr

        before_wrong_post = len(t3_server.messages[new_tid])
        posted_wrong_proj = run_t3_cli(
            [*cli, "post", "--channel", "t3:proj-b", "--thread", new_tid, "wrong"],
            thread_id=None,
        )
        assert posted_wrong_proj.returncode == 1
        assert "Unknown thread" in posted_wrong_proj.stderr
        assert "t3:proj-b" in posted_wrong_proj.stderr
        assert len(t3_server.messages[new_tid]) == before_wrong_post

        assert list(data_dir.rglob("*.jsonl")) == []

        router.on_message("discord-1-555", "k-local", "local hello")
        local_tid = core.list_all_threads()[0][1].id

        for caller in ("t3-unsub", None):
            local_post = run_t3_cli(
                [
                    *cli,
                    "post",
                    "--channel",
                    "discord-1-555",
                    "--thread",
                    local_tid,
                    "nope",
                ],
                thread_id=caller,
            )
            assert local_post.returncode == 1
            assert "unknown T3 thread" in local_post.stderr

        with pytest.raises(ValueError, match="not subscribed"):
            router.dispatch_command(
                "t3-unsub",
                "post",
                {"channel": "discord-1-555", "thread": local_tid, "text": "nope"},
            )

        before_count = len(t3_server.requests)
        bound_list = run_t3_cli([*cli, "list"], thread_id="sess-1")
        assert bound_list.returncode == 0
        assert "discord-1-555" in bound_list.stdout
        assert "t3:proj-a" not in bound_list.stdout
        assert len(t3_server.requests) == before_count

        local_m1 = core.list_messages("discord-1-555", "k-local")[0].id
        local_read = run_t3_cli(
            [*cli, "read", "--thread", local_tid], thread_id="sess-1"
        )
        assert (
            local_read.returncode == 0
            and local_read.stdout == f"[{local_m1}] user: local hello\n"
        )
        assert len(t3_server.requests) == before_count

        merged = run_t3_cli([*cli, "list", "--all"], thread_id="sess-1")
        assert merged.returncode == 0
        assert "#general (discord-1-555)" in merged.stdout
        assert "Backend (t3:proj-a)" in merged.stdout
        assert new_tid in merged.stdout

        with pytest.raises(ValueError, match="--reply-to"):
            router.dispatch_command(
                "sess-1",
                "post",
                {"channel": "t3", "thread": new_tid, "text": "x", "reply_to": "m-1"},
            )
        with pytest.raises(ValueError, match="--prompt"):
            router.dispatch_command(
                "sess-1",
                "open-thread",
                {"channel": "t3", "title": "T", "prompt": "go"},
            )
        with pytest.raises(ValueError, match="subscribe is not supported"):
            router.dispatch_command(
                "sess-1", "subscribe", {"thread": new_tid, "channel": "t3"}
            )
        session = router.session("sess-1")
        assert session is not None
        opened_via_session = session.open_thread("ViaSession", "hi", channel="t3")
        assert opened_via_session.key.startswith("t3-thr-")

        assert [p.stem for p in data_dir.rglob("*.jsonl")] == [local_tid]


def test_bridge_without_resolver_allows_external_open_only(
    tmp_path: Path, sock: Path, t3_server: FakeT3ChatServer
) -> None:
    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core,
        Router(
            core, runtime=MockRuntime(), data_dir=tmp_path, externals=(backend,)
        ) as r,
        T3Bridge(r, socket_path=sock),
    ):
        ok = run_t3_cli(
            [
                "--socket",
                str(sock),
                "open-thread",
                "--channel",
                "t3",
                "--title",
                "A",
                "hi",
            ],
            thread_id=None,
        )
        assert ok.returncode == 0 and ok.stdout.strip() == "t3-thr-1"
        denied = run_t3_cli(
            [
                "--socket",
                str(sock),
                "open-thread",
                "--channel",
                "p1",
                "--title",
                "B",
                "hi",
            ],
            thread_id=None,
        )
        assert denied.returncode == 1 and "unknown T3 thread" in denied.stderr


def test_discord_cli_wires_t3_chat_backend_only_when_token_set(
    tmp_path: Path, sock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "discord.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path / "data"),
                "socket_path": str(sock),
                "guild_ids": [1],
                "t3code": {
                    "base_url": "http://127.0.0.1:4096",
                    "project_id": "proj-1",
                    "provider": "codex",
                    "model": "gpt",
                },
            }
        ),
        encoding="utf-8",
    )
    seen: list[tuple[Any, ...]] = []

    class FakeWatcher:
        def __init__(self, router: Router, runtime: Any) -> None:
            return

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return

    orig_bind = agentkit.chat.discord.DiscordAdapter.bind

    def fake_bind(self: agentkit.chat.discord.DiscordAdapter, router: Router) -> None:
        seen.append(router.externals)
        orig_bind(self, router)

    monkeypatch.setattr(agentkit.chat.discord.DiscordAdapter, "bind", fake_bind)
    monkeypatch.setattr(agentkit.chat.discord.DiscordAdapter, "run", lambda _self: None)
    monkeypatch.setattr(agentkit.chat.discord, "T3FailureWatcher", FakeWatcher)
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "discord-tok")
    monkeypatch.setenv(ENV_DISCORD_CONFIG, str(cfg_path))

    monkeypatch.setenv(ENV_T3_TOKEN, "live-t3-token")
    assert agentkit.chat.discord.cli_entrypoint([]) == 0
    assert len(seen[-1]) == 1 and isinstance(seen[-1][0], T3ChatBackend)

    monkeypatch.setenv(ENV_T3_TOKEN, "   ")
    assert agentkit.chat.discord.cli_entrypoint([]) == 0
    assert seen[-1] == ()


def test_cross_channel_list_enforces_combined_limit(
    tmp_path: Path, sock: Path, t3_server: FakeT3ChatServer
) -> None:
    t3_server.seed_thread("thr-a1", project_id="proj-a", project_name="A", title="A1")
    t3_server.seed_thread("thr-a2", project_id="proj-a", project_name="A", title="A2")
    alt_server = FakeT3ChatServer(token="alt-token")
    try:
        alt_server.seed_thread(
            "thr-b1", project_id="proj-b", project_name="B", title="B1"
        )
        alt_server.seed_thread(
            "thr-b2", project_id="proj-b", project_name="B", title="B2"
        )
        t3_backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
        alt_backend = T3ChatBackend(
            base_url=alt_server.base_url, token=alt_server.token, prefix="alt"
        )
        data_dir = tmp_path / "data"
        adapter = RecordingAdapter(channels=(Channel("discord-1-555", "#general"),))
        with (
            Core(data_dir=data_dir, adapter=adapter) as core,
            Router(
                core,
                runtime=MockRuntime(),
                data_dir=data_dir,
                externals=(t3_backend, alt_backend),
            ) as router,
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message("discord-1-555", "k1", "first")
            router.on_message("discord-1-555", "k2", "second")
            cli = ["--socket", str(sock)]

            def thread_lines(output: str) -> list[str]:
                return [ln for ln in output.splitlines() if ln.startswith("- ")]

            lim1 = run_t3_cli([*cli, "list", "--all", "--limit", "1"], thread_id=None)
            assert lim1.returncode == 0, lim1.stderr
            assert len(thread_lines(lim1.stdout)) == 1
            assert t3_server.requests[-1]["query"]["limit"] == ["200"]
            assert alt_server.requests[-1]["query"]["limit"] == ["200"]
            assert "A (t3:proj-a) [0 of 2 shown]" in lim1.stdout
            assert "B (alt:proj-b) [0 of 2 shown]" in lim1.stdout

            lim3 = run_t3_cli([*cli, "list", "--limit", "3"], thread_id=None)
            assert lim3.returncode == 0, lim3.stderr
            assert len(thread_lines(lim3.stdout)) == 3

            lim5 = run_t3_cli([*cli, "list", "--all", "--limit", "5"], thread_id=None)
            assert lim5.returncode == 0, lim5.stderr
            assert len(thread_lines(lim5.stdout)) == 5
    finally:
        alt_server.close()
