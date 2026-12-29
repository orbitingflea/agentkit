"""Unit and integration tests for Zulip read-only channel policy and `ZulipReadBackend`."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from support.cli import run_t3_cli
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat import Channel
from agentkit.chat._external import ExternalNotFoundError
from agentkit.chat._zulip_http import ZulipApiError
from agentkit.chat._zulip_settings import (
    ZulipCredentials,
    ZulipSettings,
    resolve_read_stream_policy,
)
from agentkit.chat.t3code import T3Bridge


def test_resolve_read_stream_policy_and_settings_validation() -> None:
    creds = ZulipCredentials("https://z.example.com", "bot@example.com", "key")
    base = ZulipSettings.from_kwargs(credentials=creds, streams=[10])
    assert base.has_read_only_policy is False
    assert (
        resolve_read_stream_policy(base, 20, subscribed=True, invite_only=False)
        is False
    )

    pub = ZulipSettings.from_kwargs(
        credentials=creds,
        streams=[10],
        read_public_streams=True,
        read_streams=[40],
        blocked_read_stream_ids=[22],
    )
    assert pub.has_read_only_policy is True
    assert resolve_read_stream_policy(pub, 20, subscribed=True, invite_only=False)
    assert not resolve_read_stream_policy(pub, 20, subscribed=False, invite_only=False)
    assert not resolve_read_stream_policy(pub, 20, subscribed=True, invite_only=None)
    assert not resolve_read_stream_policy(pub, 21, subscribed=True, invite_only=True)
    assert not resolve_read_stream_policy(pub, 22, subscribed=True, invite_only=False)
    assert resolve_read_stream_policy(pub, 40, subscribed=False, invite_only=True)
    assert not resolve_read_stream_policy(pub, 0, subscribed=True, invite_only=False)

    priv = ZulipSettings.from_kwargs(
        credentials=creds,
        streams=[10],
        read_private_streams=True,
        blocked_read_stream_ids=[31],
    )
    assert resolve_read_stream_policy(priv, 30, subscribed=True, invite_only=True)
    assert not resolve_read_stream_policy(priv, 30, subscribed=False, invite_only=True)
    assert not resolve_read_stream_policy(priv, 30, subscribed=True, invite_only=False)
    assert not resolve_read_stream_policy(priv, 31, subscribed=True, invite_only=True)


def test_readonly_list_read_formatting_narrow_and_no_writes(
    tmp_path: Path, sock: Path
) -> None:
    with FakeZulipServer() as srv:
        # Reject batch `message_ids` to prove ZulipReadBackend never relies on it.
        srv.reject_batch_message_ids = True
        srv.add_user(11, "Alice")
        srv.add_user(12, "Helper Bot", is_bot=True)
        srv.add_stream(10, "ai", invite_only=False, subscribed=True)
        srv.add_stream(20, "general", invite_only=False, subscribed=True)
        srv.add_stream(30, "faa", invite_only=False, subscribed=True)
        srv.add_stream(31, "blocked-ro", invite_only=False, subscribed=True)
        srv.add_stream(32, "unsub-pub", invite_only=False, subscribed=False)
        srv.add_stream(40, "secret", invite_only=True, subscribed=True)

        # Pre-existing topics in read-only streams (before bot listened).
        srv.add_message(
            20,
            "",
            "Welcome to general\nsecond line",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_100,
        )
        srv.add_message(
            30,
            "proof notes",
            "See [paper.pdf](/user_uploads/1/ab/paper.pdf)\nline 2",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_200,
        )
        srv.add_message(
            30,
            "proof notes",
            "Verified lemma",
            sender_id=12,
            emit_event=False,
            timestamp=1_700_000_300,
        )
        srv.add_message(
            30,
            "\u2714 old bug",
            "Fixed yesterday",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_050,
        )
        srv.add_message(
            30,
            "general chat",
            "Default topic in faa",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_150,
        )
        srv.add_message(
            31,
            "hidden",
            "Should not be readable",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_400,
        )
        srv.add_message(
            40,
            "private-topic",
            "Private data",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_450,
        )

        with (
            running(
                tmp_path,
                srv,
                streams=[10],
                read_public_streams=True,
                blocked_read_stream_ids=[31],
            ) as (core, router, adapter, rt),
            T3Bridge(
                router,
                socket_path=sock,
                resolve_open_project=adapter.resolve_channel_project,
            ),
        ):
            ro = adapter.read_backend
            assert ro is not None

            # Listen stream 10 is excluded from read-only channels.
            assert adapter.list_channels() == [Channel("zulip-10", "#ai")]
            assert ro.list_channels() == [
                Channel("zulip-ro:20", "#general (read-only)"),
                Channel("zulip-ro:30", "#faa (read-only)"),
            ]

            # Mentions in read-only streams never wake sessions or create Core threads.
            srv.mention(30, "ping-ro", "wake up?", timestamp=1_700_000_500)
            srv.mention(10, "ask-ai", "summarize #faa", timestamp=1_700_000_600)
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-30", "ping-ro") is None
            assert len(list(tmp_path.rglob("*.jsonl"))) == 1

            cli = ["--socket", str(sock)]

            # `list --all` merges listen and read-only channels with `(read-only)` labels.
            all_res = run_t3_cli([*cli, "list", "--all"], thread_id="sess-1")
            assert all_res.returncode == 0, all_res.stderr
            assert "#ai (zulip-10)" in all_res.stdout
            assert "#faa (read-only) (zulip-ro:30)" in all_res.stdout
            assert "#general (read-only) (zulip-ro:20)" in all_res.stdout
            assert "proof notes" in all_res.stdout
            assert "\u2714 old bug" not in all_res.stdout
            assert "blocked-ro" not in all_res.stdout
            assert "secret" not in all_res.stdout

            # `--status done` lists resolved `✔ ` topics; `--status all` lists both.
            done_res = run_t3_cli(
                [*cli, "list", "--channel", "zulip-ro:30", "--status", "done"],
                thread_id=None,
            )
            assert done_res.returncode == 0, done_res.stderr
            assert "\u2714 old bug" in done_res.stdout
            assert "(done)" in done_res.stdout
            assert "proof notes" not in done_res.stdout

            both_res = run_t3_cli(
                [*cli, "list", "--channel", "zulip-ro:30", "--status", "all"],
                thread_id=None,
            )
            assert both_res.returncode == 0, both_res.stderr
            assert "proof notes" in both_res.stdout
            assert "\u2714 old bug" in both_res.stdout

            # Limit truncation sets `complete=False` on `ThreadPage`.
            page = ro.list_threads("zulip-ro:30", status="all", limit=2)
            assert len(page.threads) == 2
            assert page.complete is False

            # Reading formats speaker attribution, `(bot)`, absolutized upload URLs, and 2-space indent.
            read_res = run_t3_cli(
                [*cli, "read", "--channel", "zulip-ro:30", "--thread", "proof notes"],
                thread_id="sess-1",
            )
            assert read_res.returncode == 0, read_res.stderr
            expected_url = f"{srv.url}/user_uploads/1/ab/paper.pdf"
            assert f"[@**Alice|11**] See [paper.pdf]({expected_url})" in read_res.stdout
            assert "\n  line 2\n" in read_res.stdout
            assert "[@**Helper Bot|12** (bot)] Verified lemma" in read_res.stdout

            # `--limit 1` returns only the last message.
            lim_res = run_t3_cli(
                [
                    *cli,
                    "read",
                    "--channel",
                    "zulip-ro:30",
                    "--thread",
                    "proof notes",
                    "--limit",
                    "1",
                ],
                thread_id=None,
            )
            assert lim_res.returncode == 0, lim_res.stderr
            assert "Verified lemma" in lim_res.stdout
            assert "paper.pdf" not in lim_res.stdout

            # Empty topic normalized to `general chat` is readable via narrow.
            gen_res = run_t3_cli(
                [*cli, "read", "--channel", "zulip-ro:20", "--thread", "general chat"],
                thread_id=None,
            )
            assert gen_res.returncode == 0, gen_res.stderr
            assert "[@**Alice|11**] Welcome to general\n  second line" in gen_res.stdout

            # Unique topic works without `--channel`; ambiguous topic requires `--channel`.
            fallback_res = run_t3_cli(
                [*cli, "read", "--thread", "proof notes"], thread_id="sess-1"
            )
            assert fallback_res.returncode == 0, fallback_res.stderr
            assert "Verified lemma" in fallback_res.stdout

            amb_res = run_t3_cli(
                [*cli, "read", "--channel", "zulip-ro", "--thread", "general chat"],
                thread_id=None,
            )
            assert amb_res.returncode == 1
            assert "multiple read-only channels" in amb_res.stderr

            # Unknown topic raises ExternalNotFoundError.
            with pytest.raises(ExternalNotFoundError):
                ro.read_thread("missing-topic", "zulip-ro:30")

            # Denied streams (listen-scope, blocked, unsubscribed, private) are rejected.
            for denied_ch in (
                "zulip-ro:10",
                "zulip-ro:31",
                "zulip-ro:32",
                "zulip-ro:40",
                "zulip-ro:abc",
            ):
                with pytest.raises(ValueError):
                    ro.list_threads(denied_ch)
                with pytest.raises(ValueError):
                    ro.read_thread("t", denied_ch)

            # Writes are unconditionally rejected on both backend and CLI.
            before_sent = len(srv.sent_messages)
            with pytest.raises(ValueError, match="read-only"):
                ro.open_thread("zulip-ro:30", title="Nope", text="hi")
            with pytest.raises(ValueError, match="read-only"):
                ro.post("proof notes", "zulip-ro:30", text="hi")
            for write_args in (
                ["open-thread", "--channel", "zulip-ro:30", "--title", "T", "hi"],
                ["post", "--channel", "zulip-ro:30", "--thread", "proof notes", "hi"],
                [
                    "edit",
                    "--channel",
                    "zulip-ro:30",
                    "--thread",
                    "proof notes",
                    "100",
                    "x",
                ],
                [
                    "delete",
                    "--channel",
                    "zulip-ro:30",
                    "--thread",
                    "proof notes",
                    "100",
                ],
                ["subscribe", "--channel", "zulip-ro:30", "proof notes"],
            ):
                res = run_t3_cli([*cli, *write_args], thread_id="sess-1")
                assert res.returncode == 1
            assert len(srv.sent_messages) == before_sent

            # Verify every ZulipReadBackend message fetch used stream narrow, never `message_ids`.
            assert srv.message_fetches
            for fetch in srv.message_fetches:
                assert "message_ids" not in fetch
                if "narrow" in fetch:
                    ops = {c["operator"] for c in json.loads(fetch["narrow"])}
                    assert "stream" in ops

            # Only the listen stream thread has a JSONL file; read-only streams wrote none.
            assert len(list(tmp_path.rglob("*.jsonl"))) == 1


def test_live_policy_events_update_readonly_scope(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_user(11, "Alice")
        srv.add_stream(10, "ai", invite_only=True, subscribed=True)
        srv.add_stream(20, "pub-sub", invite_only=False, subscribed=True)
        srv.add_stream(21, "pub-unsub", invite_only=False, subscribed=False)
        srv.add_stream(30, "priv-sub", invite_only=True, subscribed=True)
        srv.add_message(
            20,
            "t20",
            "hello 20",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_100,
        )
        srv.add_message(
            21,
            "t21",
            "hello 21",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_200,
        )
        srv.add_message(
            30,
            "t30",
            "hello 30",
            sender_id=11,
            emit_event=False,
            timestamp=1_700_000_300,
        )

        # Listen to private streams; read-only for public streams.
        with running(
            tmp_path,
            srv,
            streams=[],
            listen_private_streams=True,
            read_public_streams=True,
        ) as (_, _, adapter, _):
            ro = adapter.read_backend
            assert ro is not None

            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-30"]
            assert [c.id for c in ro.list_channels()] == ["zulip-ro:20"]
            assert "hello 20" in ro.read_thread("t20", "zulip-ro:20")

            # Live `subscription` add enables stream 21 for read-only access.
            srv.set_subscription(21, True)
            assert srv.wait_for(
                lambda: [c.id for c in ro.list_channels()]
                == ["zulip-ro:20", "zulip-ro:21"]
            )
            assert "hello 21" in ro.read_thread("t21", "zulip-ro:21")

            # Live `subscription` remove revokes stream 21 immediately.
            srv.set_subscription(21, False)
            assert srv.wait_for(
                lambda: [c.id for c in ro.list_channels()] == ["zulip-ro:20"]
            )
            with pytest.raises(ValueError, match="not in read-only scope"):
                ro.read_thread("t21", "zulip-ro:21")

            # Flipping stream 30 private -> public moves it from listen scope to read-only scope.
            srv.push_event(
                {
                    "type": "stream",
                    "op": "update",
                    "stream_id": 30,
                    "name": "priv-sub",
                    "property": "invite_only",
                    "value": False,
                }
            )
            assert srv.wait_for(
                lambda: [c.id for c in ro.list_channels()]
                == ["zulip-ro:20", "zulip-ro:30"]
            )
            assert [c.id for c in adapter.list_channels()] == ["zulip-10"]
            assert "hello 30" in ro.read_thread("t30", "zulip-ro:30")

            # Flipping stream 30 back public -> private moves it back to listen scope and denies ro.
            srv.push_event(
                {
                    "type": "stream",
                    "op": "update",
                    "stream_id": 30,
                    "name": "priv-sub",
                    "property": "invite_only",
                    "value": True,
                }
            )
            assert srv.wait_for(
                lambda: [c.id for c in ro.list_channels()] == ["zulip-ro:20"]
            )
            assert [c.id for c in adapter.list_channels()] == ["zulip-10", "zulip-30"]
            with pytest.raises(ValueError, match="not in read-only scope"):
                ro.list_threads("zulip-ro:30")

            # Deleting stream 20 removes it from read-only scope.
            srv.push_event(
                {"type": "stream", "op": "delete", "streams": [{"stream_id": 20}]}
            )
            assert srv.wait_for(lambda: ro.list_channels() == [])
            with pytest.raises(ValueError, match="not in read-only scope"):
                ro.read_thread("t20", "zulip-ro:20")


def test_readonly_multistream_parallel_order_and_cancel_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeZulipServer() as srv:
        srv.add_user(11, "Alice")
        srv.add_stream(10, "ai", invite_only=False, subscribed=True)
        for sid in range(20, 40):
            srv.add_stream(sid, f"pub-{sid}", invite_only=False, subscribed=True)
            srv.add_message(
                sid,
                "shared",
                f"body {sid}",
                sender_id=11,
                emit_event=False,
                timestamp=1_700_000_000 + sid,
            )

        with running(tmp_path, srv, streams=[10], read_public_streams=True) as (
            _,
            _,
            adapter,
            _,
        ):
            ro = adapter.read_backend
            assert ro is not None

            orig_dispatch = srv.dispatch_http
            barrier = threading.Barrier(2, timeout=5.0)
            pair_lock = threading.Lock()
            paired = 0

            def parallel_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                nonlocal paired
                if path.endswith("/topics"):
                    with pair_lock:
                        take = paired < 2
                        if take:
                            paired += 1
                    if take:
                        barrier.wait()
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", parallel_dispatch)
            page = ro.list_threads()
            assert paired == 2
            assert not barrier.broken
            assert len(page.threads) == 20

            # Ambiguous unscoped read preserves sorted channel order.
            monkeypatch.setattr(srv, "dispatch_http", orig_dispatch)
            expected_chans = ", ".join(f"zulip-ro:{sid}" for sid in range(20, 40))
            with pytest.raises(ValueError, match=expected_chans):
                ro.read_thread("shared")

            # Early 429 on a later stream cancels queued futures even when stream 20 is slow.
            lock = threading.Lock()
            topic_calls = 0

            def rate_limit_dispatch(
                method: str,
                path: str,
                query: dict[str, str],
                form: dict[str, str],
                auth: str,
                **kwargs: Any,
            ) -> tuple[int | str, dict[str, Any] | None]:
                nonlocal topic_calls
                if path.endswith("/topics"):
                    with lock:
                        topic_calls += 1
                    if path.endswith("/21/topics"):
                        return 429, {"result": "error", "msg": "rate limited"}
                    time.sleep(0.12 if path.endswith("/20/topics") else 0.08)
                return orig_dispatch(method, path, query, form, auth, **kwargs)

            monkeypatch.setattr(srv, "dispatch_http", rate_limit_dispatch)
            with pytest.raises(ZulipApiError) as exc_info:
                ro.list_threads()
            assert exc_info.value.status == 429
            assert topic_calls < 20
