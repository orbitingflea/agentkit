"""Tests for Discord backfill history paging, snowflake overlaps, retries, and recovery."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import discord
import pytest
from support.discord_harness import (
    FakeClient,
    Harness,
    http_error,
    running,
    sf,
    tagged,
    wait_until,
)

import agentkit.chat._discord_catchup as discord_catchup
from agentkit.chat._discord_catchup import MAX_SYNC_RETRIES
from agentkit.chat._discord_wire import SNOWFLAKE_OVERLAP


def _msg_at(
    h: Harness, text: str, thread: Any, ms: int, *, low: int = 0, **kw: Any
) -> Any:
    msg = h.message(text, channel=thread, **kw)
    msg.id = sf(ms, low=low)
    return msg


def test_backfill_isolates_thread_errors_across_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(discord_catchup, "DEFAULT_PAGE_SIZE", 2)
    with running(tmp_path) as h:
        h.deliver(h.message("broken", mention=True))
        h.deliver(h.message("healthy", mention=True))
        broken, healthy = h.client.created
        broken.history_errors = [http_error(discord.Forbidden, 403, 50001)]
        healthy.messages = [
            h.message(n, channel=healthy) for n in ("one", "two", "three")
        ]
        h.guild.active = [broken, healthy]

        with caplog.at_level(logging.WARNING, logger="agentkit.chat.discord"):
            h.fire("ready").result(timeout=5)

        assert h.user_texts(broken) == tagged(h, "broken")
        assert h.user_texts(healthy) == tagged(h, "healthy", "one", "two", "three")
        assert "Failed to backfill Discord thread" in caplog.text
        assert len(healthy.history_calls) == 2


def test_pre_ready_live_message_after_connect_backfills_missed_first(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]

        h.fire("connect").result(timeout=5)
        thread.messages = [h.message("missed offline", channel=thread)]
        live_msg = h.message("live pre-ready", channel=thread)
        h.deliver(live_msg)
        assert h.user_texts(thread) == tagged(
            h, "start", "missed offline", "live pre-ready"
        )
        assert len(thread.history_calls) == 1

        h.fire("ready").result(timeout=5)
        assert len(thread.history_calls) == 1


def test_upper_overlap_catches_same_ms_sibling_above_live_msg_id(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]

        h.fire("connect").result(timeout=5)
        live_msg = _msg_at(h, "live low", thread, 5_000, low=1)
        missed = _msg_at(h, "missed high same-ms", thread, 5_000, low=2)
        thread.messages = [live_msg, missed]

        h.deliver(live_msg)
        assert h.user_texts(thread) == tagged(
            h, "start", "live low", "missed high same-ms"
        )


def test_lower_overlap_catches_same_ms_sibling_but_never_pre_adoption(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (tracked,) = h.client.created
        m1 = _msg_at(h, "m1", tracked, 10_000, low=1)
        h.deliver(m1)
        m2 = _msg_at(h, "m2", tracked, 20_000, low=5)
        h.deliver(m2)
        missed = _msg_at(h, "same-ms lower sibling", tracked, 20_000, low=1)
        tracked.messages = [m1, missed, m2]

        adopted = h.thread("Human Thread", channel_id=sf(1_000))
        pre = _msg_at(h, "before bot", adopted, 10_000, low=1)
        adopt = _msg_at(h, "please help", adopted, 10_500, low=1, mention=True)
        after = _msg_at(h, "after adopt", adopted, 11_000, low=1)
        h.deliver(adopt)
        adopted.messages = [pre, adopt, after]

        h.guild.active = [tracked, adopted]
        h.fire("ready").result(timeout=5)

        assert h.user_texts(tracked) == tagged(
            h, "start", "m1", "m2", "same-ms lower sibling"
        )
        assert h.user_texts(adopted) == tagged(h, "please help", "after adopt")


def test_backfill_advances_past_500_filtered_only_messages(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        bot_noise = [
            _msg_at(h, f"bot {i}", thread, (i + 1) * 1000, author=h.client.user)
            for i in range(520)
        ]
        thread.messages = [
            *bot_noise,
            _msg_at(h, "after 520 bot msgs", thread, 525_000),
        ]

        h.fire("ready").result(timeout=5)

        assert h.user_texts(thread) == tagged(h, "start", "after 520 bot msgs")

        calls_before = len(thread.history_calls)
        h.fire("ready").result(timeout=5)
        assert len(thread.history_calls) == calls_before + 1


def test_backfill_preserves_earlier_pages_on_later_page_failure_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_catchup, "DEFAULT_PAGE_SIZE", 2)
    monkeypatch.setattr(discord_catchup, "RETRY_BASE", 0.01)
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        thread.messages = [
            h.message(n, channel=thread) for n in ("page1 a", "page1 b", "page2 c")
        ]

        real_history = thread.history
        calls = 0

        async def flaky_history(**kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise http_error(discord.HTTPException, 503, 0)
            async for item in real_history(**kwargs):
                yield item

        monkeypatch.setattr(thread, "history", flaky_history)
        h.fire("ready").result(timeout=5)

        wait_until(
            lambda: h.user_texts(thread)
            == tagged(h, "start", "page1 a", "page1 b", "page2 c")
        )
        assert calls >= 3


def test_backfill_skips_poison_message_and_advances_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with running(tmp_path) as h:
        starter = h.message("start", mention=True)
        starter.id = sf(0)
        h.deliver(starter)
        (thread,) = h.client.created
        h.guild.active = [thread]
        m1 = _msg_at(h, "good 1", thread, 10_000)
        m2 = _msg_at(h, "poison", thread, 20_000)
        m3 = _msg_at(h, "good 3", thread, 30_000)
        thread.messages = [m1, m2, m3]

        real_ingest = h.router.ingest_message

        def flaky_ingest(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("ext_id") == str(m2.id):
                raise ValueError("bad payload")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(h.router, "ingest_message", flaky_ingest)
        with caplog.at_level(logging.WARNING, logger="agentkit.chat.discord"):
            h.fire("ready").result(timeout=5)

        assert h.user_texts(thread) == tagged(h, "start", "good 1", "good 3")
        assert "Skipping invalid Discord message" in caplog.text

        # Next reconnect starts from m3 - overlap, proving scan_cursor == m3.id.
        thread.history_calls.clear()
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        assert thread.history_calls == [
            {"after": m3.id - SNOWFLAKE_OVERLAP, "oldest_first": True, "limit": 100}
        ]


def test_permanent_4xx_unblocks_and_archive_abandons_sync_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(discord_catchup, "RETRY_BASE", 0.005)

    with running(tmp_path) as h:
        for label in ("t400", "t500", "t_core_err", "t_ingest", "t500_live"):
            h.deliver(h.message(label, mention=True))
        t400, t500, t_core_err, t_ingest, t500_live = h.client.created
        counts = {"400": 0, "500": 0, "core": 0, "ingest": 0, "500_live": 0}
        core_fail = True

        def fail_history(key: str, status: int, code: int) -> Any:
            async def _gen(**kwargs: Any) -> Any:
                _ = kwargs
                counts[key] += 1
                raise http_error(discord.HTTPException, status, code)
                yield  # pragma: no cover

            return _gen

        monkeypatch.setattr(t400, "history", fail_history("400", 400, 50035))
        monkeypatch.setattr(t500, "history", fail_history("500", 500, 0))
        monkeypatch.setattr(t500_live, "history", fail_history("500_live", 500, 0))

        missed_core = h.message("missed core write", channel=t_core_err)
        t_core_err.messages = [missed_core]
        real_receive = h.core.receive

        def fail_receive(*args: Any, **kwargs: Any) -> Any:
            if core_fail and kwargs.get("ext_id") == str(missed_core.id):
                counts["core"] += 1
                raise OSError("disk I/O error")
            return real_receive(*args, **kwargs)

        monkeypatch.setattr(h.core, "receive", fail_receive)

        bad_ingest = h.message("bad backfill", channel=t_ingest)
        t_ingest.messages = [bad_ingest]
        real_ingest = h.router.ingest_message

        def fail_ingest(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("ext_id") == str(bad_ingest.id):
                counts["ingest"] += 1
                raise RuntimeError("persistent ingest error")
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(h.router, "ingest_message", fail_ingest)

        h.guild.active = [t400, t500, t_core_err, t_ingest, t500_live]
        with caplog.at_level(logging.WARNING, logger="agentkit.chat.discord"):
            h.fire("ready").result(timeout=5)
            # Permanent 400 marks caught in 1 try and admits live immediately.
            h.deliver(h.message("live 400", channel=t400))
            # Valid archive abandons SyncEvent backoff and closes promptly.
            h.update(t500, name="t500", thread_metadata={"archived": True}).result(5)
            # Persistent 500 on live message exhausts retries without wedging or gap-admitting.
            wait_until(lambda: counts["500_live"] == MAX_SYNC_RETRIES)
            h.deliver(h.message("live during 500", channel=t500_live))
            h.update(
                t500_live, name="t500_live", thread_metadata={"archived": True}
            ).result(5)
            wait_until(lambda: counts["core"] == MAX_SYNC_RETRIES)
            # Once Core recovers, next live message catches up missed_core first.
            core_fail = False
            h.deliver(h.message("live after core recovery", channel=t_core_err))
            # Poison RuntimeError in history skips that message and admits live.
            h.deliver(h.message("live after bad ingest", channel=t_ingest))

        assert counts["400"] == 1
        assert 1 <= counts["500"] <= MAX_SYNC_RETRIES
        assert counts["500_live"] == 2 * MAX_SYNC_RETRIES
        assert counts["ingest"] == 1
        assert h.user_texts(t400) == tagged(h, "t400", "live 400")
        assert h.user_texts(t500_live) == tagged(h, "t500_live")
        assert {s.key: s.status for s in h.summaries()}[str(t500.id)] == "done"
        assert {s.key: s.status for s in h.summaries()}[str(t500_live.id)] == "done"
        assert h.user_texts(t_core_err) == tagged(
            h, "t_core_err", "missed core write", "live after core recovery"
        )
        assert h.user_texts(t_ingest) == tagged(h, "t_ingest", "live after bad ingest")


def test_sync_exhaustion_preserves_watermark_for_next_message_or_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_catchup, "RETRY_BASE", 0.005)

    with running(tmp_path / "reconnect") as h:
        starter = h.message("start", mention=True)
        starter.id = sf(0)
        h.deliver(starter)
        (thread,) = h.client.created
        m1 = _msg_at(h, "m1", thread, 1_000)
        h.deliver(m1)
        missed = _msg_at(h, "missed during outage", thread, 10_000)
        thread.messages = [m1, missed]
        h.guild.active = [thread]

        real_history = thread.history
        outage, failed_calls = True, 0

        async def flaky_history(**kwargs: Any) -> Any:
            nonlocal failed_calls
            if outage:
                failed_calls += 1
                raise http_error(discord.HTTPException, 500, 0)
            async for item in real_history(**kwargs):
                yield item

        monkeypatch.setattr(thread, "history", flaky_history)
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        wait_until(lambda: failed_calls == MAX_SYNC_RETRIES)

        # Outage clears before live message arrives: catch-up runs first (zero gap).
        outage = False
        live = _msg_at(h, "live after recovery", thread, 20_000)
        thread.messages.append(live)
        h.deliver(live)
        assert h.user_texts(thread) == tagged(
            h, "start", "m1", "missed during outage", "live after recovery"
        )

        thread.history_calls.clear()
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        assert thread.history_calls == [
            {
                "after": live.id - SNOWFLAKE_OVERLAP,
                "oldest_first": True,
                "limit": 100,
            }
        ]

    # Cold-start Core I/O exhaustion leaves caught < epoch so next live catches up first.
    cold_dir = tmp_path / "cold_start"
    with running(cold_dir) as h:
        starter = h.message("cold start", mention=True)
        starter.id = sf(0)
        h.deliver(starter)
        (saved_t,) = h.client.created
        saved_m1 = _msg_at(h, "saved m1", saved_t, 1_000)
        h.deliver(saved_m1)
        channel_id, tag_1 = h.channel.id, f"[alice <@{h.alice.id}>]"

    with running(cold_dir, client=FakeClient(), channel_id=channel_id) as h:
        live_t = h.thread("cold start", channel_id=saved_t.id)
        h.guild.active = [live_t]
        m1_hist = h.message("saved m1", channel=live_t)
        m1_hist.id = saved_m1.id
        live_t.messages = [m1_hist, _msg_at(h, "missed on startup", live_t, 10_000)]

        real_list = h.core.list_message_records
        core_outage, core_errs = True, 0

        def flaky_list(*args: Any, **kwargs: Any) -> Any:
            nonlocal core_errs
            if core_outage:
                core_errs += 1
                raise OSError("temporary Core I/O error")
            return real_list(*args, **kwargs)

        monkeypatch.setattr(h.core, "list_message_records", flaky_list)
        h.fire("ready").result(timeout=5)
        wait_until(lambda: core_errs == MAX_SYNC_RETRIES)

        core_outage = False
        live_cold = _msg_at(h, "live after core recovery", live_t, 20_000)
        live_t.messages.append(live_cold)
        h.deliver(live_cold)

        assert h.user_texts(live_t) == [
            f"{tag_1} cold start",
            f"{tag_1} saved m1",
            *tagged(h, "missed on startup", "live after core recovery"),
        ]
