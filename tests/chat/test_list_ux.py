"""Tests for settled `agentkit chat list` UX, filtering, stderr notes, and #371 merge."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat
from support.cli import run_cli

from agentkit.chat import Channel, MockRuntime, Thread
from agentkit.chat._external import list_with_externals_rows
from agentkit.chat._listing import (
    DEFAULT_LIST_LIMIT,
    MAX_LIST_LIMIT,
    ListQuery,
    ListStatus,
    UnavailableChannel,
    format_age,
    parse_list_query,
    parse_time_spec,
    render_list,
    suggest_channel,
    unknown_channel_error,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN, ListedThread, ThreadPage
from agentkit.chat.testing import RecordingAdapter

_NOW = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC).timestamp()


class _StructuredExternal:
    """Fake ExternalBackend returning structured `ThreadPage` from `list_threads`."""

    def __init__(
        self,
        prefix: str,
        label: str,
        rows: list[ListedThread],
        *,
        complete: bool = True,
        fail: str | None = None,
    ) -> None:
        self.prefix = prefix
        self._label = label
        self._rows = rows
        self._complete = complete
        self._fail = fail
        self.calls: list[tuple[str | None, ListStatus, int | None]] = []

    def list_channels(self) -> list[Channel]:
        return [Channel(self.prefix, self._label)]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        self.calls.append((channel, status, limit))
        if self._fail is not None:
            raise RuntimeError(self._fail)
        filtered = [
            row
            for row in self._rows
            if (status == "all" or row.status == status)
            and (channel is None or channel == self.prefix or row.channel_id == channel)
        ]
        return ThreadPage(tuple(filtered), complete=self._complete)

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        _ = (ref, channel, limit)
        return ""

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        _ = (channel, title, text, request_id)
        return Thread("ext-1", "ext-1", title)

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        _ = (ref, channel, text, author, request_id)
        return "m-1"


class _PageListThreadsExternal:
    """Fake ExternalBackend returning `ThreadPage` directly from `list_threads`."""

    def __init__(self, prefix: str, label: str, rows: list[ListedThread]) -> None:
        self.prefix = prefix
        self._label = label
        self._rows = rows

    def list_channels(self) -> list[Channel]:
        return [Channel(self.prefix, self._label)]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        _ = (channel, status, limit)
        return ThreadPage(tuple(self._rows), complete=True)

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        _ = (ref, channel, limit)
        return ""

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        _ = (channel, title, text, request_id)
        return Thread("ext-p", "ext-p", title)

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        _ = (ref, channel, text, author, request_id)
        return "m-p"


def _seed(
    root: Path,
    project: str,
    tid: str,
    key: str,
    *,
    title: str,
    status: str = "open",
    mtime: float,
) -> None:
    store = ThreadStore(root)
    thread = Thread(tid, key, title, "", "done" if status == "done" else "open")
    store.save(project, thread)
    path = root / project / "threads" / f"{tid}.json"
    os.utime(path, (mtime, mtime))


def test_parse_time_spec_and_age_formatting() -> None:
    assert parse_time_spec("30m", now=_NOW) == _NOW - 1800
    assert parse_time_spec("6h", now=_NOW) == _NOW - 6 * 3600
    assert parse_time_spec("2d", now=_NOW) == _NOW - 2 * 86400
    assert parse_time_spec("1w", now=_NOW) == _NOW - 7 * 86400
    day_start = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC).timestamp()
    assert parse_time_spec("2026-12-06", now=_NOW, is_until=False) == day_start
    day_end = parse_time_spec("2026-12-06", now=_NOW, is_until=True)
    assert day_start < day_end < day_start + 86400
    assert (
        parse_time_spec("2026-12-06T14:00Z", now=_NOW)
        == datetime(2026, 12, 6, 14, 0, tzinfo=UTC).timestamp()
    )
    assert (
        parse_time_spec("2026-12-06T14:00", now=_NOW)
        == datetime(2026, 12, 6, 14, 0, tzinfo=UTC).timestamp()
    )
    for bad in ("", "0m", "-2h", "2x", "2026-02-30", "yesterday"):
        with pytest.raises(ValueError, match="Invalid time value"):
            parse_time_spec(bad, now=_NOW)

    assert format_age(_NOW - 20, _NOW) == "now"
    assert format_age(_NOW - 12 * 60, _NOW) == "12m ago"
    assert format_age(_NOW - 7 * 3600, _NOW) == "7h ago"
    assert format_age(_NOW - 3 * 86400, _NOW) == "3d ago"
    assert format_age(_NOW - 35 * 86400, _NOW) == "2026-11-02"


def test_render_list_filters_truncates_headers_and_notes() -> None:
    channels = [
        Channel("ch-a", "#alpha"),
        Channel("ch-b", "#beta"),
        Channel("ch-empty", "#empty"),
    ]
    long_title = "A" * 120
    rows = [
        ListedThread("ch-a", "#alpha", "t1", "k1", "open", long_title, _NOW - 10),
        ListedThread("ch-a", "#alpha", "t2", "k2", "open", "Deploy API", _NOW - 720),
        ListedThread("ch-b", "#beta", "t3", "k3", "open", "Older beta", _NOW - 7200),
        ListedThread("ch-b", "#beta", "t4", "k4", "open", "Oldest beta", _NOW - 10800),
    ]
    query = parse_list_query({"limit": 2}, now=_NOW)
    text, notes, shown = render_list(
        channels,
        rows,
        query,
        capped_channels=frozenset({"ch-b"}),
        capped_sources=("T3 Chat (t3)",),
        unavailable=(UnavailableChannel("ext", "Ext", "HTTP 503"),),
        now=_NOW,
    )
    assert shown == 2
    lines = text.splitlines()
    assert lines[0] == "#alpha (ch-a)"
    assert lines[1] == f"- t1 now key=k1 {'A' * 99}\u2026"
    assert lines[2] == "- t2 12m ago key=k2 Deploy API"
    # Active channel pushed past top N stays visible with [0 of T+ shown].
    assert "#beta (ch-b) [0 of 2+ shown]" in lines
    # Unfiltered keeps empty channel header and unavailable stub.
    assert "#empty (ch-empty)" in lines
    assert "Ext (ext) [unavailable]" in lines
    joined_notes = "\n".join(notes)
    assert "Warning: Ext (ext) unavailable: HTTP 503" in joined_notes
    assert f"newest {MAX_LIST_LIMIT} threads" in joined_notes
    assert "Showing 2 of 4+ threads." in joined_notes
    assert "Most hidden: ch-b (2)." in joined_notes
    assert "Older: --until 2026-12-07T10:00:00Z." in joined_notes
    assert "--search <words>" in joined_notes

    # Multi-word case-insensitive AND search omits empty channels.
    search_q = parse_list_query({"search": "api k2"}, now=_NOW)
    s_text, s_notes, s_shown = render_list(channels, rows, search_q, now=_NOW)
    assert s_shown == 1
    assert "#empty" not in s_text
    assert "- t2 12m ago key=k2 Deploy API" in s_text
    assert s_notes == []

    # Empty search names scope and suggests loosening.
    miss_q = parse_list_query({"channel": "ch-a", "search": "nope"}, now=_NOW)
    m_text, m_notes, m_shown = render_list(channels[:1], rows[:2], miss_q, now=_NOW)
    assert m_text == "" and m_shown == 0
    assert len(m_notes) == 1
    assert "--search 'nope'" in m_notes[0]
    assert "--status all" in m_notes[0] and "--all" in m_notes[0]


def test_unknown_channel_error_suggests_label_or_suffix_and_lists_channels() -> None:
    channels = [
        Channel("discord-111-222", "#general"),
        Channel("discord-111-333", "#ops"),
        Channel("t3", "T3 Chat"),
    ]
    err_label = unknown_channel_error("ops", channels)
    assert "Unknown channel: 'ops'." in err_label
    assert "Did you mean discord-111-333 (#ops)?" in err_label
    assert "Available channels:" in err_label
    assert "#general (discord-111-222)" in err_label

    err_suffix = unknown_channel_error("222", channels)
    assert "Did you mean discord-111-222 (#general)?" in err_suffix


def test_issue_371_unified_recency_merge_prevents_external_starvation(
    tmp_path: Path,
) -> None:
    # 5 older local threads + 3 newer structured external threads: limit=4 must
    # return all 3 external threads plus the 1 newest local thread.
    for idx in range(5):
        _seed(
            tmp_path,
            "local-ch",
            f"loc-{idx}",
            f"lk-{idx}",
            title=f"Local {idx}",
            mtime=_NOW - 1000 + idx * 10,
        )
    ext_rows = [
        ListedThread(
            "t3:proj-a", "Backend", "ext-1", "ext-1", "open", "New 1", _NOW - 30
        ),
        ListedThread(
            "t3:proj-a",
            "Backend",
            "ext-2",
            "ext-2",
            "open",
            "New 2",
            _NOW - 20,
            busy=True,
        ),
        ListedThread(
            "t3:proj-b", "Frontend", "ext-3", "ext-3", "open", "New 3", _NOW - 10
        ),
    ]
    ext_a = _StructuredExternal("t3", "T3 Chat", ext_rows)
    ext_b = _StructuredExternal("broken", "Broken", [], fail="connection refused")
    ext_c = _PageListThreadsExternal(
        "slack",
        "Slack",
        [
            ListedThread(
                "slack:eng", "Eng", "sl-1", "sl-1", "open", "Slack newest", _NOW - 5
            )
        ],
    )
    adapter = RecordingAdapter(channels=(Channel("local-ch", "#local"),))

    with chat(tmp_path, adapter, MockRuntime(), externals=(ext_a, ext_b, ext_c)) as (
        _,
        router,
    ):
        res = router.dispatch_command(None, "list", {"all": True, "limit": 4})
        text = res["text"]
        notes = res["notes"]
        assert ext_a.calls == [(None, "open", MAX_LIST_LIMIT)]
        assert "- sl-1" in text and "- ext-3" in text and "- ext-2" in text
        assert "[busy]" in text and "- ext-1" in text
        assert "- loc-4" not in text
        assert "#local (local-ch) [0 of 5 shown]" in text
        assert "Broken (broken) [unavailable]" in text
        assert any("Most hidden: local-ch (5)." in n for n in notes)
        assert any(
            "Warning: Broken (broken) unavailable: connection refused" in n
            for n in notes
        )

        # Targeted external channel fails loudly when unavailable, succeeds with filters.
        with pytest.raises(RuntimeError, match="connection refused"):
            router.dispatch_command(None, "list", {"channel": "broken"})
        filtered = router.dispatch_command(
            None, "list", {"channel": "t3", "search": "New 2"}
        )
        assert "- ext-2" in filtered["text"] and "- ext-1" not in filtered["text"]

        # Unknown channel raises with Did you mean + available channels including externals.
        with pytest.raises(ValueError) as bad_ch:
            router.dispatch_command(None, "list", {"channel": "local"})
        assert "Did you mean local-ch (#local)?" in str(bad_ch.value)
        assert "T3 Chat (t3)" in str(bad_ch.value)


def test_cli_list_flags_exit_codes_default_limit_and_stderr_notes(
    tmp_path: Path,
) -> None:
    # Seed 35 threads so default --limit 30 truncates with stderr guidance notes.
    for idx in range(35):
        _seed(
            tmp_path,
            "p1",
            f"t-{idx:02d}",
            f"k-{idx:02d}",
            title=f"Topic {idx:02d}",
            mtime=_NOW - 3600 + idx * 60,
        )

    cli_results: dict[str, Any] = {}

    def on_turn(_sid: str, _prompt: str, env: Mapping[str, str]) -> None:
        cli_results["default"] = run_cli(["list"], env)
        cli_results["search"] = run_cli(["list", "--search", "Topic 05"], env)
        cli_results["over_max"] = run_cli(
            ["list", "--limit", str(MAX_LIST_LIMIT + 1)], env
        )
        cli_results["bad_since"] = run_cli(["list", "--since", "not-a-time"], env)
        cli_results["bad_range"] = run_cli(
            ["list", "--since", "2026-12-07", "--until", "2026-12-05"], env
        )
        cli_results["unknown_ch"] = run_cli(["list", "--channel", "ops"], env)

    adapter = RecordingAdapter(channels=(Channel("p1", "#ops"), Channel("p2", "#dev")))
    with chat(tmp_path, adapter, MockRuntime(on_turn)) as (_, router):
        router.on_message("p1", "trigger", "go")

    # Default limit caps stdout at 30 rows and sends guidance note to stderr.
    default_res = cli_results["default"]
    assert default_res.returncode == 0
    row_lines = [ln for ln in default_res.stdout.splitlines() if ln.startswith("- ")]
    assert len(row_lines) == DEFAULT_LIST_LIMIT
    assert "#ops (p1) [30 of 36 shown]" in default_res.stdout
    assert "Showing 30 of 36 threads." in default_res.stderr
    assert "Older: --until " in default_res.stderr

    # --search filters accurately with clean stderr.
    search_res = cli_results["search"]
    assert search_res.returncode == 0 and search_res.stderr == ""
    assert "Topic 05" in search_res.stdout and "Topic 06" not in search_res.stdout

    # Invalid CLI arguments fail fast with exit code 2.
    assert cli_results["over_max"].returncode == 2
    assert "--until" in cli_results["over_max"].stderr
    assert cli_results["bad_since"].returncode == 2
    assert "Invalid time value" in cli_results["bad_since"].stderr
    assert cli_results["bad_range"].returncode == 2
    assert "--since must be earlier than --until" in cli_results["bad_range"].stderr

    # Unknown channel fails with exit code 1 and Did you mean hint.
    unknown_res = cli_results["unknown_ch"]
    assert unknown_res.returncode == 1
    assert "Did you mean p1 (#ops)?" in unknown_res.stderr

    # Offline CLI validation rejects >200 without needing a live socket.
    offline = run_cli(
        ["list", "--limit", "201"],
        {ENV_SOCKET: "/nonexistent.sock", ENV_TOKEN: "tok"},
    )
    assert offline.returncode == 2 and "--limit must be <= 200" in offline.stderr


def test_list_review_edge_cases(tmp_path: Path) -> None:
    # Delimited suffix beats earlier undelimited suffix in suggest_channel.
    ch_a = Channel("x123", "#other")
    ch_b = Channel("discord-1-123", "#exact")
    assert suggest_channel("123", [ch_a, ch_b]) == ch_b

    # Overflowing dates and relative spans raise ValueError (not OverflowError).
    with pytest.raises(ValueError, match="Invalid time value"):
        parse_time_spec("9999-12-31", is_until=True)
    with pytest.raises(ValueError, match="Invalid time value"):
        parse_time_spec("9" * 400 + "d", now=1000.0)

    # Whitespace-only --search does not claim a search filter in notes.
    _, notes, _ = render_list(
        [Channel("p1", "#ops")],
        [],
        ListQuery(search="   "),
        now=1000.0,
    )
    assert notes == ["No open threads in all channels. Try --status all."]

    # Resolver ValueError on unknown --channel still emits Did you mean + channel list.
    adapter = RecordingAdapter(channels=(Channel("discord-1-555", "#general"),))
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):

        def reject(_raw: str | None) -> str:
            raise ValueError("not a snowflake")

        with pytest.raises(ValueError, match="Did you mean discord-1-555"):
            router.dispatch_command(
                "sess-1",
                "list",
                {"channel": "general"},
                resolve_channel=reject,
            )

    # Raising list_channels() after empty list_threads isolates the backend as unavailable.
    class _FailingChannelsBackend(_StructuredExternal):
        def list_channels(self) -> list[Channel]:
            raise RuntimeError("channels down")

    merged = list_with_externals_rows(
        [Channel("p1", "#ops")],
        [],
        [_FailingChannelsBackend("ext", "Ext", [])],
        ListQuery(),
        now=1000.0,
    )
    assert "ext [unavailable]" in merged["text"]
    assert any("unavailable" in note for note in merged["notes"])

    # Legacy str-returning ExternalBackend is rejected (must return ThreadPage).
    class _BadReturnExternal(_StructuredExternal):
        def list_threads(
            self,
            channel: str | None = None,
            *,
            status: ListStatus = "open",
            limit: int | None = None,
        ) -> Any:
            _ = (channel, status, limit)
            return "legacy text"

    bad = _BadReturnExternal("bad", "Bad", [])
    with chat(
        tmp_path / "bad_ext", RecordingAdapter(), MockRuntime(), externals=(bad,)
    ) as (
        _,
        router,
    ):
        with pytest.raises(TypeError, match="bad.list_threads must return ThreadPage"):
            router.dispatch_command(None, "list", {"channel": "bad"})
        all_res = router.dispatch_command(None, "list", {"all": True})
        assert "Bad (bad) [unavailable]" in all_res["text"]
        assert any("must return ThreadPage" in note for note in all_res["notes"])
