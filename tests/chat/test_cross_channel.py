"""Tests for cross-channel `list` and `read` in the store, Core, and CLI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat
from support.cli import run_cli

from agentkit.chat import Channel, MockAdapter, MockRuntime, Thread
from agentkit.chat._listing import (
    check_list_status,
    format_thread_rows,
    list_args,
    read_args,
    validate_limit,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ListedThread


class ChannelAdapter(MockAdapter):
    """MockAdapter with labeled channels and a hidden set of projects."""

    def __init__(
        self, channels: tuple[Any, ...] = (), hidden: tuple[str, ...] = ()
    ) -> None:
        super().__init__()
        self.channels = list(channels)
        self.hidden = set(hidden)

    def list_channels(self) -> list[Any]:
        return list(self.channels)

    def owns_project(self, project: str) -> bool:
        return project not in self.hidden


def _bad(err: type[Exception], match: str, fn: Any) -> None:
    with pytest.raises(err, match=match):
        fn()


def _seed(
    root: Path,
    project: str,
    tid: str,
    key: str,
    *,
    title: str = "",
    status: str = "open",
    text: str = "",
    mtime: float = 1000.0,
) -> Thread:
    store = ThreadStore(root)
    shown = title or key
    thread = Thread(tid, key, shown, "", cast(Any, status), title_shown=(shown,))
    store.save(project, thread)
    if text:
        store.append_message(project, tid, "user", text)
    for ext in (".json", ".jsonl"):
        path = root / project / "threads" / f"{tid}{ext}"
        if path.exists():
            os.utime(path, (mtime, mtime))
    return thread


def test_store_lists_projects_and_loads_exact_case(tmp_path: Path) -> None:
    a = _seed(tmp_path, "p1", "abc123", "dup")
    _seed(tmp_path, "p2", "b1", "dup")
    (tmp_path / "no-threads").mkdir()
    store = ThreadStore(tmp_path)
    assert store.list_projects() == ["p1", "p2"]
    assert store.load_exact("p1", "abc123") == a
    assert store.load_exact("p1", "ABC123") is None
    assert store.load_exact("p1", ".hidden") is None
    assert ThreadStore(tmp_path / "absent").list_projects() == []


def test_listing_args_are_checked() -> None:
    assert validate_limit(None) is None and validate_limit(3) == 3
    for bad in (0, -1, True, "2", 1.5):
        _bad(ValueError, "positive integer", lambda b=bad: validate_limit(b))
    assert check_list_status("all") == "all"
    _bad(ValueError, "Invalid status", lambda: check_list_status("closed"))
    assert list_args({}) == (None, False, "open", None)
    assert list_args({"channel": "p", "status": "done", "limit": 2}) == (
        "p",
        False,
        "done",
        2,
    )
    assert read_args({"thread": "t", "channel": "p", "limit": 1}) == ("t", "p", 1)
    _bad(
        ValueError, "--all cannot be", lambda: list_args({"channel": "p", "all": True})
    )
    _bad(TypeError, "all must be a boolean", lambda: list_args({"all": "yes"}))
    _bad(TypeError, "channel must be a string", lambda: list_args({"channel": 5}))
    _bad(ValueError, "--channel needs --thread", lambda: read_args({"channel": "p"}))
    _bad(TypeError, "thread must be a string", lambda: read_args({"thread": 7}))


def test_format_thread_rows_groups_limits_and_flattens_lines() -> None:
    channels = [Channel("c b", "#ops\nteam"), Channel("a"), Channel("z")]
    rows = [
        ListedThread("c b", "#ops\nteam", "t2", "k 2\nx", "done", "Topic", 3.0),
        ListedThread("a", "", "t3", "k3", "open", "k3", 2.0),
        ListedThread("a", "", "t1", "t1", "open", "Hello\n  world", 1.0),
        ListedThread("ghost", "", "t4", "k4", "open", "", 0.0),
    ]
    assert format_thread_rows(channels, rows, None) == (
        "#ops team (c b)\n- t2 key=k 2 x (done) Topic\na\n- t3 key=k3\n"
        "- t1 Hello world\nghost\n- t4 key=k4\nz"
    )
    # The limit applies across channels; channels left empty keep their header.
    assert format_thread_rows(channels, rows, 2) == (
        "#ops team (c b)\n- t2 key=k 2 x (done) Topic\na\n- t3 key=k3\nz"
    )
    assert format_thread_rows([], [], None) == ""


def test_core_lists_visible_channels_and_threads(tmp_path: Path) -> None:
    adapter = ChannelAdapter(
        (Channel("p1", "#one"), Channel("p3", "#empty"), Channel("hide", "#h")),
        hidden=("hide",),
    )
    _seed(tmp_path, "p1", "a1", "k-a1", title="Alpha", mtime=3000)
    _seed(tmp_path, "p1", "a2", "k-a2", status="done", mtime=4000)
    _seed(tmp_path, "p2", "b1", "k-b1", mtime=2000)
    _seed(tmp_path, "hide", "h1", "k-h1", mtime=5000)
    with chat(tmp_path, adapter, MockRuntime()) as (core, _):
        assert core.list_channels() == [
            Channel("p1", "#one"),
            Channel("p2"),
            Channel("p3", "#empty"),
        ]
        assert sorted((p, t.id) for p, t in core.list_all_threads()) == [
            ("p1", "a1"),
            ("p1", "a2"),
            ("p2", "b1"),
        ]
        assert [t.id for _, t in core.list_all_threads(status="done")] == ["a2"]
        assert [t.id for _, t in core.list_all_threads(channel="p2")] == ["b1"]
        assert core.list_all_threads(channel="hide") == []
        assert core.format_thread_list() == (
            "#one (p1)\n- a1 key=k-a1 Alpha\np2\n- b1 key=k-b1\n#empty (p3)"
        )
        assert core.format_thread_list(status="all", limit=1) == (
            "#one (p1)\n- a2 key=k-a2 (done)\np2\n#empty (p3)"
        )
        assert core.format_thread_list(channel="p3") == "#empty (p3)"
        assert core.format_thread_list(channel="p2", status="done") == "p2"
        for bad in ("hide", "nope"):
            _bad(
                ValueError,
                f"Unknown channel: '{bad}'",
                lambda b=bad: core.format_thread_list(channel=b),
            )
        _bad(
            ValueError,
            "Invalid status",
            lambda: core.format_thread_list(status=cast(Any, "closed")),
        )
        adapter.channels.append("p9")
        _bad(TypeError, "must return Channel items", core.list_channels)


def test_resolve_thread_prefers_ids_local_keys_and_rejects_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = ChannelAdapter(hidden=("hide",))
    local = _seed(tmp_path, "p1", "a1", "shared", text="local")
    foreign = _seed(tmp_path, "p2", "shared", "k-b", text="foreign")
    for args in (
        ("p1", "a2", "dup", "dup one"),
        ("p2", "b2", "dup", "dup two"),
        ("p1", "same1", "s1", ""),
        ("p2", "same1", "s2", ""),
        ("p2", "id2", "k-id2", "by id"),
        ("hide", "h1", "k-h1", "secret"),
    ):
        _seed(tmp_path, *args[:3], text=args[3])
    with chat(tmp_path, adapter, MockRuntime()) as (core, _):
        assert core.resolve_thread("id2")[0] == "p2"
        assert core.resolve_thread("k-id2")[0] == "p2"
        assert core.resolve_thread("shared", preferred_channel="p1") == ("p1", local)
        assert core.resolve_thread("shared") == ("p2", foreign)
        assert core.resolve_thread("shared", channel="p2") == ("p2", foreign)
        assert core.resolve_thread("dup", channel="p2")[1].id == "b2"
        assert core.resolve_thread("dup", preferred_channel="p1")[1].id == "a2"
        _bad(
            ValueError,
            r"Thread key 'dup' is in several channels; pass --channel: p1, p2",
            lambda: core.resolve_thread("dup"),
        )
        _bad(
            ValueError,
            "Thread ID 'same1' is in several",
            lambda: core.resolve_thread("same1", preferred_channel="p9"),
        )
        _bad(ValueError, "thread must be non-empty", lambda: core.resolve_thread(""))
        _bad(
            TypeError,
            "thread must be a string",
            lambda: core.resolve_thread(cast(Any, 7)),
        )
        _bad(ValueError, "positive integer", lambda: core.read_thread("id2", limit=0))
        for ref in ("k-h1", "h1", "nope"):
            for fn in (core.resolve_thread, core.read_thread):
                _bad(ValueError, f"Unknown thread: '{ref}'", lambda f=fn, r=ref: f(r))
        for ch in ("hide", "p1", "../x"):
            _bad(
                ValueError,
                f"Unknown thread 'h1' in channel '{ch}'",
                lambda c=ch: core.resolve_thread("h1", channel=c),
            )

        dup_m1 = core.list_messages("p1", "dup")[0].id
        shared_m1 = core.list_messages("p1", "shared")[0].id
        assert core.read_thread("dup", channel="p1") == f"[{dup_m1}] user: dup one"
        assert (
            core.read_thread("shared", preferred_channel="p1")
            == f"[{shared_m1}] user: local"
        )

        original = ThreadStore.load

        def folding_load(store: ThreadStore, project: str, tid: str) -> Any:
            folded = tmp_path / project / "threads" / f"{tid.lower()}.json"
            if tid != tid.lower() and folded.exists():
                raise ValueError(f"Malformed thread file: {tid}.json")
            return original(store, project, tid)

        monkeypatch.setattr(ThreadStore, "load", folding_load)
        _bad(
            ValueError,
            "Unknown thread 'ID2' in channel 'p2'",
            lambda: core.resolve_thread("ID2", channel="p2"),
        )
        _bad(
            ValueError,
            "Unknown thread: 'ID2'",
            lambda: core.read_thread("ID2", preferred_channel="p2"),
        )


def test_core_read_and_session_actions_cross_channels(tmp_path: Path) -> None:
    adapter = ChannelAdapter((Channel("p1", "#one"),))
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p2", "k2", "over there")
        router.on_message("p1", "k1", "here")
        session = router.session("sess-2")
        assert session is not None
        (other,) = [t for _, t in core.list_all_threads(channel="p2")]
        (own,) = [t for _, t in core.list_all_threads(channel="p1")]
        k2_m1 = core.list_messages("p2", "k2")[0].id
        k1_m1 = core.list_messages("p1", "k1")[0].id
        want_k2 = f"[{k2_m1}] user: over there"
        assert core.read("p1", "k1", target_key="k2") == want_k2
        assert core.read("p1", "k1", target_key=other.id, channel="p2") == want_k2
        assert session.read(target_key="k2", limit=1) == want_k2
        assert session.read() == f"[{k1_m1}] user: here"
        assert session.list_threads() == f"#one (p1)\n- {own.id} now key=k1"
        assert session.list_threads(channel="p2") == f"p2\n- {other.id} now key=k2"
        everything = session.list_threads(all_channels=True)
        assert everything.count("\n- ") == 2 and "p2\n" in everything
        assert session.list_threads(status="done") == "#one (p1)"
        _bad(
            ValueError,
            "Unknown thread 'k2' in channel 'p1'",
            lambda: core.read("p1", "k1", target_key="k2", channel="p1"),
        )
        _bad(
            ValueError,
            "--channel needs --thread",
            lambda: core.read("p1", "k1", channel="p2"),
        )
        _bad(ValueError, "--channel needs --thread", lambda: session.read(channel="p1"))
        _bad(
            ValueError,
            "--all cannot be combined",
            lambda: session.list_threads(channel="p2", all_channels=True),
        )
        _bad(ValueError, "positive integer", lambda: session.list_threads(limit=0))


def test_cli_list_and_read_cross_channels(tmp_path: Path) -> None:
    outputs: dict[str, Any] = {}

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if not prompt.endswith("go"):
            return
        for name, args in {
            "list": ["list"],
            "all": ["list", "--all", "--status", "all", "--limit", "5"],
            "p2": ["list", "--channel", "p2"],
            "read": ["read", "--thread", "k2", "--channel", "p2", "--limit", "1"],
            "both": ["list", "--all", "--channel", "p2"],
            "limit": ["list", "--limit", "0"],
            "orphan": ["read", "--channel", "p2"],
            "bad": ["read", "--thread", "k2", "--channel", "p1"],
        }.items():
            outputs[name] = run_cli(args, env)

    adapter = ChannelAdapter((Channel("p2", "#two"),))
    with chat(tmp_path, adapter, MockRuntime(on_turn)) as (core, router):
        router.on_message("p2", "k2", "over there")
        router.on_message("p1", "k1", "go")
        k2_m1 = core.list_messages("p2", "k2")[0].id
        ids = {t.key: t.id for _, t in core.list_all_threads()}

    def ok(name: str) -> str:
        result = outputs[name]
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert ok("list") == f"p1\n- {ids['k1']} now key=k1\n"
    assert ok("all").count("\n- ") == 2
    assert ok("p2") == f"#two (p2)\n- {ids['k2']} now key=k2\n"
    assert ok("read") == f"[{k2_m1}] user: over there\n"
    for name, err in (
        ("both", "agentkit chat list: --all cannot be combined with --channel\n"),
        ("limit", "agentkit chat list: --limit must be >= 1\n"),
        ("orphan", "agentkit chat read: --channel needs --thread\n"),
    ):
        assert (outputs[name].returncode, outputs[name].stderr) == (2, err)
    assert outputs["bad"].returncode == 1
    assert "Unknown thread 'k2' in channel 'p1'" in outputs["bad"].stderr


def test_excluded_channel_is_not_scanned_and_case_alias_is_denied(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, "p1", "t1", "k1", text="ok")
    with chat(tmp_path, MockAdapter(), MockRuntime()):
        pass
    bad_dir = tmp_path / "hidden" / "threads"
    bad_dir.mkdir(parents=True)
    (bad_dir / "t1.json").write_text("{not json", encoding="utf-8")
    with chat(tmp_path, ChannelAdapter((), hidden=("hidden",)), MockRuntime()) as (
        core,
        _,
    ):
        assert core.resolve_thread("t1") == ("p1", core.list_all_threads()[0][1])
        assert core.resolve_thread("t1", channel="p1")[0] == "p1"
        assert core.list_all_threads(channel="HIDDEN") == []
        with pytest.raises(ValueError, match="Unknown thread 'k1' in channel 'HIDDEN'"):
            core.resolve_thread("k1", channel="HIDDEN")


def test_same_channel_key_beats_colliding_id(tmp_path: Path) -> None:
    first = _seed(tmp_path, "p1", "id-one", "k1", text="by id")
    second = _seed(tmp_path, "p1", "id-two", "id-one", text="by key")
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, _):
        assert core.resolve_thread("id-one", channel="p1") == ("p1", second)
        assert core.resolve_thread("id-one", preferred_channel="p1") == ("p1", second)
        m1_id = core.list_messages("p1", "id-one")[0].id
        assert core.read("p1", "k1", target_key="id-one") == f"[{m1_id}] user: by key"
        assert core.resolve_thread("k1", channel="p1") == ("p1", first)
