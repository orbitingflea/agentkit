"""Tests for Discord `/taskboard` codec, board filtering/sorting, config, and provider."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from support.discord_harness import make_task

from agentkit.chat._discord_cli import load_config
from agentkit.chat._taskboard import (
    CUSTOM_ID_MAX_LEN,
    BoardState,
    CommandTaskProvider,
    TaskboardConfig,
    TaskboardError,
    decode_action,
    encode_action,
    filter_projects,
    parse_tasks,
    prepare_board,
)


def _base_discord_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "b.sock"),
        "guild_ids": [1],
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "p",
            "provider": "codex",
            "model": "m",
        },
    }
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    ("action", "state", "task_id"),
    [
        ("t", BoardState(filter="active", page=0, expanded="t-12"), "t-12"),
        (
            "t",
            BoardState(
                filter="blocked", page=2, expanded=None, project="agentkit-chat"
            ),
            "t-12",
        ),
        (
            "f",
            BoardState(
                filter="in_progress", page=0, expanded=None, project="proj:a/b c%d"
            ),
            None,
        ),
        (
            "p",
            BoardState(filter="todo", page=1, expanded=None, project="中文项目"),
            None,
        ),
        (
            "r",
            BoardState(filter="done", page=3, expanded="task:99/x", project="p1"),
            None,
        ),
        ("n", BoardState(filter="active", page=4, expanded=None, project=None), None),
    ],
)
def test_codec_round_trip(action: Any, state: BoardState, task_id: str | None) -> None:
    cid = encode_action(action, state, task_id=task_id)
    assert cid.startswith("tb:")
    assert len(cid) <= CUSTOM_ID_MAX_LEN
    assert decode_action(cid) == state


def test_codec_preserves_long_cjk_and_overlong_project() -> None:
    cjk_project = "中文项目名称超过十个字符用来测试看板筛选"
    for act, tid, exp in (
        ("t", "t-7", "t-7"),
        ("f", None, None),
        ("p", None, None),
        ("r", None, "t-7"),
        ("n", None, None),
    ):
        state = BoardState(filter="active", page=1, expanded=exp, project=cjk_project)
        cid = encode_action(act, state, task_id=tid)
        assert len(cid) <= CUSTOM_ID_MAX_LEN
        assert decode_action(cid) == state

    # Literal project names starting with "~" must round-trip as literal names.
    tilde_state = BoardState(filter="active", page=0, project="~0123456789abcdef")
    tilde_cid = encode_action("f", tilde_state)
    assert len(tilde_cid) <= CUSTOM_ID_MAX_LEN
    assert decode_action(tilde_cid) == tilde_state

    # Legacy percent-encoded custom_ids remain decodable.
    assert decode_action(
        "tb:f:a:0::%E4%B8%AD%E6%96%87%E9%A1%B9%E7%9B%AE"
    ) == BoardState(filter="active", page=0, expanded=None, project="中文项目")
    assert decode_action("tb:t:t-1:a:0:1:proj%3Aa%2Fb%20c%25d") == BoardState(
        filter="active", page=0, expanded="t-1", project="proj:a/b c%d"
    )

    # Overlong project names fall back to a project hash instead of dropping scope.
    long_project = "proj-" + "x" * 120
    state = BoardState(filter="active", page=1, expanded="t-7", project=long_project)
    cid = encode_action("t", state, task_id="t-7")
    assert len(cid) <= CUSTOM_ID_MAX_LEN
    decoded = decode_action(cid)
    assert decoded is not None
    assert decoded.filter == "active"
    assert decoded.page == 1
    assert decoded.expanded == "t-7"
    assert decoded.project is None
    assert decoded.project_hash is not None

    cid_filter = encode_action("f", BoardState(filter="done", project=long_project))
    assert len(cid_filter) <= CUSTOM_ID_MAX_LEN
    decoded_filter = decode_action(cid_filter)
    assert decoded_filter is not None
    assert decoded_filter.filter == "done"
    assert decoded_filter.project is None
    assert decoded_filter.project_hash == decoded.project_hash

    # Even with both an overlong task_id and an overlong project, project scope is kept.
    huge_id = "task-" + "z" * 130
    cid_both = encode_action(
        "t",
        BoardState(filter="active", page=0, expanded=huge_id, project=long_project),
        task_id=huge_id,
    )
    assert len(cid_both) <= CUSTOM_ID_MAX_LEN
    decoded_both = decode_action(cid_both)
    assert decoded_both is not None
    assert decoded_both.expanded is None
    assert decoded_both.project is None
    assert decoded_both.project_hash == decoded.project_hash


def test_codec_handles_overlong_task_id() -> None:
    huge_id = "task-" + "z" * 130
    cid = encode_action("t", BoardState(expanded=huge_id), task_id=huge_id)
    assert len(cid) <= CUSTOM_ID_MAX_LEN
    assert decode_action(cid) == BoardState(filter="active", page=0, expanded=None)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "other:f:a:0::",
        "tb:",
        "tb:x:a:0::",
        "tb:f:z:0::",
        "tb:f:a:-1::",
        "tb:f:a:abc::",
        "tb:f:a:0:",
        "tb:f:a:0:::",
        "tb:t::a:0:1:",
        "tb:t:t-1:a:0:2:",
        "tb:t:t-1:a:0:1",
        "tb:f:a:0::%FF",
        "tb:f:a:0::~",
        "tb:f:a:0::~not-hex",
        "tb:f:a:0::~ABCDEF0123456789",
        "tb:" + "a" * 105,
    ],
)
def test_decode_action_rejects_malformed(bad_id: str) -> None:
    assert decode_action(bad_id) is None


def test_prepare_board_filters_counts_sorts_and_paginates() -> None:
    tasks = [
        make_task(
            "t-1", state="todo", projects=("p1",), updated_at="2026-12-01T10:00:00Z"
        ),
        make_task(
            "t-2", state="todo", projects=("p1",), updated_at="2026-12-01T10:00:00Z"
        ),
        make_task(
            "t-10", state="todo", projects=("p1",), updated_at="2026-12-01T10:00:00Z"
        ),
        make_task(
            "t-3",
            state="in_progress",
            projects=("p1",),
            updated_at="2026-12-02T08:00:00+00:00",
        ),
        make_task(
            "t-4",
            state="in_progress",
            projects=("p1",),
            updated_at="2026-12-02T09:00:00Z",
        ),
        make_task(
            "t-5", state="blocked", projects=("p1",), updated_at="2026-11-30T00:00:00Z"
        ),
        make_task(
            "t-6", state="done", projects=("p1",), updated_at="2026-12-03T12:00:00Z"
        ),
        make_task(
            "t-99", state="blocked", projects=("p2",), updated_at="2026-12-03T13:00:00Z"
        ),
    ]

    page0 = prepare_board(
        tasks,
        BoardState(filter="active", page=0, expanded="t-1", project="p1"),
        page_size=3,
    )
    assert (
        page0.counts.blocked,
        page0.counts.in_progress,
        page0.counts.todo,
        page0.counts.done,
    ) == (1, 2, 3, 1)
    assert [t.id for t in page0.items] == ["t-5", "t-4", "t-3"]
    assert page0.total_pages == 2
    assert page0.state.expanded is None

    # Out-of-range page clamps to last page; numeric ID suffix breaks timestamp ties.
    page_last = prepare_board(
        tasks,
        BoardState(filter="active", page=99, expanded="t-10", project="p1"),
        page_size=3,
    )
    assert page_last.state.page == 1
    assert [t.id for t in page_last.items] == ["t-10", "t-2", "t-1"]
    assert page_last.state.expanded == "t-10"

    # Specific state filter returns only done tasks while keeping full project counts.
    done_page = prepare_board(
        tasks, BoardState(filter="done", project="p1"), page_size=8
    )
    assert [t.id for t in done_page.items] == ["t-6"]
    assert done_page.counts.blocked == 1
    assert done_page.counts.done == 1


def test_filter_projects_prefix_first_and_capped() -> None:
    names = [f"proj-{i:02d}" for i in range(30)] + ["my-proj", "PROJ-alpha"]
    assert len(filter_projects(names)) == 25
    assert filter_projects(["my-proj", "PROJ-alpha", "x"], "proj") == [
        "PROJ-alpha",
        "my-proj",
    ]


def test_taskboard_config_validation() -> None:
    cfg = TaskboardConfig(command=("echo", "[]"))
    assert cfg.command_name == "taskboard"
    assert cfg.timeout == 10.0
    assert cfg.page_size == 8
    with pytest.raises(ValueError, match="command_name"):
        TaskboardConfig(command=("echo",), command_name="Bad Name!")
    with pytest.raises(ValueError, match="page_size"):
        TaskboardConfig(command=("echo",), page_size=9)
    with pytest.raises(ValueError, match="timeout"):
        TaskboardConfig(command=("echo",), timeout=0)


def test_parse_tasks_defensive() -> None:
    raw = [
        {
            "id": "t-1",
            "title": "Valid",
            "state": "blocked",
            "projects": ["a", "", "a", 123, "b"],
            "thread_key": "th-1",
            "overview": "o",
            "status": "s",
            "ask": "q",
            "body": "b",
            "updated_at": "2026-12-03T00:00:00Z",
            "unknown_extra": {"nested": True},
        },
        {"id": "t-1", "title": "Duplicate", "state": "todo"},
        {"id": "", "title": "Blank ID", "state": "todo"},
        {"id": "t-2", "title": "   ", "state": "todo"},
        {"id": "t-3", "title": "Bad state", "state": "archived"},
        "not-a-dict",
    ]
    parsed = parse_tasks(raw)
    assert len(parsed) == 1
    assert parsed[0].id == "t-1"
    assert parsed[0].projects == ("a", "b")
    with pytest.raises(TaskboardError, match="JSON list"):
        parse_tasks({"not": "a list"})


def test_command_task_provider_happy_and_error_paths(tmp_path: Path) -> None:
    payload = [
        {
            "id": "t-1",
            "title": "Ship feature",
            "state": "in_progress",
            "projects": ["agentkit-chat"],
        }
    ]
    ok_cmd = [sys.executable, "-c", f"import json; print(json.dumps({payload!r}))"]
    tasks = asyncio.run(CommandTaskProvider(ok_cmd, timeout=5.0).fetch_tasks())
    assert [t.id for t in tasks] == ["t-1"]

    fail_cmd = [
        sys.executable,
        "-c",
        "import sys; print('boom detail', file=sys.stderr); sys.exit(3)",
    ]
    with pytest.raises(TaskboardError, match="code 3: boom detail"):
        asyncio.run(CommandTaskProvider(fail_cmd, timeout=5.0).fetch_tasks())

    bad_json_cmd = [sys.executable, "-c", "print('not json')"]
    with pytest.raises(TaskboardError, match="invalid JSON"):
        asyncio.run(CommandTaskProvider(bad_json_cmd, timeout=5.0).fetch_tasks())

    with pytest.raises(TaskboardError, match="failed to run"):
        asyncio.run(
            CommandTaskProvider(
                [str(tmp_path / "missing-bin")], timeout=5.0
            ).fetch_tasks()
        )


def test_command_task_provider_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "hang.py"
    script.write_text(
        (
            "import os, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
            "time.sleep(60)\n"
        ),
        encoding="utf-8",
    )
    provider = CommandTaskProvider([sys.executable, str(script)], timeout=0.3)
    with pytest.raises(TaskboardError, match="timed out"):
        asyncio.run(provider.fetch_tasks())

    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(child_pid, signal.SIGKILL)
        assert not alive


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("omit", None),
        (None, None),
        (False, None),
        ({"command": ["tb", "list"]}, TaskboardConfig(command=("tb", "list"))),
        (
            {
                "command": ["tb-cli", "--json"],
                "command_name": "tasks_2",
                "timeout": 5.5,
                "page_size": 4,
            },
            TaskboardConfig(
                command=("tb-cli", "--json"),
                command_name="tasks_2",
                timeout=5.5,
                page_size=4,
            ),
        ),
    ],
)
def test_load_config_taskboard(tmp_path: Path, value: object, expected: object) -> None:
    cfg = _base_discord_config(tmp_path)
    if value != "omit":
        cfg["taskboard"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert load_config(path).taskboard == expected


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (True, "must be an object"),
        ("yes", "must be an object"),
        (1, "must be an object"),
        ({}, "command"),
        ({"command": []}, "command"),
        ({"command": "cmd"}, "command"),
        ({"command": ["cmd", ""]}, "command"),
        ({"command": ["cmd"], "extra": 1}, "unknown keys: extra"),
        ({"command": ["cmd"], "command_name": ""}, "config.taskboard.command_name"),
        (
            {"command": ["cmd"], "command_name": "BadName"},
            "config.taskboard.command_name",
        ),
        (
            {"command": ["cmd"], "command_name": "a" * 33},
            "config.taskboard.command_name",
        ),
        ({"command": ["cmd"], "command_name": 123}, "config.taskboard.command_name"),
        ({"command": ["cmd"], "timeout": 0}, "config.taskboard.timeout"),
        ({"command": ["cmd"], "timeout": -2}, "config.taskboard.timeout"),
        ({"command": ["cmd"], "timeout": True}, "config.taskboard.timeout"),
        ({"command": ["cmd"], "timeout": "5"}, "config.taskboard.timeout"),
        ({"command": ["cmd"], "page_size": 0}, "config.taskboard.page_size"),
        ({"command": ["cmd"], "page_size": 9}, "config.taskboard.page_size"),
        ({"command": ["cmd"], "page_size": True}, "config.taskboard.page_size"),
        ({"command": ["cmd"], "page_size": 4.0}, "config.taskboard.page_size"),
    ],
)
def test_load_config_rejects_invalid_taskboard(
    tmp_path: Path, value: object, match: str
) -> None:
    cfg = _base_discord_config(tmp_path, taskboard=value)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises((TypeError, ValueError), match=match):
        load_config(path)
