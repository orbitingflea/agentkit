from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit.task import TaskStore
from agentkit.task._cli import main
from agentkit.task._mcp import serve_state_mcp

_SRC = Path(__file__).resolve().parents[2] / "src"


def _run_raw(root: Path, data: bytes) -> list[Any]:
    out = io.BytesIO()
    serve_state_mcp(root, stdin=io.BytesIO(data), stdout=out)
    raw = out.getvalue()
    assert raw == b"" or raw.endswith(b"\n")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def _rpc(root: Path, *messages: Any) -> list[Any]:
    lines = [json.dumps(m).encode("utf-8") + b"\n" for m in messages]
    return _run_raw(root, b"".join(lines))


def _req(method: str, req_id: Any = 1, **extra: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, **extra}


def _call(root: Path, name: Any, arguments: Any = None) -> Any:
    params: dict[str, Any] = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    (reply,) = _rpc(root, _req("tools/call", params=params))
    return reply


def _tool_ok(root: Path, name: str, arguments: dict[str, Any]) -> Any:
    result = _call(root, name, arguments)["result"]
    assert result["isError"] is False
    return json.loads(result["content"][0]["text"])


def _tool_err(root: Path, name: str, arguments: dict[str, Any]) -> str:
    result = _call(root, name, arguments)["result"]
    assert result["isError"] is True
    return result["content"][0]["text"]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    store = TaskStore(tmp_path)
    store.create(title="First", overview="One.", status="starting")
    store.create(title="Second", overview="Two.", state="done", projects=["core"])
    return tmp_path


def test_initialize_negotiates_protocol_version(root: Path) -> None:
    (r1,) = _rpc(
        root,
        _req("initialize", 1, params={"protocolVersion": "2024-11-05"}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    (r2,) = _rpc(root, _req("initialize", 2, params={"protocolVersion": "1999-01-01"}))
    (r3,) = _rpc(root, _req("initialize", 3))
    assert [r["result"]["protocolVersion"] for r in (r1, r2, r3)] == [
        "2024-11-05",
        "2025-06-18",
        "2025-06-18",
    ]
    info = r1["result"]
    assert info["capabilities"] == {"tools": {}}
    assert info["serverInfo"]["name"] == "agentkit-task-state"
    assert isinstance(info["serverInfo"]["version"], str)

    # A second initialize in the same session is rejected as Invalid Request.
    dup = _rpc(
        root,
        _req("initialize", 1, params={"protocolVersion": "2025-06-18"}),
        _req("initialize", 2, params={"protocolVersion": "2024-11-05"}),
        [_req("ping", 3)],
    )
    assert dup[0]["result"]["protocolVersion"] == "2025-06-18"
    assert dup[1]["error"]["code"] == -32600
    assert dup[2]["error"]["code"] == -32600


def test_ping_and_params_validation(root: Path) -> None:
    replies = _rpc(
        root,
        _req("ping", 1),
        _req("ping", 2, params=None),
        _req("tools/list", 3, params=[]),
        _req("tools/call", 4),
        _req("resources/list", 5),
    )
    assert replies[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert [r["error"]["code"] for r in replies[1:]] == [
        -32602,
        -32602,
        -32602,
        -32601,
    ]


def test_tools_list_exposes_only_scoped_tools(root: Path) -> None:
    (reply,) = _rpc(root, _req("tools/list"))
    tools = {t["name"]: t for t in reply["result"]["tools"]}
    assert sorted(tools) == ["list_tasks", "show_task", "update_task_state"]
    for tool in tools.values():
        assert tool["inputSchema"]["additionalProperties"] is False
    update = tools["update_task_state"]["inputSchema"]
    assert update["required"] == ["task_id", "expected_revision"]
    assert sorted(update["properties"]) == [
        "ask",
        "clear_status",
        "expected_revision",
        "state",
        "status",
        "task_id",
    ]


def test_list_and_show_tasks(root: Path) -> None:
    assert [t["id"] for t in _tool_ok(root, "list_tasks", {})] == ["t-1"]
    both = _tool_ok(root, "list_tasks", {"include_done": True})
    assert sorted(t["id"] for t in both) == ["t-1", "t-2"]
    assert [t["id"] for t in _tool_ok(root, "list_tasks", {"state": "done"})] == ["t-2"]
    core = _tool_ok(root, "list_tasks", {"include_done": True, "project": "core"})
    assert [t["id"] for t in core] == ["t-2"]
    assert _tool_ok(root, "list_tasks", {"thread_key": "x"}) == []
    shown = _tool_ok(root, "show_task", {"task_id": "t-1"})
    assert shown == TaskStore(root).get("t-1").to_dict()


def test_list_tasks_omits_body_while_show_and_to_dict_keep_it(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    body = "x" * 2_000
    t1 = store.create(
        title="Open",
        overview="Open overview.",
        state="in_progress",
        status="running",
        thread_key="th-1",
        projects=["core"],
        body=body,
    )
    t2 = store.create(
        title="Closed",
        overview="Closed overview.",
        state="done",
        thread_key="th-1",
        body="done body",
    )
    assert t1.to_dict()["body"] == body
    assert t2.to_dict()["body"] == "done body"

    listed = _tool_ok(tmp_path, "list_tasks", {"include_done": True})
    by_id = {item["id"]: item for item in listed}
    assert set(by_id) == {"t-1", "t-2"}
    for task in (t1, t2):
        expected = task.to_dict()
        del expected["body"]
        assert "body" not in by_id[task.id]
        assert by_id[task.id] == expected

    (open_item,) = _tool_ok(tmp_path, "list_tasks", {"thread_key": "th-1"})
    assert "body" not in open_item
    assert open_item["id"] == "t-1"
    assert _tool_ok(tmp_path, "show_task", {"task_id": "t-1"}) == t1.to_dict()


def test_update_task_state_round_trip(root: Path) -> None:
    event = _tool_ok(
        root,
        "update_task_state",
        {"task_id": "t-1", "expected_revision": 1, "state": "blocked", "ask": "Go?"},
    )
    assert set(event) == {"task_id", "old", "new", "notify"}
    assert event["notify"] is True
    assert event["new"]["state"] == "blocked"
    assert event["new"]["ask"] == "Go?"
    assert event["new"]["revision"] == 2
    event = _tool_ok(
        root,
        "update_task_state",
        {"task_id": "t-1", "expected_revision": 2, "state": "todo"},
    )
    assert event["new"]["ask"] is None
    assert event["new"]["revision"] == 3
    event = _tool_ok(
        root,
        "update_task_state",
        {
            "task_id": "t-1",
            "expected_revision": 3,
            "status": "x",
            "clear_status": False,
        },
    )
    assert event["new"]["status"] == "x"
    assert event["new"]["revision"] == 4
    event = _tool_ok(
        root,
        "update_task_state",
        {"task_id": "t-1", "expected_revision": 4, "clear_status": True},
    )
    assert event["new"]["status"] is None
    assert event["new"]["revision"] == 5
    assert TaskStore(root).get("t-1").status is None


@pytest.mark.parametrize(
    ("name", "arguments", "fragment"),
    [
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "title": "x"},
            "title",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "body": "x", "projects": []},
            "body",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "ask": None},
            "ask",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "clear_status": "true"},
            "boolean",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "clear_status": False},
            "requires",
        ),
        ("update_task_state", {"task_id": "t-1", "expected_revision": 1}, "requires"),
        ("update_task_state", {"task_id": "t-1", "state": "done"}, "expected_revision"),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": True, "state": "done"},
            "integer",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": "1", "state": "done"},
            "integer",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": -1, "state": "done"},
            "non-negative integer",
        ),
        (
            "update_task_state",
            {
                "task_id": "t-1",
                "expected_revision": 1,
                "expected_updated_at": "2026-01-01T00:00:00Z",
                "state": "done",
            },
            "expected_updated_at",
        ),
        (
            "update_task_state",
            {
                "task_id": "t-1",
                "expected_revision": 1,
                "expected_thread_key": "th-1",
                "state": "done",
            },
            "expected_thread_key",
        ),
        ("update_task_state", {"expected_revision": 1, "state": "done"}, "task_id"),
        (
            "update_task_state",
            {
                "task_id": "t-1",
                "expected_revision": 1,
                "status": "x",
                "clear_status": True,
            },
            "clear_status",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "state": "blocked"},
            "ask",
        ),
        (
            "update_task_state",
            {"task_id": "t-1", "expected_revision": 1, "ask": "Go?"},
            "ask",
        ),
        (
            "update_task_state",
            {"task_id": "t-9", "expected_revision": 1, "state": "done"},
            "not found",
        ),
        ("list_tasks", {"include_done": 1}, "boolean"),
        ("list_tasks", {"state": None}, "state"),
        ("list_tasks", {"state": "nope"}, "invalid state"),
        ("show_task", {}, "task_id"),
        ("show_task", {"task_id": 1}, "string"),
        ("show_task", {"task_id": "t-9"}, "not found"),
    ],
)
def test_tool_errors_are_reported_in_results(
    root: Path, name: str, arguments: dict[str, Any], fragment: str
) -> None:
    before = TaskStore(root).get("t-1")
    assert fragment in _tool_err(root, name, arguments)
    assert TaskStore(root).get("t-1") == before


@pytest.mark.parametrize("name", ["create_task", "delete_task", "update_task", 7])
def test_unknown_tools_are_invalid_params(root: Path, name: Any) -> None:
    assert _call(root, name, {})["error"]["code"] == -32602


def _null_arguments(root: Path) -> Any:
    params = {"name": "show_task", "arguments": None}
    (reply,) = _rpc(root, _req("tools/call", params=params))
    return reply


def test_tools_call_envelope(root: Path) -> None:
    assert _null_arguments(root)["error"]["code"] == -32602
    assert _call(root, "show_task", ["t-1"])["error"]["code"] == -32602
    assert _call(root, "list_tasks")["result"]["isError"] is False


def test_framing_and_invalid_requests(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"\n".join(
        [
            b"   ",
            b"{not json",
            b'{"jsonrpc":"2.0","id":1,"method":"ping"}\xff',
            b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}',
            b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":Infinity}}',
            b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":-Infinity}}',
            b"[]",
            b'{"id":2,"method":"ping"}',
            b'{"jsonrpc":"2.0","id":true,"method":"ping"}',
            b'{"jsonrpc":"2.0","id":null,"method":"ping"}',
            b'{"jsonrpc":"2.0","id":"a","method":3}',
            b"5",
            b'{"jsonrpc":"2.0","method":"ping"}',
            b"",
        ]
    )
    replies = _run_raw(root, data)
    assert [(r["id"], r["error"]["code"]) for r in replies] == [
        (None, -32700),
        (None, -32700),
        (None, -32700),
        (None, -32700),
        (None, -32700),
        (None, -32600),
        (2, -32600),
        (None, -32600),
        (None, -32600),
        ("a", -32600),
        (None, -32600),
    ]

    def _raise_recursion(*_args: Any, **_kwargs: Any) -> Any:
        raise RecursionError("deeply nested")

    out = io.BytesIO()
    monkeypatch.setattr("agentkit.task._mcp.json.loads", _raise_recursion)
    serve_state_mcp(root, stdin=io.BytesIO(b"{}\n"), stdout=out)
    monkeypatch.undo()
    (rec_reply,) = [
        json.loads(line) for line in out.getvalue().decode("utf-8").splitlines()
    ]
    assert (rec_reply["id"], rec_reply["error"]["code"]) == (None, -32700)
    before = TaskStore(root).get("t-1")
    note_call = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": "update_task_state",
            "arguments": {"task_id": "t-1", "expected_revision": 1, "state": "done"},
        },
    }
    assert _rpc(root, note_call) == []
    assert TaskStore(root).get("t-1") == before


def test_batches(root: Path) -> None:
    # Batches are rejected before initialize and on 2025-06-18.
    (pre_init,) = _rpc(root, [_req("ping", 1)])
    assert pre_init["error"]["code"] == -32600

    init_new, rejected_batch = _rpc(
        root,
        _req("initialize", 0, params={"protocolVersion": "2025-06-18"}),
        [_req("ping", 1)],
    )
    assert init_new["result"]["protocolVersion"] == "2025-06-18"
    assert rejected_batch["error"]["code"] == -32600

    # Negotiating 2025-03-26 enables batches, while batched initialize is rejected.
    init_ok, batch = _rpc(
        root,
        _req("initialize", 0, params={"protocolVersion": "2025-03-26"}),
        [
            _req("ping", 1),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            7,
            _req("nope", "x"),
            _req("initialize", 2, params={"protocolVersion": "2024-11-05"}),
        ],
    )
    assert init_ok["result"]["protocolVersion"] == "2025-03-26"
    assert batch[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert batch[1]["error"]["code"] == -32600
    assert batch[2]["id"] == "x" and batch[2]["error"]["code"] == -32601
    assert batch[3]["id"] == 2 and batch[3]["error"]["code"] == -32600

    note = {"jsonrpc": "2.0", "method": "ping"}
    replies = _rpc(
        root,
        _req("initialize", 0, params={"protocolVersion": "2024-11-05"}),
        [note, note],
    )
    assert len(replies) == 1


def test_unicode_and_surrogate_output(root: Path) -> None:
    (reply,) = _run_raw(root, b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}\n')
    assert reply["id"] == "\ud800"
    event = _tool_ok(
        root,
        "update_task_state",
        {"task_id": "t-1", "expected_revision": 1, "status": "进行中"},
    )
    assert event["new"]["status"] == "进行中"


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_SRC), env.get("PYTHONPATH")])
    )
    return env


@pytest.mark.parametrize("before", [True, False])
def test_cli_state_mcp_end_to_end(root: Path, before: bool) -> None:
    root_args = ["--root", str(root)]
    args = [*root_args, "state-mcp"] if before else ["state-mcp", *root_args]
    request = _req(
        "tools/call",
        params={
            "name": "update_task_state",
            "arguments": {
                "task_id": "t-1",
                "expected_revision": 1,
                "status": "进行中",
            },
        },
    )
    env = _cli_env()
    env["PYTHONIOENCODING"] = "ascii"
    proc = subprocess.run(
        [sys.executable, "-m", "agentkit.task", *args],
        input=json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n",
        capture_output=True,
        env=env,
        timeout=30,
        check=True,
    )
    (reply,) = [json.loads(line) for line in proc.stdout.decode("utf-8").splitlines()]
    assert (
        json.loads(reply["result"]["content"][0]["text"])["new"]["status"] == "进行中"
    )


def test_cli_state_mcp_ctrl_c_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def fake_serve(path: Path) -> None:
        seen.append(path)
        raise KeyboardInterrupt

    monkeypatch.setattr("agentkit.task._cli.serve_state_mcp", fake_serve)
    assert main(["state-mcp", "--root", str(tmp_path)]) == 0
    assert seen == [tmp_path]


def test_mcp_update_task_state_cas_revision(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    t1 = store.create(title="Scoped", overview="O.", thread_key="th-1")
    (tmp_path / "t-2.md").write_text(
        "---\nid: t-2\ntitle: Legacy\nstate: todo\n"
        "created_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        encoding="utf-8",
    )

    ev = _tool_ok(
        tmp_path,
        "update_task_state",
        {
            "task_id": t1.id,
            "expected_revision": t1.revision,
            "status": "step 1",
        },
    )
    assert ev["new"]["status"] == "step 1"
    assert ev["new"]["revision"] == 2

    err_rev = _tool_err(
        tmp_path,
        "update_task_state",
        {
            "task_id": t1.id,
            "expected_revision": 1,
            "status": "stale",
        },
    )
    assert "1" in err_rev and "2" in err_rev
    assert store.get(t1.id).status == "step 1"

    # Legacy card without revision starts at 0 and upgrades cleanly.
    ev_legacy = _tool_ok(
        tmp_path,
        "update_task_state",
        {"task_id": "t-2", "expected_revision": 0, "status": "migrated"},
    )
    assert ev_legacy["new"]["revision"] == 1
    assert store.get("t-2").revision == 1
