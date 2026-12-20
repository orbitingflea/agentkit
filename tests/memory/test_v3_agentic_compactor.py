"""End-to-end tests for the agentic MCP Compactor across stdio JSON-RPC and all 3 providers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import agentkit.agent as agent_mod
from agentkit.agent import AllowlistTools, McpServer
from agentkit.agent._allowlist import write_allowlist_files
from agentkit.agent._argv import host_argv
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    init_v3_pool,
    lint_store,
    load_routing,
    mint_repo_source,
    run_compactor,
)
from agentkit.memory._builtin_runner import _BuiltinPassRunner
from agentkit.memory._compactor_mcp import (
    COMPACTOR_MCP_SERVER_NAME,
    COMPACTOR_TOOL_NAMES,
    compactor_mcp_server,
)
from agentkit.memory._compactor_tool_state import (
    CompactorToolContext,
    verify_requested_sources,
)
from tests.memory._compactor_mcp_client import CompactorMcpClient, mcp_test_env


def _rpc_exchange(
    cmd: tuple[str, ...], messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    payload = "".join(json.dumps(m) + "\n" for m in messages).encode("utf-8")
    proc = subprocess.run(
        list(cmd),
        input=payload,
        capture_output=True,
        timeout=20,
        check=True,
        env=mcp_test_env(),
    )
    return [
        json.loads(line)
        for line in proc.stdout.decode("utf-8").splitlines()
        if line.strip()
    ]


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path | None,
    local: Path | None = None,
    runner: str = "fake",
    repo_root: Path | None = None,
) -> HostConfig:
    seat = SeatProfile(name="compactor", runner=runner, model="m", effort="high")
    ext = SeatProfile(name="extractor", runner=runner, model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(repo_root=repo_root),
        ),
        extractor=ExtractorConfig(profile=ext),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat, min_gap_minutes=0.0),
        custom_runners=MappingProxyType({}),
    )


def test_compactor_mcp_stdio_server_enforces_h5_and_h7_end_to_end(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    repo = tmp_path / "repo"
    repo.mkdir()
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-10")
    init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-10")

    (repo / "old.txt").write_text("Old setting: timeout=10\n", encoding="utf-8")
    (repo / "new.txt").write_text("New setting: timeout=30\n", encoding="utf-8")
    src_old = mint_repo_source("old.txt", 1, 1, "Old setting: timeout=10")
    src_new = mint_repo_source("new.txt", 1, 1, "New setting: timeout=30")

    id_old, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="timeout",
        summary="Timeout 10s",
        sources=(src_old,),
        body="Use timeout 10s.",
        auto_commit=False,
    )
    id_new, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="timeout",
        summary="Timeout 30s",
        sources=(src_new,),
        body="Use timeout 30s.",
        revises=(id_old,),
        auto_commit=False,
    )
    id_local, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="secret-local",
        summary="Local only fact",
        sources=(src_old,),
        body="Host-only detail.",
        auto_commit=False,
    )

    receipt_log = tmp_path / "receipts.jsonl"
    telemetry_log = tmp_path / "telemetry.jsonl"
    ctx_path = tmp_path / "context.json"
    CompactorToolContext(
        pool="synced",
        pool_root=str(synced),
        synced_root=None,
        state_dir=str(state),
        host_tag="a1",
        transcript_roots=[],
        repo_root=str(repo),
        receipt_log=str(receipt_log),
        telemetry_log=str(telemetry_log),
        drawer_soft_min=10,
        drawer_soft_max=100,
        now_epoch=1_700_000_000.0,
        commit_message="test",
    ).write_private(ctx_path)

    replies = _rpc_exchange(
        compactor_mcp_server(ctx_path).command,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_channels", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "read_channel", "arguments": {"slug": "__buffer__"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "read_item", "arguments": {"id": id_local}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "apply_operations",
                    "arguments": {
                        "operations": [
                            {
                                "op": "resolve_conflict",
                                "id_a": id_old,
                                "id_b": id_new,
                                "action": "keep_b",
                            }
                        ]
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "verify_source",
                    "arguments": {"ids": [id_old, id_new]},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "apply_operations",
                    "arguments": {
                        "operations": [
                            {
                                "op": "resolve_conflict",
                                "id_a": id_old,
                                "id_b": id_new,
                                "action": "keep_b",
                            },
                            {"op": "file", "id": id_new, "channels": ["global"]},
                        ],
                        "notes": "Verified and resolved via MCP.",
                    },
                },
            },
        ],
    )
    by_id = {r["id"]: r for r in replies}
    assert by_id[1]["result"]["serverInfo"]["name"] == "agentkit-memory-compactor"
    listed = [t["name"] for t in by_id[2]["result"]["tools"]]
    assert tuple(listed) == COMPACTOR_TOOL_NAMES

    ch_data = json.loads(by_id[3]["result"]["content"][0]["text"])
    assert ch_data["pool"] == "synced" and ch_data["buffer_count"] == 2

    buf_data = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert {it["id"] for it in buf_data["items"]} == {id_old, id_new}

    assert by_id[5]["result"]["isError"] is True
    assert "H5" in by_id[5]["result"]["content"][0]["text"]

    assert by_id[6]["result"]["isError"] is True
    assert "H7 conflict gate blocked" in by_id[6]["result"]["content"][0]["text"]

    assert by_id[7]["result"]["isError"] is False
    v_text = by_id[7]["result"]["content"][0]["text"]
    assert "timeout=10" in v_text and "timeout=30" in v_text
    assert receipt_log.exists()

    assert by_id[8]["result"]["isError"] is False
    assert load_routing(synced, None, state_dir=state).conflicts == ()
    assert not (synced / "v3" / "items" / f"{id_old}.md").exists()
    assert lint_store(synced, None, state_dir=state).ok


@pytest.mark.parametrize("runner_name", ["agy", "claude", "codex"])
def test_builtin_runner_wires_compactor_mcp_allowlist_across_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner_name: str
) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_run(prompt: str, **kwargs: Any) -> Any:
        captured.append({"prompt": prompt, **kwargs})
        from types import SimpleNamespace

        tools_arg = kwargs["tools"]
        srv = tools_arg.mcp_servers[COMPACTOR_MCP_SERVER_NAME]
        _rpc_exchange(
            srv.command,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "apply_operations",
                        "arguments": {"operations": []},
                    },
                },
            ],
        )
        return SimpleNamespace(
            ledger_error=None,
            record=SimpleNamespace(
                ok=True, reply="Done.", error_kind=None, error_message=""
            ),
        )

    monkeypatch.setattr(agent_mod, "run", _fake_run)
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    append_item(
        synced,
        Pool.SYNCED,
        state_dir=tmp_path / "state",
        host_tag="a1",
        keywords="k1",
        summary="Fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body.",
        auto_commit=False,
    )
    cfg = _make_cfg(tmp_path, synced=synced, runner=runner_name)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=tmp_path / "state",
        mode="flush",
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status in {"applied", "noop"}
    assert len(captured) == 1
    tools = captured[0]["tools"]
    assert isinstance(tools, AllowlistTools)
    assert tools.allow_readonly_builtins is False
    assert tuple(tools.allowed_mcp_tools) == tuple(
        f"{COMPACTOR_MCP_SERVER_NAME}/{name}" for name in COMPACTOR_TOOL_NAMES
    )
    assert COMPACTOR_MCP_SERVER_NAME in tools.mcp_servers
    server = tools.mcp_servers[COMPACTOR_MCP_SERVER_NAME]
    assert isinstance(server, McpServer)
    assert server.env == {}

    allow_dir = tmp_path / f"allow-{runner_name}"
    allow_dir.mkdir()
    write_allowlist_files(
        runner_name, tools, allow_dir, host_home=tmp_path, create_cli_state=False
    )
    argv = host_argv(
        runner_name,
        runner_name,
        "m",
        "high",
        cwd=tmp_path,
        writable=False,
        tools=tools,
        allowlist_dir=allow_dir,
    )
    if runner_name == "claude":
        assert "--restricted" in argv
        assert "--tools" in argv and argv[argv.index("--tools") + 1] == ""
        assert any(a.startswith("--allowedTools=mcp__memory__") for a in argv)
        mcp_json = json.loads((allow_dir / "mcp.json").read_text(encoding="utf-8"))
        assert COMPACTOR_MCP_SERVER_NAME in mcp_json["mcpServers"]
    elif runner_name == "codex":
        assert "--sandbox" in argv and argv[argv.index("--sandbox") + 1] == "read-only"
        assert "shell_tool" in argv
        assert any("mcp_servers.memory.enabled=true" in a for a in argv)
        assert any(
            'mcp_servers.memory.tools.apply_operations.approval_mode="approve"' in a
            for a in argv
        )
    else:
        settings = json.loads((allow_dir / "settings.json").read_text(encoding="utf-8"))
        assert "read_file(*)" in settings["permissions"]["deny"]
        assert "write_file(*)" in settings["permissions"]["deny"]
        assert "command(*)" in settings["permissions"]["deny"]
        assert "mcp(memory/verify_source)" in settings["permissions"]["allow"]
        assert "mcp(memory/apply_operations)" in settings["permissions"]["allow"]
        mcp_cfg = json.loads(
            (allow_dir / ".gemini" / "config" / "mcp_config.json").read_text(
                encoding="utf-8"
            )
        )
        assert mcp_cfg["mcpServers"]["memory"]["enabledTools"] == list(
            COMPACTOR_TOOL_NAMES
        )


def test_builtin_runner_keeps_toolless_extractor_requests_without_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[Any] = []

    def _fake_run(prompt: str, **kwargs: Any) -> Any:
        captured.append(kwargs["tools"])
        from types import SimpleNamespace

        return SimpleNamespace(
            ledger_error=None,
            record=SimpleNamespace(
                ok=True, reply="[]", error_kind=None, error_message=""
            ),
        )

    monkeypatch.setattr(agent_mod, "run", _fake_run)
    runner = _BuiltinPassRunner(reason="extractor")
    req = OrganizerRequest(
        seat=SeatProfile(name="ext", runner="claude", model="m", effort="low"),
        stage_dir=tmp_path,
        prompt="extract",
        timeout_seconds=60.0,
    )
    res = runner(req)
    assert res.error_kind is None
    assert len(captured) == 1
    assert captured[0] == AllowlistTools(allow_readonly_builtins=False)


def test_builtin_runner_executes_real_mcp_subprocess_via_fake_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-10")
    iid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="mcp-live",
        summary="Real subprocess MCP card",
        sources=("repo:x.md#L1#sha:0123456789ab",),
        body="Filed through real MCP stdio server.",
        auto_commit=False,
    )

    def _fake_agent_run(prompt: str, **kwargs: Any) -> Any:
        tools: AllowlistTools = kwargs["tools"]
        srv = tools.mcp_servers[COMPACTOR_MCP_SERVER_NAME]
        replies = _rpc_exchange(
            tuple(srv.command),
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "apply_operations",
                        "arguments": {
                            "operations": [
                                {"op": "file", "id": iid, "channels": ["global"]}
                            ],
                            "notes": "Filed via stdio MCP.",
                        },
                    },
                },
            ],
        )
        assert not replies[1]["result"]["isError"]
        from types import SimpleNamespace

        return SimpleNamespace(
            ledger_error=None,
            record=SimpleNamespace(
                ok=True, reply="Filed.", error_kind=None, error_message=""
            ),
        )

    monkeypatch.setattr(agent_mod, "run", _fake_agent_run)
    cfg = _make_cfg(tmp_path, synced=synced, runner="agy")
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=state,
        mode="flush",
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "applied"
    assert iid in out.filed_ids
    assert out.notes == ("Filed via stdio MCP.",)
    assert (
        iid
        in load_routing(synced, None, state_dir=state).channels["global"].synced_members
    )


def test_read_channel_pagination_and_multi_batch_apply_in_one_wake(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-10")
    ids: list[str] = []
    for idx in range(3):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords=f"k{idx}",
            summary=f"Card {idx}",
            sources=(f"repo:f{idx}.md#L1#sha:{idx:012d}",),
            body=f"Body {idx}.",
            auto_commit=False,
        )
        ids.append(iid)
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha", "Alpha.", "matched", "2026-12-10", ids, pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    cfg = _make_cfg(tmp_path, synced=synced)

    def _paginated_agent(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            p1 = mcp.call("read_channel", {"slug": "alpha", "limit": 2})
            assert not p1.is_error and p1.data is not None
            assert p1.data["returned_count"] == 2 and p1.data["has_more"] is True
            p2 = mcp.call(
                "read_channel",
                {
                    "slug": "alpha",
                    "cursor_item_id": p1.data["next_cursor"],
                    "limit": 2,
                },
            )
            assert not p2.is_error and p2.data is not None
            assert p2.data["returned_count"] == 1 and p2.data["has_more"] is False
            r1 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "update_item", "id": ids[0], "body": "Refined body 0."}
                    ]
                },
            )
            r2 = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "update_item", "id": ids[2], "body": "Refined body 2."}
                    ]
                },
            )
            assert not r1.is_error and not r2.is_error
        return OrganizerResult(reply="Updated cards across two batches.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=state,
        mode="patrol",
        channel="alpha",
        runner_override={"fake": _paginated_agent},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "applied"
    assert lint_store(synced, None, state_dir=state).ok


def test_verified_excerpts_are_never_truncated_after_receipting(
    tmp_path: Path,
) -> None:
    synced, state, repo = tmp_path / "synced", tmp_path / "state", tmp_path / "repo"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-15")
    repo.mkdir()
    ids: list[str] = []
    for tag, word in (("A", "alpha"), ("B", "beta")):
        txt = f"PARTNER_{tag}_START " + (f"{word} " * 300) + f"PARTNER_{tag}_END\n"
        (repo / f"{tag}.txt").write_text(txt, encoding="utf-8")
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords=tag,
            summary=tag,
            sources=(mint_repo_source(f"{tag}.txt", 1, 1, txt),),
            body=f"Body {tag}.",
            auto_commit=False,
        )
        ids.append(iid)
    excerpts, unv = verify_requested_sources(
        ids,
        pool=Pool.SYNCED,
        synced=synced,
        local=None,
        transcript_roots=(),
        repo_root=repo,
        receipt_log=tmp_path / "r.jsonl",
        state_dir=state,
    )
    assert unv == 0
    for marker in (
        "PARTNER_A_START",
        "PARTNER_A_END",
        "PARTNER_B_START",
        "PARTNER_B_END",
    ):
        assert marker in excerpts
