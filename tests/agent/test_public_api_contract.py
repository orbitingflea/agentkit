from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

import agentkit.agent


def test_public_run_and_ledger_contract(
    tmp_path: Path, make_record: Callable[..., agentkit.agent.CallRecord]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    mounts = agentkit.agent.build_mounts_map([(PurePosixPath("/code"), repo)])
    assert mounts == agentkit.agent.validate_mounts({PurePosixPath("/code"): repo})
    workspace = agentkit.agent.SandboxWorkspace(mounts, cwd=PurePosixPath("/code"))

    secret = "TOPSECRET-987654"
    scrubber = agentkit.agent.SecretScrubber([secret])
    called = 0

    def runner_fn(req: agentkit.agent.OneShotRequest) -> agentkit.agent.RunnerResult:
        nonlocal called
        called += 1
        assert req.workspace == workspace and not req.persist_session
        assert req.resume_id is None
        return agentkit.agent.RunnerResult(
            reply=f"saw {secret}",
            usage=agentkit.agent.TokenUsage(11, 0, 0, 7, 11),
            native_session_id="nat-1",
            transcript=f"trace {secret}".encode(),
            peak_memory_mb=64,
        )

    ledger = tmp_path / "calls.sqlite"
    cfg = agentkit.agent.LaunchConfig(
        runner=agentkit.agent.CustomRunner("demo", runner_fn), model="m-test"
    )
    res = agentkit.agent.run(
        f"ask {secret}",
        config=cfg,
        workspace=workspace,
        source="pub-api",
        tags={"suite": "0c"},
        ledger_path=ledger,
        scrubber=scrubber,
    )
    assert called == 1 and res.ledger_error is None and res.peak_memory_mb == 64
    assert res.record.ok and res.record.workspace_kind == "sandbox"
    assert res.record.tools_kind == "full"
    assert secret not in (res.record.prompt or "")
    assert secret not in (res.record.reply or "")
    assert secret.encode() not in (res.record.transcript or b"")
    assert (
        agentkit.agent.read_call(res.record.call_id, ledger_path=ledger) == res.record
    )

    no_prompt = agentkit.agent.run(
        "ephemeral prompt",
        config=cfg,
        workspace=workspace,
        source="pub-api",
        ledger_path=ledger,
        store_prompt=False,
    )
    assert no_prompt.record.prompt == "ephemeral prompt"
    stored_no_prompt = agentkit.agent.read_call(
        no_prompt.record.call_id, ledger_path=ledger
    )
    assert stored_no_prompt is not None and stored_no_prompt.prompt is None

    old_time = datetime(2025, 1, 1, tzinfo=UTC)
    agentkit.agent.save_call(
        make_record(call_id="old-1", written=old_time, source="other"),
        ledger_path=ledger,
    )
    listed = agentkit.agent.list_calls(ledger_path=ledger, source="pub-api", limit=2)
    assert [r.call_id for r in listed] == [no_prompt.record.call_id, res.record.call_id]
    assert all(
        r.prompt is None and r.reply is None and r.transcript is None for r in listed
    )

    with_payload = agentkit.agent.list_calls(
        ledger_path=ledger,
        source="other",
        since=old_time,
        until=old_time + timedelta(seconds=1),
        include_payload=True,
    )
    assert len(with_payload) == 1 and with_payload[0].prompt == "hello"

    pruned = agentkit.agent.prune_transcripts(
        before=old_time + timedelta(days=1), ledger_path=ledger, vacuum=True
    )
    assert pruned == 1
    pruned_row = agentkit.agent.read_call("old-1", ledger_path=ledger)
    assert pruned_row is not None
    assert (pruned_row.prompt, pruned_row.reply, pruned_row.transcript) == (
        None,
        None,
        None,
    )
    assert pruned_row.usage == agentkit.agent.TokenUsage(10, 20, 30, 40, 50)
    with pytest.raises(agentkit.agent.LedgerError):
        agentkit.agent.read_call("old-1", ledger_path=tmp_path)

    capped_calls = 0

    def never_called(
        _req: agentkit.agent.OneShotRequest,
    ) -> agentkit.agent.RunnerResult:
        nonlocal capped_calls
        capped_calls += 1
        return agentkit.agent.RunnerResult(reply="unexpected")

    capped_cfg = agentkit.agent.LaunchConfig(
        runner=agentkit.agent.CustomRunner("capped", never_called),
        model="m-test",
        max_input_tokens=1,
    )
    blocked = agentkit.agent.run(
        "word " * 40, config=capped_cfg, workspace=workspace, ledger_path=None
    )
    assert capped_calls == 0
    assert not blocked.record.ok and blocked.record.error_kind == "input_too_large"


def test_public_session_and_allowlist_contract(tmp_path: Path) -> None:
    ws = agentkit.agent.HostWorkspace(tmp_path)
    server = agentkit.agent.McpServer(["python3", "-m", "demo"], env={"MODE": "ro"})
    allow = agentkit.agent.AllowlistTools(
        mcp_servers={"demo": server},
        allowed_mcp_tools=("demo/ping",),
        allow_readonly_builtins=False,
    )
    seen: list[agentkit.agent.OneShotRequest] = []
    outcomes = iter(
        [
            agentkit.agent.RunnerResult(reply="one", native_session_id="sess-1"),
            agentkit.agent.RunnerResult(reply="two", native_session_id="sess-1"),
            agentkit.agent.RunnerResult(
                error_kind="session_invalid", error_message="gone"
            ),
        ]
    )

    def runner_fn(req: agentkit.agent.OneShotRequest) -> agentkit.agent.RunnerResult:
        seen.append(req)
        return next(outcomes)

    cfg = agentkit.agent.LaunchConfig(
        runner=agentkit.agent.CustomRunner("sess-runner", runner_fn), model="m"
    )
    session = agentkit.agent.Session(
        cfg,
        ws,
        allow,
        tags={"role": "base", "step": "0"},
        ledger_path=None,
        system_prompt="be concise",
    )
    assert session.session_id is None and session.turns == 0

    r1 = session.turn("first")
    assert r1.record.ok and r1.record.workspace_kind == "host"
    assert r1.record.tools_kind == "allowlist"
    assert session.session_id == "sess-1" and session.turns == 1

    r2 = session.turn("second", tags={"step": "2"})
    assert r2.record.ok and dict(r2.record.tags) == {"role": "base", "step": "2"}
    assert session.session_id == "sess-1" and session.turns == 2

    r3 = session.turn("third")
    assert not r3.record.ok and r3.record.error_kind == "session_invalid"
    assert session.session_id is None and session.turns == 2

    assert [req.persist_session for req in seen] == [True, True, True]
    assert [req.resume_id for req in seen] == [None, "sess-1", "sess-1"]
    assert all(req.system_prompt == "be concise" and req.tools == allow for req in seen)


def test_public_request_mount_and_scrubber_invariants(tmp_path: Path) -> None:
    sandbox = agentkit.agent.SandboxWorkspace({})
    host = agentkit.agent.HostWorkspace(tmp_path)
    claude_cfg = agentkit.agent.LaunchConfig("claude", "m")
    codex_cfg = agentkit.agent.LaunchConfig("codex", "m")
    custom_cfg = agentkit.agent.LaunchConfig(
        agentkit.agent.CustomRunner(
            "c", lambda _req: agentkit.agent.RunnerResult(reply="ok")
        ),
        "m",
    )

    def make_req(
        cfg: agentkit.agent.LaunchConfig,
        ws: agentkit.agent.Workspace,
        tools: agentkit.agent.Tools = agentkit.agent.FULL_TOOLS,
        **kw: Any,
    ) -> agentkit.agent.OneShotRequest:
        return agentkit.agent.OneShotRequest("1", cfg, ws, tools, "hi", 10.0, **kw)

    for cfg, ws, tools, kw in (
        (claude_cfg, sandbox, agentkit.agent.FULL_TOOLS, {"persist_session": True}),
        (claude_cfg, sandbox, agentkit.agent.FULL_TOOLS, {"resume_id": "s-1"}),
        (
            claude_cfg,
            sandbox,
            agentkit.agent.AllowlistTools(
                mcp_servers={"s": agentkit.agent.McpServer(("echo",))}
            ),
            {},
        ),
        (codex_cfg, host, agentkit.agent.FULL_TOOLS, {"system_prompt": "sys"}),
        (claude_cfg, host, agentkit.agent.FULL_TOOLS, {"expire_idle": True}),
    ):
        with pytest.raises(agentkit.agent.ConfigError):
            make_req(cfg, ws, tools, **kw)

    assert (
        make_req(claude_cfg, sandbox, agentkit.agent.AllowlistTools()).tools
        == agentkit.agent.AllowlistTools()
    )
    assert make_req(claude_cfg, host, system_prompt="sys").system_prompt == "sys"
    assert make_req(custom_cfg, host, system_prompt="sys").system_prompt == "sys"

    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.validate_mounts({PurePosixPath("/usr"): tmp_path})
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.validate_mounts(
            {PurePosixPath("/a"): tmp_path, PurePosixPath("/a/b"): tmp_path}
        )
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.build_mounts_map(
            [(PurePosixPath("/a"), tmp_path), (PurePosixPath("/a"), tmp_path)]
        )

    scrubber = agentkit.agent.SecretScrubber(["short", 'tok"en-12345'])
    assert scrubber.scrub_text("short") == "short"
    assert 'tok"en-12345' not in scrubber.scrub_text('val tok"en-12345')
    assert r"tok\"en-12345" not in scrubber.scrub_text(r'{"k":"tok\"en-12345"}')
    assert b'tok"en-12345' not in scrubber.scrub_bytes(b'bin tok"en-12345')
    with pytest.raises(TypeError):
        scrubber.add("bare-secret-string")
    assert agentkit.agent.auth_file_secrets(b'{"k":"' + b"x" * 20 + b'"}') == ["x" * 20]
