from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    AllowlistTools,
    HostWorkspace,
    LaunchConfig,
    SandboxWorkspace,
    Session,
    run,
)

_ROUTING_HOOK = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
root = Path(os.environ["MOCK_HOOK_STATE"])
root.mkdir(parents=True, exist_ok=True)
with (root / "events.jsonl").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")

if cmd == "prepare":
    resp = {
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": 1,
        "host_config_dir": str(root / "cfg" / req["session_id"]),
        "mounts": [],
        "env": {"MOCK_ROUTED_PROVIDER": "default"},
        "extra_args": [],
    }
    raw_provider = os.environ.get("MOCK_RETURN_PROVIDER_JSON")
    if raw_provider is not None:
        resp["provider"] = json.loads(raw_provider)
    elif os.environ.get("MOCK_ROUTE_TO_AGY") == "1" and "agy" in req.get(
        "alternate_providers", []
    ):
        resp["provider"] = "agy"
        resp["env"] = {
            "MOCK_ROUTED_PROVIDER": "agy",
            "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        }
        if req.get("mode") == "sandbox" and req.get("target_home"):
            cdir = root / "containers" / req["session_id"] / ".gemini"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "cred.txt").write_text("agy-sandbox-token", encoding="utf-8")
            resp["mounts"] = [
                {
                    "src": str(cdir),
                    "dst": str(Path(req["target_home"]) / ".gemini"),
                    "rw": True,
                }
            ]
        elif os.environ.get("MOCK_HOST_GEMINI_MOUNT") == "1":
            cdir = root / "containers" / req["session_id"] / ".gemini"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "cred.txt").write_text("agy-host-bwrap-token", encoding="utf-8")
            resp["mounts"] = [
                {
                    "src": str(cdir),
                    "dst": str(Path(os.environ["HOME"]) / ".gemini"),
                    "rw": True,
                }
            ]
    sys.stdout.write(json.dumps(resp))
elif cmd == "release":
    sys.stdout.write(json.dumps({"ok": True}))
"""

_INSPECT_CLI = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

runner = Path(sys.argv[0]).name
prompt = sys.stdin.read()
if "QUOTA" in prompt:
    sys.stderr.write("quota exceeded\\n")
    sys.exit(1)
gemini_cred = Path(os.environ.get("HOME", "")) / ".gemini" / "cred.txt"
claude_cred = Path(os.environ.get("HOME", "")) / ".claude" / ".credentials.json"
info = {
    "runner": runner,
    "argv": sys.argv[1:],
    "auto_update": os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE"),
    "claude_reminder": os.environ.get("CLAUDE_CODE_SILENT_TURN_REMINDER"),
    "claude_bwrap": os.environ.get("CLAUDE_CODE_BUBBLEWRAP"),
    "routed_env": os.environ.get("MOCK_ROUTED_PROVIDER"),
    "agy_file_tok": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE"),
    "gemini_cred": gemini_cred.read_text("utf-8") if gemini_cred.is_file() else None,
    "claude_cred_present": claude_cred.is_file(),
}
if runner == "claude":
    print(json.dumps({
        "type": "result", "subtype": "success", "is_error": False,
        "result": json.dumps(info), "session_id": "claude-sid-1", "num_turns": 1,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 0, "output_tokens": 4},
    }))
elif runner == "agy":
    fmt = sys.argv[sys.argv.index("--output-format") + 1] if "--output-format" in sys.argv else "json"
    usage = {"input_tokens": 12, "cache_read_tokens": 8, "output_tokens": 6}
    if fmt == "json":
        print(json.dumps({"conversation_id": "agy-cid-1", "status": "SUCCESS", "response": json.dumps(info), "usage": usage}))
    else:
        print(json.dumps({"event": "step_update", "step_update": {"step_index": 0, "step_type": "agent_response", "state": "DONE", "usage": usage}}))
        print(json.dumps({"event": "result", "result": {"conversation_id": "agy-cid-1", "status": "SUCCESS", "response": json.dumps(info)}}))
else:
    print(json.dumps({"type": "thread.started", "thread_id": "019d0000-0000-7000-8000-000000000001"}))
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(info)}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1}}))
"""


def _read_events(state: Path) -> list[dict[str, Any]]:
    log = state / "events.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text("utf-8").splitlines()]


def _setup_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    *,
    include_agy: bool = True,
    route_to_agy: bool = False,
) -> tuple[Path, Path, Path]:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    bin_dir = tmp_path / "bin"
    write_exe(bin_dir / "claude", _INSPECT_CLI)
    write_exe(bin_dir / "codex", _INSPECT_CLI)
    if include_agy:
        write_exe(bin_dir / "agy", _INSPECT_CLI)
    hook = write_exe(tmp_path / "hook.py", _ROUTING_HOOK)
    base_path = os.environ.get("PATH", "")
    if not include_agy:
        base_path = os.pathsep.join(
            entry
            for entry in base_path.split(os.pathsep)
            if entry and not (Path(entry) / "agy").exists()
        )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{base_path}")
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))
    if route_to_agy:
        monkeypatch.setenv("MOCK_ROUTE_TO_AGY", "1")
    else:
        monkeypatch.delenv("MOCK_ROUTE_TO_AGY", raising=False)
    monkeypatch.delenv("MOCK_RETURN_PROVIDER_JSON", raising=False)
    monkeypatch.delenv("MOCK_HOST_GEMINI_MOUNT", raising=False)
    return work, state, bin_dir


@pytest.mark.parametrize(
    ("model", "effort", "lane"),
    [
        ("claude-opus-5-5", "low", None),
        ("claude-opus-5-5", "medium", "call"),
        ("claude-opus-5-5", "high", "short"),
        ("claude-sonnet-5-5", "low", "short"),
        ("claude-sonnet-5-5", "medium", None),
        ("claude-sonnet-5-5", "high", "call"),
        ("Claude-Opus-5-5", "HIGH", "short"),
    ],
)
def test_eligible_stateless_claude_calls_route_to_agy_on_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    model: str,
    effort: str,
    lane: Any,
) -> None:
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=True)
    cfg = LaunchConfig(runner="claude", model=model, effort=effort, lane=lane)
    res = run("hello", config=cfg, workspace=HostWorkspace(work), ledger_path=None)
    rec = res.record
    assert rec.ok, rec.error_message
    assert rec.runner == "claude"
    assert rec.model == model
    assert rec.effort == effort
    assert rec.usage.input_tokens == 12
    assert rec.usage.cache_read_tokens == 8
    assert rec.usage.output_tokens == 6
    assert rec.usage.context_tokens == 20

    info = json.loads(rec.reply or "")
    assert info["runner"] == "agy"
    assert info["auto_update"] == "true"
    assert info["claude_reminder"] is None
    assert info["routed_env"] == "agy"
    assert info["agy_file_tok"] == "1"
    argv = info["argv"]
    assert argv[argv.index("--model") + 1] == model.lower()
    assert argv[argv.index("--effort") + 1] == effort.lower()
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert "--dangerously-skip-permissions" in argv

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"]
    assert events[0]["req"]["provider"] == "claude"
    assert events[0]["req"]["alternate_providers"] == ["agy"]
    assert events[1]["req"]["reason"] == "completed"
    assert events[1]["req"]["native_session_id"] == "agy-cid-1"


def test_routed_readonly_host_and_error_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=True)
    cfg = LaunchConfig(runner="claude", model="claude-sonnet-5-5", effort="high")

    ro_rec = run(
        "inspect",
        config=cfg,
        workspace=HostWorkspace(work, writable=False),
        ledger_path=None,
    ).record
    assert ro_rec.ok, ro_rec.error_message
    ro_info = json.loads(ro_rec.reply or "")
    assert ro_info["runner"] == "agy"
    assert "--settings" in ro_info["argv"]
    settings = json.loads(ro_info["argv"][ro_info["argv"].index("--settings") + 1])
    assert "write_file(*)" in settings["permissions"]["deny"]

    err_rec = run(
        "QUOTA error",
        config=cfg,
        workspace=HostWorkspace(work),
        ledger_path=None,
    ).record
    assert not err_rec.ok
    assert err_rec.runner == "claude"
    assert err_rec.error_kind == "quota_exhausted"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release", "prepare", "release"]
    rel_err = events[3]["req"]
    assert rel_err["reason"] == "error"
    assert rel_err["report"] == {"error_kind": "quota_exhausted", "rate_limit": True}


@pytest.mark.usefixtures("require_bwrap")
def test_eligible_sandbox_claude_call_routes_to_agy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    _, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=True)
    fake_home = tmp_path / "home"
    claude_auth = fake_home / ".claude" / ".credentials.json"
    claude_auth.parent.mkdir(parents=True)
    claude_auth.write_text(
        '{"token":"claude-secret-token-value-12345"}', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(fake_home))
    cfg = LaunchConfig(runner="claude", model="claude-sonnet-5-5", effort="medium")
    ws = SandboxWorkspace(
        {}, auth_files=(claude_auth,), scratch_dir=tmp_path / "scratch"
    )
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    assert rec.runner == "claude"
    assert rec.home_isolated is True
    info = json.loads(rec.reply or "")
    assert info["runner"] == "agy"
    assert info["auto_update"] == "true"
    assert info["claude_bwrap"] is None
    assert info["gemini_cred"] == "agy-sandbox-token"
    assert info["claude_cred_present"] is False
    assert info["argv"][info["argv"].index("--output-format") + 1] == "json"
    assert info["argv"][info["argv"].index("--model") + 1] == "claude-sonnet-5-5"
    assert info["argv"][info["argv"].index("--effort") + 1] == "medium"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"]
    assert events[0]["req"]["mode"] == "sandbox"
    assert events[0]["req"]["alternate_providers"] == ["agy"]


@pytest.mark.usefixtures("require_bwrap")
def test_eligible_host_bwrap_overlay_routes_claude_to_agy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    (fake_home / ".gemini" / "cred.txt").write_text("host-untouched", encoding="utf-8")
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("MOCK_HOST_GEMINI_MOUNT", "1")

    cfg = LaunchConfig(
        runner="claude", model="claude-opus-5-5", effort="high", lane="short"
    )
    rec = run(
        "hello", config=cfg, workspace=HostWorkspace(work), ledger_path=None
    ).record
    assert rec.ok, rec.error_message
    assert rec.runner == "claude"
    info = json.loads(rec.reply or "")
    assert info["runner"] == "agy"
    assert info["auto_update"] == "true"
    assert info["claude_reminder"] is None
    assert info["gemini_cred"] == "agy-host-bwrap-token"
    assert (fake_home / ".gemini" / "cred.txt").read_text("utf-8") == "host-untouched"
    assert _read_events(state)[0]["req"]["alternate_providers"] == ["agy"]


@pytest.mark.parametrize(
    ("runner", "model", "effort", "lane"),
    [
        ("claude", "claude-opus-5-5", "high", "long"),
        ("claude", "claude-haiku-5-5", "low", "call"),
        ("claude", "claude-fable-5-2", "high", "call"),
        ("claude", "claude-opus-5-5[1m]", "high", "call"),
        ("claude", "opus", "high", "call"),
        ("claude", "sonnet", "medium", "short"),
        ("claude", "claude-sonnet-5-5-20260514", "low", "call"),
        ("claude", "claude-opus-5-5", "xhigh", "call"),
        ("claude", "claude-opus-5-5", "max", "short"),
        ("claude", "claude-opus-5-5", "none", "call"),
        ("codex", "claude-opus-5-5", "high", "call"),
        ("agy", "claude-opus-5-5", "high", "call"),
    ],
)
def test_ineligible_model_effort_lane_or_runner_omits_alternate_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    runner: Any,
    model: str,
    effort: str,
    lane: Any,
) -> None:
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=True)
    cfg = LaunchConfig(runner=runner, model=model, effort=effort, lane=lane)
    rec = run("hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None).record
    assert rec.ok, rec.error_message
    assert json.loads(rec.reply or "")["runner"] == runner
    prep = _read_events(state)[0]["req"]
    assert "alternate_providers" not in prep


def test_ineligible_session_sysprompt_allowlist_binary_path_and_missing_agy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work, state, bin_dir = _setup_env(
        tmp_path, monkeypatch, write_exe, route_to_agy=True
    )
    ws = HostWorkspace(work)
    cfg = LaunchConfig(runner="claude", model="claude-opus-5-5", effort="high")

    # Persistent Session (even with lane="short" or lane="call") stays on claude.
    assert Session(cfg, ws, ledger_path=None, lane="short").turn("s1").record.ok
    assert Session(cfg, ws, ledger_path=None, lane="call").turn("s2").record.ok

    # Standalone system_prompt stays on claude.
    assert run(
        "sys", config=cfg, workspace=ws, system_prompt="be brief", ledger_path=None
    ).record.ok

    # AllowlistTools stays on claude.
    assert run(
        "allow",
        config=cfg,
        workspace=ws,
        tools=AllowlistTools(),
        ledger_path=None,
    ).record.ok

    # Explicit binary_path stays on claude.
    pinned = LaunchConfig(
        runner="claude",
        model="claude-opus-5-5",
        effort="high",
        binary_path=bin_dir / "claude",
    )
    assert run("pin", config=pinned, workspace=ws, ledger_path=None).record.ok

    # Explicit Claude endpoint/auth env overrides stay on claude.
    for override_cfg in (
        LaunchConfig(
            runner="claude",
            model="claude-opus-5-5",
            effort="high",
            extra_env={"ANTHROPIC_BASE_URL": "https://example.invalid"},
        ),
        LaunchConfig(
            runner="claude",
            model="claude-opus-5-5",
            effort="high",
            extra_env={"ANTHROPIC_API_KEY": "sk-test-override"},
        ),
        LaunchConfig(
            runner="claude",
            model="claude-opus-5-5",
            effort="high",
            secret_env=("ANTHROPIC_API_KEY",),
        ),
        LaunchConfig(
            runner="claude",
            model="claude-opus-5-5",
            effort="high",
            extra_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "custom-claude")},
        ),
    ):
        override_rec = run(
            "override", config=override_cfg, workspace=ws, ledger_path=None
        ).record
        assert override_rec.ok, override_rec.error_message
        assert json.loads(override_rec.reply or "")["runner"] == "claude"

    preps = [e["req"] for e in _read_events(state) if e["cmd"] == "prepare"]
    assert len(preps) == 9
    assert all("alternate_providers" not in p for p in preps)

    # When agy is not on PATH, eligible call omits alternate_providers and runs claude.
    work2, state2, _ = _setup_env(
        tmp_path / "no-agy",
        monkeypatch,
        write_exe,
        include_agy=False,
        route_to_agy=True,
    )
    rec = run(
        "no-agy", config=cfg, workspace=HostWorkspace(work2), ledger_path=None
    ).record
    assert rec.ok, rec.error_message
    assert json.loads(rec.reply or "")["runner"] == "claude"
    assert "alternate_providers" not in _read_events(state2)[0]["req"]


def test_backward_compatibility_omitted_same_provider_and_unset_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=False)
    ws = HostWorkspace(work)
    cfg = LaunchConfig(runner="claude", model="claude-opus-5-5", effort="high")

    # Hook omits "provider" -> runs claude.
    rec_omitted = run("omitted", config=cfg, workspace=ws, ledger_path=None).record
    assert rec_omitted.ok, rec_omitted.error_message
    assert json.loads(rec_omitted.reply or "")["runner"] == "claude"

    # Hook explicitly returns "provider": "claude" -> runs claude.
    monkeypatch.setenv("MOCK_RETURN_PROVIDER_JSON", json.dumps("claude"))
    rec_same = run("same", config=cfg, workspace=ws, ledger_path=None).record
    assert rec_same.ok, rec_same.error_message
    assert json.loads(rec_same.reply or "")["runner"] == "claude"

    # Hook unset -> runs claude without calling hook.
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    rec_unset = run("unset", config=cfg, workspace=ws, ledger_path=None).record
    assert rec_unset.ok, rec_unset.error_message
    assert json.loads(rec_unset.reply or "")["runner"] == "claude"

    preps = [e["req"] for e in _read_events(state) if e["cmd"] == "prepare"]
    assert len(preps) == 2
    assert all(p["alternate_providers"] == ["agy"] for p in preps)


def test_disallowed_or_invalid_hook_provider_fails_and_releases_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work, state, _ = _setup_env(tmp_path, monkeypatch, write_exe, route_to_agy=False)
    ws = HostWorkspace(work)

    # Disallowed switch on ineligible call (system_prompt set) rejects and releases lease.
    monkeypatch.setenv("MOCK_RETURN_PROVIDER_JSON", json.dumps("agy"))
    cfg = LaunchConfig(runner="claude", model="claude-opus-5-5", effort="high")
    rec_ineligible = run(
        "sys", config=cfg, workspace=ws, system_prompt="sys", ledger_path=None
    ).record
    assert not rec_ineligible.ok
    assert rec_ineligible.error_kind == "setup_failed"
    assert "disallowed provider" in rec_ineligible.error_message

    # Disallowed switch to non-advertised provider rejects and releases lease.
    monkeypatch.setenv("MOCK_RETURN_PROVIDER_JSON", json.dumps("codex"))
    rec_codex = run("codex", config=cfg, workspace=ws, ledger_path=None).record
    assert not rec_codex.ok
    assert rec_codex.error_kind == "setup_failed"
    assert "disallowed provider" in rec_codex.error_message

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release", "prepare", "release"]
    for rel_idx in (1, 3):
        assert events[rel_idx]["req"]["reason"] == "error"
        assert events[rel_idx]["req"]["report"] == {"error_kind": "setup_failed"}

    # Invalid provider JSON type fails during prepare parsing.
    for bad in ("", 123, True):
        monkeypatch.setenv("MOCK_RETURN_PROVIDER_JSON", json.dumps(bad))
        rec_bad = run("bad", config=cfg, workspace=ws, ledger_path=None).record
        assert not rec_bad.ok
        assert rec_bad.error_kind == "setup_failed"
