"""Unit tests for agentkit doctor checks."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path

import pytest

from agentkit._doctor import _env as doctor_env
from agentkit._doctor._config import check_config
from agentkit._doctor._env import check_agents, check_binaries
from agentkit._doctor._state import check_subscriptions, check_sync_and_hooks
from agentkit.agent._sub_state import (
    SUBSCRIPTIONS_SCHEMA_VERSION,
    ReadTracker,
    SubscriptionState,
)

_CLEAN_ENV_DROP = (
    "AGENTKIT_CLAUDE_BIN",
    "AGENTKIT_CODEX_BIN",
    "AGENTKIT_AGY_BIN",
    "AGENTKIT_SESSION_READER_BIN",
    "AGENTKIT_STORE_CORE_BIN",
    "AGENTKIT_DELIVERY_CORE_BIN",
    "MXC_BIN_DIR",
)


def _make_exec(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_config_absent_dangling_and_invalid_json(tmp_path: Path) -> None:
    checks, active = check_config(tmp_path, is_windows=False)
    assert checks[0].status == "ok"
    assert "absent" in checks[0].summary
    assert "store" in active and "chat" in active

    dot = tmp_path / ".agentkit"
    dot.mkdir()
    cfg = dot / "config.json"
    cfg.symlink_to(tmp_path / "does-not-exist.json")
    checks_link, _ = check_config(tmp_path, is_windows=False)
    assert checks_link[0].status == "error"
    assert "broken symbolic link" in checks_link[0].summary

    cfg.unlink()
    cfg.write_text("{not valid json", encoding="utf-8")
    checks_bad, _ = check_config(tmp_path, is_windows=False)
    assert checks_bad[0].status == "error"
    assert "invalid JSON" in checks_bad[0].summary

    cfg.write_text("[]", encoding="utf-8")
    checks_arr, _ = check_config(tmp_path, is_windows=False)
    assert checks_arr[0].status == "error"
    assert "JSON object" in checks_arr[0].summary

    cfg.write_text(
        json.dumps(
            {
                "modules": None,
                "sources": None,
                "disabledHooks": None,
                "modelMaxInputTokens": None,
                "transcriptArchive": {"cacheMaxBytes": None, "dir": None},
            }
        ),
        encoding="utf-8",
    )
    checks_null, _ = check_config(tmp_path, is_windows=False)
    assert checks_null[0].status == "error"
    null_detail = "\n".join(checks_null[0].detail)
    for expected in (
        '"modules" must be an object',
        '"sources" must be a list',
        '"disabledHooks" must be a list',
        '"modelMaxInputTokens" must be a JSON object',
        "transcriptArchive.cacheMaxBytes must be a positive integer",
        "transcriptArchive.dir must be a non-empty string",
    ):
        assert expected in null_detail

    cfg.unlink()
    cfg.mkdir()
    checks_dir, _ = check_config(tmp_path, is_windows=False)
    assert checks_dir[0].status == "error"
    assert "not a regular file" in checks_dir[0].summary

    if hasattr(os, "mkfifo"):
        cfg.rmdir()
        os.mkfifo(cfg)
        checks_fifo, _ = check_config(tmp_path, is_windows=False)
        assert checks_fifo[0].status == "error"
        assert "not a regular file" in checks_fifo[0].summary


def test_config_schema_validation_errors_and_archive_warnings(tmp_path: Path) -> None:
    (tmp_path / ".agents").mkdir()
    src_dir = tmp_path / "shared"
    src_dir.mkdir()
    file_not_dir = tmp_path / "not-a-dir"
    file_not_dir.write_text("x", encoding="utf-8")
    cfg = tmp_path / ".agentkit" / "config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps(
            {
                "unknownKey": 1,
                "modules": {"bogus": True, "task": "yes", "store": False},
                "sources": [
                    str(src_dir),
                    str(src_dir),
                    "relative/path",
                    str(tmp_path / "missing-src"),
                    str(file_not_dir),
                    "~/.agents",
                ],
                "disabledHooks": ["good_hook", "bad.json", "../escape"],
                "modelMaxInputTokens": {"": 10, "haiku": True, "sonnet": -5},
                "transcriptArchive": {
                    "extra": 1,
                    "cacheDir": "relative/cache",
                    "cacheMaxBytes": 0,
                    "dir": str(tmp_path / "no-archive"),
                },
            }
        ),
        encoding="utf-8",
    )

    checks, active = check_config(tmp_path, is_windows=False)
    cfg_check, mod_check = checks
    assert cfg_check.status == "error"
    joined = "\n".join(cfg_check.detail)
    for expected in (
        'unknown key "unknownKey"',
        "invalid module switch 'bogus'",
        "invalid module switch 'task'",
        "duplicate source",
        "must be an absolute path",
        "source folder does not exist",
        "source is not a folder",
        "~/.agents or ~/.agentkit",
        "omit .json",
        "../escape",
        "non-empty string",
        "integer in [0, 2^63)",
        'transcriptArchive has unknown key "extra"',
        "cacheDir must be an absolute path",
        "cacheMaxBytes must be a positive integer",
        "transcriptArchive.dir does not exist",
    ):
        assert expected in joined
    assert "store" not in active
    assert "disabled: store" in mod_check.summary

    cfg.write_text(
        json.dumps(
            {
                "sources": [str(src_dir)],
                "disabledHooks": ["ok_hook"],
                "modelMaxInputTokens": {"claude-haiku-*": 95000},
                "transcriptArchive": {
                    "dir": str(tmp_path / "missing-archive"),
                    "cacheDir": "~/cache",
                    "cacheMaxBytes": 1024,
                },
            }
        ),
        encoding="utf-8",
    )
    warn_checks, _ = check_config(tmp_path, is_windows=False)
    assert warn_checks[0].status == "warn"
    assert any("missing-archive" in line for line in warn_checks[0].detail)

    (tmp_path / "missing-archive").mkdir()
    ok_checks, _ = check_config(tmp_path, is_windows=False)
    assert ok_checks[0].status == "ok"
    assert "1 source(s), 1 disabled hook(s)" in ok_checks[0].summary


def test_config_windows_modules_summary(tmp_path: Path) -> None:
    cfg = tmp_path / ".agentkit" / "config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps({"modules": {"issue": False}}), encoding="utf-8")
    checks, active = check_config(tmp_path, is_windows=True)
    assert checks[0].status == "ok"
    assert "1/2 Windows-supported enabled (review)" in checks[1].summary
    assert "issue" not in active


def test_binaries_hooks_runner_states_and_node_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node = _make_exec(bin_dir / "node", "#!/bin/sh\necho v20.10.0\n")
    _make_exec(bin_dir / "git")
    fake_runner = _make_exec(bin_dir / "agentkit-hooks-runner", "#!/bin/sh\n# v1\n")

    monkeypatch.setenv("PATH", str(bin_dir))
    for key in _CLEAN_ENV_DROP:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("AGENTKIT_HOOKS_RUNNER_BIN", raising=False)
    monkeypatch.setattr(
        doctor_env, "_checkout_hooks_runner", lambda: tmp_path / "no-checkout-runner"
    )

    other_default = tmp_path / "default-home"
    checks, node_path, runner_path = check_binaries(
        tmp_path,
        frozenset({"task"}),
        is_windows=False,
        platform_name="linux",
        default_home=other_default,
    )
    by_name = {c.name: c for c in checks}
    assert node_path is None
    assert by_name["node"].status == "error"
    assert "below minimum 22.18.0" in by_name["node"].summary
    assert runner_path == str(fake_runner)
    assert by_name["agentkit-hooks-runner"].status == "warn"
    assert "not installed" in by_name["agentkit-hooks-runner"].summary
    assert "--home" in (by_name["agentkit-hooks-runner"].hint or "")
    assert "agentkit-store-core" not in by_name
    assert "agentkit-delivery-core" not in by_name

    fake_node.write_text("#!/bin/sh\necho v22.18.0\n", encoding="utf-8")
    installed = tmp_path / ".agentkit" / "hooks-runner" / "agentkit-hooks-runner"
    installed.parent.mkdir(parents=True)
    installed.write_text("#!/bin/sh\n# old\n", encoding="utf-8")
    installed.chmod(0o755)
    checks_stale, node_ok, _ = check_binaries(
        tmp_path,
        frozenset({"store", "chat"}),
        is_windows=False,
        platform_name="linux",
    )
    by_name = {c.name: c for c in checks_stale}
    assert node_ok == str(fake_node)
    assert by_name["node"].status == "ok"
    assert by_name["agentkit-hooks-runner"].status == "warn"
    assert "differs" in by_name["agentkit-hooks-runner"].summary
    assert by_name["agentkit-store-core"].status == "warn"
    assert by_name["agentkit-delivery-core"].status == "warn"

    installed.write_bytes(fake_runner.read_bytes())
    installed.chmod(0o644)
    checks_noexec, _, _ = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    assert {c.name: c for c in checks_noexec}["agentkit-hooks-runner"].status == "error"
    assert (
        "not executable"
        in {c.name: c for c in checks_noexec}["agentkit-hooks-runner"].summary
    )

    installed.chmod(0o755)
    checks_ok, _, _ = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    by_name = {c.name: c for c in checks_ok}
    assert by_name["agentkit-hooks-runner"].status == "ok"

    installed.unlink()
    installed.symlink_to(fake_runner)
    checks_link, _, _ = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    by_name = {c.name: c for c in checks_link}
    assert by_name["agentkit-hooks-runner"].status == "error"
    assert "not a regular file" in by_name["agentkit-hooks-runner"].summary

    fake_runner.unlink()
    checkout_runner = _make_exec(tmp_path / "checkout-runner")
    monkeypatch.setattr(doctor_env, "_checkout_hooks_runner", lambda: checkout_runner)
    _, _, runner_checkout = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    assert runner_checkout == str(checkout_runner)

    monkeypatch.chdir(tmp_path)
    rel_runner = _make_exec(tmp_path / "local-runner")
    monkeypatch.setenv("AGENTKIT_HOOKS_RUNNER_BIN", "./local-runner")
    _, _, runner_rel = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    assert runner_rel == str(rel_runner.resolve())

    monkeypatch.setenv("AGENTKIT_HOOKS_RUNNER_BIN", str(tmp_path / "missing-bin"))
    checks_env, _, runner_none = check_binaries(
        tmp_path, frozenset({"task"}), is_windows=False, platform_name="linux"
    )
    assert runner_none is None
    assert {c.name: c for c in checks_env}["agentkit-hooks-runner"].status == "error"


def test_binaries_windows_mxc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arch = "arm64" if platform.machine().upper() == "ARM64" else "x64"
    bin_dir = tmp_path / "bin"
    _make_exec(bin_dir / "node", "#!/bin/sh\necho v24.0.0\n")
    _make_exec(bin_dir / "git")
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("MXC_BIN_DIR", raising=False)

    checks_unset, _, runner = check_binaries(
        tmp_path, frozenset({"review"}), is_windows=True, platform_name="win32"
    )
    assert runner is None
    by_name = {c.name: c for c in checks_unset}
    assert by_name["mxc"].status == "warn"
    assert "agentkit-hooks-runner" not in by_name

    empty_mxc = tmp_path / "empty-mxc"
    empty_mxc.mkdir()
    monkeypatch.setenv("MXC_BIN_DIR", str(empty_mxc))
    checks_empty, _, _ = check_binaries(
        tmp_path, frozenset({"review"}), is_windows=True, platform_name="win32"
    )
    assert {c.name: c for c in checks_empty}["mxc"].status == "error"

    mxc_exe = empty_mxc / arch / "wxc-exec.exe"
    mxc_exe.parent.mkdir(parents=True)
    mxc_exe.write_bytes(b"MZ")
    checks_ok, _, _ = check_binaries(
        tmp_path, frozenset({"review"}), is_windows=True, platform_name="win32"
    )
    assert {c.name: c for c in checks_ok}["mxc"].status == "ok"

    monkeypatch.delenv("MXC_BIN_DIR", raising=False)
    (bin_dir / "wxc-exec.exe").write_bytes(b"MZ")
    checks_path, _, _ = check_binaries(
        tmp_path, frozenset({"review"}), is_windows=True, platform_name="win32"
    )
    assert {c.name: c for c in checks_path}["mxc"].status == "ok"


def test_agents_parity_and_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    for var in ("AGENTKIT_CLAUDE_BIN", "AGENTKIT_CODEX_BIN", "AGENTKIT_AGY_BIN"):
        monkeypatch.delenv(var, raising=False)

    empty = {c.name: c for c in check_agents(tmp_path)}
    assert empty["summary"].status == "warn"

    _make_exec(bin_dir / "claude")
    (tmp_path / ".claude").mkdir()
    _make_exec(bin_dir / "codex")
    (tmp_path / ".gemini").mkdir()
    monkeypatch.setenv("AGENTKIT_AGY_BIN", str(tmp_path / "broken-agy"))

    mixed = {c.name: c for c in check_agents(tmp_path)}
    assert "summary" not in mixed
    assert mixed["claude"].status == "ok"
    assert mixed["codex"].status == "warn"
    assert "missing" in mixed["codex"].summary
    assert mixed["agy"].status == "error"

    monkeypatch.delenv("AGENTKIT_AGY_BIN")
    home_only = {c.name: c for c in check_agents(tmp_path)}
    assert home_only["agy"].status == "warn"
    assert "CLI not found" in home_only["agy"].summary

    (tmp_path / ".codex").write_text("not a dir", encoding="utf-8")
    bad_home = {c.name: c for c in check_agents(tmp_path)}
    assert bad_home["codex"].status == "error"
    assert "not a directory" in bad_home["codex"].summary

    win_bin = tmp_path / "win-bin"
    win_bin.mkdir()
    (win_bin / "claude.exe").write_bytes(b"MZ")
    cmd_shim = win_bin / "codex.cmd"
    cmd_shim.write_text("@echo off\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(win_bin))
    monkeypatch.setenv("AGENTKIT_AGY_BIN", str(cmd_shim))
    monkeypatch.setattr(
        shutil, "which", lambda prog: str(cmd_shim) if prog == "codex" else None
    )
    win_checks = {c.name: c for c in check_agents(tmp_path, is_windows=True)}
    assert win_checks["claude"].status == "ok"
    assert win_checks["codex"].status == "error"
    assert "script launcher" in win_checks["codex"].summary
    assert win_checks["agy"].status == "error"
    assert ".exe" in win_checks["agy"].summary


def test_subscriptions_valid_corrupt_and_stale_sentinels(tmp_path: Path) -> None:
    assert check_subscriptions(tmp_path, is_windows=True) == []
    empty = check_subscriptions(tmp_path, is_windows=False)
    assert empty[0].status == "ok" and "no active scopes" in empty[0].summary

    subs_dir = tmp_path / ".agentkit" / "state" / "subscriptions"
    subs_dir.mkdir(parents=True)
    doc = tmp_path / "rule.md"
    doc.write_text("hello\n", encoding="utf-8")
    state = SubscriptionState(
        version=SUBSCRIPTIONS_SCHEMA_VERSION,
        entries=(str(doc),),
        read_tracker=ReadTracker(pending=(str(doc),)),
    )
    (subs_dir / "s-ok.json").write_text(json.dumps(state.to_dict()), encoding="utf-8")
    pending_dir = subs_dir / ".pending"
    pending_dir.mkdir()
    (pending_dir / "s-ok").write_bytes(b"")
    ok = check_subscriptions(tmp_path, is_windows=False)
    assert ok[0].status == "ok" and "1 active scope(s)" in ok[0].summary

    (pending_dir / "s-orphan").write_bytes(b"")
    stale = check_subscriptions(tmp_path, is_windows=False)
    assert stale[0].status == "warn"
    assert "1 stale .pending sentinel(s)" in stale[0].summary

    (subs_dir / "s-broken.json").write_text("{bad", encoding="utf-8")
    corrupt = check_subscriptions(tmp_path, is_windows=False)
    assert corrupt[0].status == "error"
    assert any("s-broken.json" in line for line in corrupt[0].detail)

    if sys.platform != "win32":
        other_home = tmp_path / "symlink-home"
        (other_home / ".agentkit").mkdir(parents=True)
        target_dir = tmp_path / "real-state"
        target_dir.mkdir()
        (other_home / ".agentkit" / "state").symlink_to(target_dir)
        sym = check_subscriptions(other_home, is_windows=False)
        assert sym[0].status == "error"
        assert "not a directory" in sym[0].summary


def test_recent_failures_and_hook_rules_via_fake_runner(tmp_path: Path) -> None:
    errors_file = tmp_path / ".agentkit" / "state" / "errors.jsonl"
    errors_file.parent.mkdir(parents=True)
    lines = [
        json.dumps(
            {
                "time": f"2027-01-01T00:00:0{i}Z",
                "hook": "demo-hook",
                "event": "PostTool",
                "agent": "claude",
                "problem": f"err-{i}",
            }
        )
        for i in range(7)
    ]
    lines.append("plain-text failure")
    errors_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    inspect_payload = {
        "config": {
            "path": str(tmp_path / ".agentkit" / "config.json"),
            "sources": [],
            "disabledHooks": ["unused_hook"],
            "problems": [],
        },
        "user": {
            "rules": [{"name": "a", "dir": "/h", "project": None, "rule": {}}],
            "problems": [],
            "conflicts": [],
            "allNames": ["a"],
        },
        "projects": [],
        "recentFailures": [],
    }
    fake_runner = _make_exec(
        tmp_path / "fake-runner",
        f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(inspect_payload)}\nEOF\n",
    )

    checks = check_sync_and_hooks(
        tmp_path,
        None,
        node_path=None,
        runner_path=str(fake_runner),
        is_windows=False,
    )
    by_name = {(c.section, c.name): c for c in checks}
    assert by_name[("sync", "global")].status == "warn"
    assert "requires Node.js" in by_name[("sync", "global")].summary
    assert by_name[("hooks", "rules")].status == "warn"
    assert "unused disabledHooks" in by_name[("hooks", "rules")].summary
    rf = by_name[("hooks", "recent failures")]
    assert rf.status == "warn"
    assert len(rf.detail) == 5
    assert "demo-hook (PostTool/claude): err-6" in rf.detail[-2]
    assert rf.detail[-1] == "plain-text failure"

    for bad_body in ("[]", "{}"):
        bad_runner = _make_exec(
            tmp_path / f"bad-{len(bad_body)}", f"#!/bin/sh\necho '{bad_body}'\n"
        )
        bad_checks = check_sync_and_hooks(
            tmp_path,
            None,
            node_path=None,
            runner_path=str(bad_runner),
            is_windows=False,
        )
        rules_check = next(c for c in bad_checks if c.name == "rules")
        assert rules_check.status == "error"
        assert "invalid inspect output" in rules_check.summary

    fake_node_conflict = _make_exec(
        tmp_path / "fake-node",
        "#!/bin/sh\necho 'conflict: /x (diverged)'\nexit 1\n",
    )
    win_sync = check_sync_and_hooks(
        tmp_path,
        None,
        node_path=str(fake_node_conflict),
        runner_path=None,
        is_windows=True,
    )
    assert win_sync[0].status == "error"
    assert "hooks setup" not in (win_sync[0].hint or "")

    weird_proj = tmp_path / "proj with spaces;echo pwn"
    weird_proj.mkdir()
    fake_node_fix = _make_exec(
        tmp_path / "fake-node-fix",
        "#!/bin/sh\necho 'fix: /x (missing)'\nexit 1\n",
    )
    quoted_checks = check_sync_and_hooks(
        tmp_path,
        weird_proj,
        node_path=str(fake_node_fix),
        runner_path=str(fake_runner),
        is_windows=False,
        default_home=tmp_path / "other-default",
    )
    by_sync = {c.name: c for c in quoted_checks if c.section == "sync"}
    assert "--home" in (by_sync["global"].hint or "")
    assert f"'{weird_proj}'" in (by_sync["project"].hint or "")
