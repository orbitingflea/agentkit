"""Tests for drainer systemd user-unit spawn and allowlist env."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import Pool, format_item, init_v3_pool, nudge_organizer
from agentkit.memory._spawn import _spawn_via_systemd_user

S1 = "s-03k9ma10001"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _seed_synced(tmp_path: Path, name: str = "synced") -> Path:
    root = tmp_path / name
    init_v3_pool(root, Pool.SYNCED)
    (root / "v3" / "items" / f"{S1}.md").write_text(
        format_item(
            S1,
            "test",
            "Use for retries.",
            [SRC],
            "Backoff.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    return root


def test_drainer_uses_systemd_user_unit_with_env_allowlist_and_escapes_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("CUSTOM_TOKEN_TEST", "secret-should-not-pass")
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    ran: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("subprocess.run", _fake_run)
    monkeypatch.setattr(
        "subprocess.Popen",
        lambda *_a, **_kw: pytest.fail(
            "Popen should not run when systemd-run succeeds"
        ),
    )

    state = tmp_path / "state-$HOME"
    synced = _seed_synced(tmp_path)
    tr = tmp_path / "s1.jsonl"
    tr.write_text('{"role":"user","content":"fact"}\n', encoding="utf-8")
    out = nudge_organizer(
        synced,
        session="s1",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
    )
    assert out.status == "spawned" and out.pid is None
    assert len(ran) == 1
    cmd = ran[0]
    assert cmd[:5] == [
        "/usr/bin/systemd-run",
        "--user",
        "--no-block",
        "--collect",
        "--quiet",
    ]
    assert "--setenv=XDG_RUNTIME_DIR" in cmd
    assert "--setenv=CUSTOM_TOKEN_TEST" not in cmd
    sep = cmd.index("--")
    inner = cmd[sep + 1 :]
    assert inner[:5] == [sys.executable, "-m", "agentkit", "memory", "drain"]
    assert any("state-$$HOME" in arg for arg in inner)


def test_drainer_falls_back_to_popen_with_allowlist_env_when_systemd_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("CALLER_SECRET_ENV", "no-leak")
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1),
    )
    spawned: list[tuple[list[str], dict[str, str]]] = []

    class _Proc:
        pid = 31415

    def _fake_popen(cmd: list[str], **kw: object) -> _Proc:
        env = kw.get("env")
        assert isinstance(env, dict)
        spawned.append((cmd, env))
        return _Proc()

    monkeypatch.setattr("subprocess.Popen", _fake_popen)
    tr = tmp_path / "s2.jsonl"
    tr.write_text('{"role":"user","content":"fact"}\n', encoding="utf-8")
    out = nudge_organizer(
        _seed_synced(tmp_path),
        session="s2",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=tmp_path / "st",
    )
    assert out.status == "spawned" and out.pid == 31415
    assert len(spawned) == 1
    assert "CALLER_SECRET_ENV" not in spawned[0][1]
    assert not _spawn_via_systemd_user([])
