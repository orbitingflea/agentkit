"""A failed step shows its error in place of a silent default."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agentkit.memory import Pool, init_v3_pool
from agentkit.memory._cli import main as cli_main
from agentkit.memory._config import default_host_config_path
from agentkit.memory._drain import drain_all
from tests.memory._compactor_mcp_client import noop_compactor_runner
from tests.memory._support import compact, host_config


def test_init_reports_a_local_pool_without_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["init", "--local", str(tmp_path / "local")]
    with monkeypatch.context() as patch:
        patch.setenv("PATH", "")
        assert cli_main(command) != 0
        assert "failed to initialize local pool git repo" in capsys.readouterr().err
    subprocess.run(["git", "init", "-q", str(tmp_path / "local")], check=True)
    lock = tmp_path / "local" / ".git" / "index.lock"
    lock.touch()
    assert cli_main(command) != 0
    assert "index.lock" in capsys.readouterr().err
    lock.unlink()
    assert cli_main(command) == 0


def test_a_bad_host_config_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    config = default_host_config_path()
    assert "warnings" not in drain_all(state, spawn=False)
    config.parent.mkdir(parents=True)

    config.write_text(f'[paths]\nstate_dir = "{state}"\n')
    assert cli_main(["stats", "--synced", str(synced)]) == 0
    assert "warning: default drawer limits used" in capsys.readouterr().err

    config.write_text("[paths\n")
    assert cli_main(["stats", "--synced", str(synced)]) != 0
    assert "default drawer limits" not in capsys.readouterr().err
    assert cli_main(["list", "--synced", str(synced)]) != 0
    assert "host.toml" in capsys.readouterr().err
    (warning,) = drain_all(state, spawn=False)["warnings"]
    assert "pools not synced or committed" in warning


def test_a_failed_checked_date_is_a_logged_compactor_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    config = host_config(
        tmp_path / "state",
        synced=synced,
        compactor={
            "buffer_high": 1,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 0.0,
        },
    )

    def fail(_request: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("agentkit.memory._compactor_wake.publish", fail)
    out = compact(
        synced,
        config=config,
        mode="patrol",
        channel="global",
        runner_override={"fake": noop_compactor_runner},
    )
    assert (out.status, out.error_kind) == ("runner_failed", "store_error")
    row = json.loads((config.paths.state_dir / "compactor.jsonl").read_text())
    assert row["error_kind"] == "store_error"
