from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _cli(
    *args: str, code: int = 0, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "agentkit", "doc", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == code, proc.stdout + proc.stderr
    return proc


def test_cli_end_to_end_flow(tmp_path: Path) -> None:
    repo = tmp_path / "wiki"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "index.md").write_text(
        '---\nokf_version: "0.2"\n---\n\n# Wiki\n\n* [Guide](guides/guide.md)\n',
        encoding="utf-8",
    )
    (repo / "guides").mkdir()
    (repo / "guides/guide.md").write_text(
        """---
type: Guide
description: Example guide.
sources:
  - id: ref
    resource: https://example.com/ref
---

One verified fact.[^ref]

[^ref]: Example reference
""",
        encoding="utf-8",
    )
    _git(repo, "add", "index.md", "guides/guide.md")
    _git(repo, "commit", "-q", "-m", "initial")
    head = _git(repo, "rev-parse", "HEAD")

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
[patrol]
runner = "claude"
model = "test-model"

[repos.wiki]
path = "{repo}"
""",
        encoding="utf-8",
    )
    state = tmp_path / "state"
    common = ["--config", str(cfg), "--state-dir", str(state)]

    check_json = json.loads(_cli("check", *common, "--json").stdout)
    assert check_json["ok"] is True
    assert check_json["repos"][0]["checked_files"] == 2

    status_before = json.loads(_cli("status", *common, "--json").stdout)
    assert status_before["repos"][0]["has_unconfirmed"] is True
    assert status_before["repos"][0]["checkpoint"] is None
    assert status_before["repos"][0]["oldest_unvisited_folder"] == "."

    ckpt_json = json.loads(
        _cli("checkpoint", *common, "--repo", "wiki", "--json").stdout
    )
    assert ckpt_json["updated"] == [{"repo": "wiki", "checkpoint": head}]

    status_after = json.loads(_cli("status", *common, "--json").stdout)
    assert status_after["repos"][0]["has_unconfirmed"] is False
    assert status_after["repos"][0]["checkpoint"] == head

    idle = _cli("patrol", "incremental", *common)
    assert idle.stdout == ""

    visit_json = json.loads(
        _cli("mark-visited", ".", *common, "--repo", "wiki", "--json").stdout
    )
    assert visit_json["folder"] == "."

    ref_dry = _cli("patrol", "refresh", *common, "--dry-run")
    assert "Refresh only `guides` in `wiki`" in ref_dry.stdout
    assert "--config" in ref_dry.stdout
    assert "--state-dir" in ref_dry.stdout

    (repo / "guides/guide.md").write_text(
        "---\ntype: Guide\n---\nMissing description and [bad](missing.md).\n",
        encoding="utf-8",
    )
    bad_check = _cli("check", *common, "--json", code=1)
    bad_data = json.loads(bad_check.stdout)
    assert bad_data["ok"] is False
    codes = {issue["code"] for issue in bad_data["repos"][0]["issues"]}
    assert {"missing_description", "broken_link"} <= codes

    inc_dry = _cli("patrol", "incremental", *common, "--dry-run")
    assert "Missing description" in inc_dry.stdout
    assert "agentkit doc checkpoint --repo wiki" in inc_dry.stdout
