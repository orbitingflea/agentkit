from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import agentkit.agent

REPO_ROOT = Path(__file__).resolve().parents[2]

_CONSUMER = """\
from datetime import UTC, datetime
from pathlib import Path

import agentkit.agent

record = agentkit.agent.read_call("c1", ledger_path=Path("calls.sqlite"))
calls = agentkit.agent.list_calls(since=datetime.now(UTC), limit=5)
pruned: int = agentkit.agent.prune_transcripts(before=datetime.now(UTC))
tokens: int | None = calls[0].usage.output_tokens
if record is not None:
    agentkit.agent.save_call(record, scrubber=agentkit.agent.SecretScrubber(["abcdefgh"]))
auth_secrets: list[str] = agentkit.agent.auth_file_secrets(b"{}")
config = agentkit.agent.LaunchConfig(runner="claude", model="m", secret_env=["TOKEN"])
lane_val: agentkit.agent.LaunchLane = "short"
short_config = agentkit.agent.LaunchConfig(runner="claude", model="m", lane=lane_val)
lanes_set: frozenset[str] = agentkit.agent.LAUNCH_LANES
workspace = agentkit.agent.SandboxWorkspace(agentkit.agent.build_mounts_map([]))
result = agentkit.agent.run(
    "p", config=short_config, workspace=workspace, ledger_path=None, lane="short"
)
reply: str | None = result.record.reply
peak: int | None = result.peak_memory_mb
rec_peak: int | None = result.record.peak_memory_mb
host = agentkit.agent.HostWorkspace(Path("."))
host_res = agentkit.agent.run("p", config=config, workspace=host, ledger_path=None)
def _custom(req: agentkit.agent.OneShotRequest) -> agentkit.agent.RunnerResult:
    return agentkit.agent.RunnerResult(reply=req.prompt, peak_memory_mb=12)

custom_cfg = agentkit.agent.LaunchConfig(runner=agentkit.agent.CustomRunner("c", _custom), model="m")
session = agentkit.agent.Session(config, host, ledger_path=None)
sid: str | None = session.session_id
turns: int = session.turns
turn_res = session.turn("p", tags={"step": "1"})
turn_reply: str | None = turn_res.record.reply
server = agentkit.agent.McpServer(["python3", "-m", "demo"], env={"K": "V"})
allow = agentkit.agent.AllowlistTools(
    mcp_servers={"demo": server},
    allowed_mcp_tools=("demo/ping",),
    allow_readonly_builtins=False,
)
allow_res = agentkit.agent.run("p", config=config, workspace=host, tools=allow, ledger_path=None)
tools_kind: agentkit.agent.ToolsKind = allow_res.record.tools_kind
allow_session = agentkit.agent.Session(config, host, tools=allow, ledger_path=None)
no_prompt_session = agentkit.agent.Session(
    config, host, ledger_path=None, store_prompt=False, lane="short"
)
"""


def test_public_names_are_exported() -> None:
    assert sorted(agentkit.agent.__all__) == sorted(
        name
        for name in dir(agentkit.agent)
        if not name.startswith("_") or name == "__version__"
    )


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_installed_wheel_type_checks(tmp_path: Path) -> None:
    src = tmp_path / "src-copy"
    shutil.copytree(REPO_ROOT / "src", src / "src")
    shutil.copy(REPO_ROOT / "pyproject.toml", src)
    shutil.copy(REPO_ROOT / "README.md", src)
    shutil.copy(REPO_ROOT / "LICENSE", src)
    wheels = tmp_path / "wheels"
    build = [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation"]
    subprocess.run([*build, "-q", "-w", str(wheels), str(src)], check=True)
    (wheel,) = wheels.glob(f"agentkit-{agentkit.agent.__version__}-*.whl")
    site = tmp_path / "site"
    # A pure-Python wheel installs by unpacking it into site-packages.
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    assert (site / "agentkit" / "agent" / "py.typed").is_file()
    (entry_points,) = site.glob("agentkit-*.dist-info/entry_points.txt")
    assert "agentkit = agentkit.cli:main" in entry_points.read_text()
    project = tmp_path / "consumer"
    project.mkdir()
    (project / "use.py").write_text(_CONSUMER, encoding="utf-8")
    (project / "bad.py").write_text(
        _CONSUMER + "wrong: str = calls[0].usage.output_tokens\n", encoding="utf-8"
    )
    (project / "bad_session.py").write_text(
        _CONSUMER + "agentkit.agent.Session(config, workspace, ledger_path=None)\n",
        encoding="utf-8",
    )
    (project / "bad_lane.py").write_text(
        _CONSUMER
        + 'agentkit.agent.LaunchConfig(runner="claude", model="m", lane="fast")\n',
        encoding="utf-8",
    )
    check = [
        "pyrefly",
        "check",
        "--preset",
        "default",
        "--site-package-path",
        str(site),
    ]
    good = subprocess.run(
        [*check, "use.py"], cwd=project, capture_output=True, text=True, check=False
    )
    assert good.returncode == 0, good.stdout + good.stderr
    bad = subprocess.run(
        [*check, "bad.py"], cwd=project, capture_output=True, text=True, check=False
    )
    assert bad.returncode != 0 and "bad-assignment" in bad.stdout + bad.stderr
    bad_session = subprocess.run(
        [*check, "bad_session.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        bad_session.returncode != 0
        and "bad-argument-type" in bad_session.stdout + bad_session.stderr
    )
    bad_lane = subprocess.run(
        [*check, "bad_lane.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        bad_lane.returncode != 0
        and "bad-argument-type" in bad_lane.stdout + bad_lane.stderr
    )
