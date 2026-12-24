"""Shared pytest fixtures isolating host XDG/ledger state and fake built-in CLIs."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_host_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "_xdg_state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "_xdg_config"))
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "_store.json"))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("T3CODE_BASE_DIR", raising=False)
    monkeypatch.delenv("T3CODE_HOME", raising=False)
    monkeypatch.setattr(
        "agentkit.memory._builtin_runner._default_ledger_path", lambda: None
    )


@dataclass(frozen=True, slots=True)
class FakeStep:
    """One scripted invocation of a fake built-in CLI binary."""

    stdout: bytes = b""
    stderr: bytes = b""
    rc: int = 0
    write_files: Mapping[str, str] = field(default_factory=dict)
    sleep_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class CliCall:
    """Captured details of one real subprocess run against a fake built-in CLI."""

    argv: list[str]
    cwd: Path
    prompt: str
    organizer_env: str | None
    manifest_in_cwd: bool
    synced_items: list[str]


CliStepInput = bytes | tuple[int, bytes, bytes] | FakeStep

_FAKE_CLI_SCRIPT = """#!{python}
import base64
import json
import os
import sys
import time
from pathlib import Path

state_dir = Path({state_dir!r})
count_file = state_dir / "count.txt"
idx = int(count_file.read_text(encoding="utf-8")) if count_file.exists() else 0
count_file.write_text(str(idx + 1), encoding="utf-8")

cwd = Path.cwd()
prompt = sys.stdin.read()
synced_dir = cwd / "synced" / "items"
synced_items = sorted(p.name for p in synced_dir.iterdir()) if synced_dir.is_dir() else []
(state_dir / f"call_{{idx:04d}}.json").write_text(
    json.dumps(
        {{
            "argv": sys.argv,
            "cwd": str(cwd),
            "prompt": prompt,
            "organizer_env": os.environ.get("AGENTKIT_MEMORY_ORGANIZER"),
            "manifest_in_cwd": (cwd / "manifest.json").exists(),
            "synced_items": synced_items,
        }}
    ),
    encoding="utf-8",
)

plan = json.loads((state_dir / "plan.json").read_text(encoding="utf-8"))
step = plan[min(idx, len(plan) - 1)]
if step.get("sleep_seconds", 0.0) > 0:
    time.sleep(step["sleep_seconds"])
for rel, content in step.get("write_files", {{}}).items():
    target = cwd / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
sys.stdout.buffer.write(base64.b64decode(step["stdout_b64"]))
sys.stdout.buffer.flush()
sys.stderr.buffer.write(base64.b64decode(step["stderr_b64"]))
sys.stderr.buffer.flush()
raise SystemExit(step["rc"])
"""


class FakeCli:
    """Install executable fake claude/codex/agy scripts on PATH and inspect real calls."""

    def __init__(self, state_dir: Path, bin_dir: Path) -> None:
        self._state_dir = state_dir
        self.bin_dir = bin_dir

    def play(self, *steps: CliStepInput) -> None:
        """Set scripted replies for upcoming subprocess calls (last step repeats)."""
        encoded: list[dict[str, object]] = []
        for raw in steps:
            if isinstance(raw, bytes):
                step = FakeStep(stdout=raw)
            elif isinstance(raw, tuple):
                rc, out, err = raw
                step = FakeStep(stdout=out, stderr=err, rc=rc)
            else:
                step = raw
            encoded.append(
                {
                    "stdout_b64": base64.b64encode(step.stdout).decode("ascii"),
                    "stderr_b64": base64.b64encode(step.stderr).decode("ascii"),
                    "rc": step.rc,
                    "write_files": dict(step.write_files),
                    "sleep_seconds": step.sleep_seconds,
                }
            )
        (self._state_dir / "plan.json").write_text(
            json.dumps(encoded), encoding="utf-8"
        )

    @property
    def calls(self) -> list[CliCall]:
        out: list[CliCall] = []
        for path in sorted(self._state_dir.glob("call_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            out.append(
                CliCall(
                    argv=list(data["argv"]),
                    cwd=Path(data["cwd"]),
                    prompt=str(data["prompt"]),
                    organizer_env=data["organizer_env"],
                    manifest_in_cwd=bool(data["manifest_in_cwd"]),
                    synced_items=list(data["synced_items"]),
                )
            )
        return out


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeCli:
    state_dir = tmp_path / "_fake_cli_state"
    bin_dir = tmp_path / "_fake_cli_bin"
    state_dir.mkdir()
    bin_dir.mkdir()
    script = _FAKE_CLI_SCRIPT.format(python=sys.executable, state_dir=str(state_dir))
    for name in ("claude", "codex", "agy"):
        exe = bin_dir / name
        exe.write_text(script, encoding="utf-8")
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    return FakeCli(state_dir, bin_dir)


def record_injected(
    state_dir: Path,
    session: str,
    item_ids: Sequence[str],
    *,
    transcript: Path | None = None,
) -> tuple[str, ...]:
    """Seed net-new item IDs into `state.injected` for tests and return newly added IDs."""
    from agentkit.agent import FileSessionTarget
    from agentkit.memory._ids import validate_item_id
    from agentkit.memory._session_state import (
        _locked_session,
        _next_injected_seq,
        _validate_session_id,
    )

    _validate_session_id(session)
    validated = [validate_item_id(item_id) for item_id in item_ids]
    target = (
        FileSessionTarget.from_input(transcript) if transcript is not None else None
    )
    with _locked_session(state_dir, session) as state:
        newly_added: list[str] = []
        for item_id in validated:
            if item_id not in state.injected:
                state.injected[item_id] = {
                    "round": state.round,
                    "line_hash": "",
                    "grade": 2,
                    "seq": _next_injected_seq(state.injected),
                }
                newly_added.append(item_id)
        if target is not None:
            state.target = target.to_dict()
    return tuple(newly_added)
