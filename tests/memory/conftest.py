"""Shared pytest fixtures isolating host XDG/ledger state and fake built-in CLIs."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.memory.test_shared_pool import Machines


@pytest.fixture(autouse=True)
def _isolate_host_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "_home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "_xdg_state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "_xdg_config"))
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "_store.json"))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("T3CODE_BASE_DIR", raising=False)
    monkeypatch.delenv("T3CODE_HOME", raising=False)
    monkeypatch.setattr("agentkit.agent.default_ledger_path", lambda: None)


@dataclass(frozen=True, slots=True)
class CliCall:
    """Captured details of one real subprocess run against a fake built-in CLI."""

    argv: list[str]
    cwd: Path
    prompt: str


_FAKE_CLI_SCRIPT = """#!{python}
import base64
import json
import sys
from pathlib import Path

state_dir = Path({state_dir!r})
count_file = state_dir / "count.txt"
idx = int(count_file.read_text(encoding="utf-8")) if count_file.exists() else 0
count_file.write_text(str(idx + 1), encoding="utf-8")

cwd = Path.cwd()
prompt = sys.stdin.read()
(state_dir / f"call_{{idx:04d}}.json").write_text(
    json.dumps(
        {{
            "argv": sys.argv,
            "cwd": str(cwd),
            "prompt": prompt,
        }}
    ),
    encoding="utf-8",
)

plan = json.loads((state_dir / "plan.json").read_text(encoding="utf-8"))
sys.stdout.buffer.write(base64.b64decode(plan[min(idx, len(plan) - 1)]))
"""


class FakeCli:
    """Install executable fake claude/codex/agy scripts on PATH and inspect real calls."""

    def __init__(self, state_dir: Path, bin_dir: Path) -> None:
        self._state_dir = state_dir
        self.bin_dir = bin_dir

    def play(self, *replies: bytes) -> None:
        """Set the stdout of the next CLI calls. The last reply repeats."""
        (self._state_dir / "plan.json").write_text(
            json.dumps([base64.b64encode(reply).decode("ascii") for reply in replies]),
            encoding="utf-8",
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
                )
            )
        return out


@pytest.fixture
def machines(tmp_path: Path) -> Iterator[Machines]:
    """The machine that owns a shared pool, and a second one with a copy."""
    from tests.memory.test_shared_pool import running_machines

    with running_machines(tmp_path) as made:
        yield made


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
