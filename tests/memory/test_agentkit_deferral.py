"""Tests that core v3 commands run without the agent runtime, and runner sets agree."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import agentkit.memory
from agentkit.memory._runners import (
    _parse_json_reply,
    _scrub_secrets,
    _strip_json_fence,
)

_PROBE = r"""
import contextlib
import io
import json
import sys
from pathlib import Path

import agentkit.agent as _agent

_agent.run = None
_agent.Session = None

from agentkit.memory import Pool, format_item, init_v3_pool
from agentkit.memory._cli import main

synced, state, ws = (Path(name).resolve() for name in ("synced", "state", "ws"))
init_v3_pool(synced, Pool.SYNCED)
ws.mkdir()

Path("host.toml").write_text(
    f'[host]\nid = "probe"\ntag = "a1"\n'
    f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n'
    '[profiles.ext]\nrunner = "claude"\nmodel = "m"\n'
    '[extractor]\nprofile = "ext"\n',
    encoding="utf-8",
)
host = ["--host", "host.toml"]


def cli(*argv, stdin=""):
    out = io.StringIO()
    sys.stdin = io.StringIO(stdin)
    with contextlib.redirect_stdout(out):
        code = main(list(argv))
    return code, out.getvalue()


item_id = "s-03k9ma10001"
src = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
(synced / "v3" / "items" / f"{item_id}.md").write_text(
    format_item(
        item_id,
        "test",
        "Probe item.",
        [src],
        "Body.",
        as_of="2026-12-13",
        recorded_at="2026-12-13T20:15:00Z",
    ),
    encoding="utf-8",
)
assert cli("lint", *host)[0] == 0
assert item_id in cli("list", *host)[1]
read = cli("read", item_id, "--session", "s", *host)
assert "Body." in read[1]

(synced / "v3" / "items" / f"{item_id}.md").write_text(
    format_item(
        item_id,
        "test",
        "Updated item.",
        [src],
        "Body 2.",
        as_of="2026-12-13",
        recorded_at="2026-12-13T20:16:00Z",
    ),
    encoding="utf-8",
)
hook = [*host, "--no-spawn"]
event = {
    "event": "PromptSubmit",
    "agent": "claude",
    "launch": "interactive-cli",
    "session_id": "s",
    "cwd": str(ws),
    "prompt": "Next",
}
assert f"{item_id}: test | Updated item." in cli("hook", "agentkit", *hook, stdin=json.dumps(event))[1]
tr = Path("t.jsonl").resolve()
tr.write_text('{"role":"user","content":"hello"}\n', encoding="utf-8")
assert cli("nudge", "--session", "s", "--transcript", str(tr), "--reason", "x", "--no-spawn", *host)[0] == 0
assert list((state / "bookmarks").glob("*.json"))
"""


def test_non_builtin_paths_work_without_agent_runtime(tmp_path: Path) -> None:
    src = str(Path(agentkit.memory.__file__).resolve().parents[2])
    done = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": src},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_builtin_runner_names_match_agentkit() -> None:
    from agentkit import agent

    assert agentkit.memory.BUILT_IN_RUNNERS == frozenset(agent.BUILT_IN_RUNNERS)


def test_scrub_secrets_masks_literal_and_json_escaped() -> None:
    secret = 'tok"12345678\nend'
    text = f"raw={secret} escaped={json.dumps(secret)[1:-1]}"
    scrubbed = _scrub_secrets(text, [secret])
    assert "12345678" not in scrubbed


def test_parse_json_reply_shared_across_parsers() -> None:
    from agentkit.memory import _compactor_exec, _extract_validate, _write_lint
    from tools.rebuild_v3 import decompose, taxonomy

    assert _extract_validate._parse_json_reply is _parse_json_reply
    assert _write_lint._parse_json_reply is _parse_json_reply
    assert _compactor_exec._parse_json_reply is _parse_json_reply
    assert decompose._parse_json_reply is _parse_json_reply
    assert taxonomy._parse_json_reply is _parse_json_reply
    assert _strip_json_fence('  {"ok": true}  ') == '{"ok": true}'
    assert _strip_json_fence('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert _strip_json_fence("```\n[1, 2]\n```") == "[1, 2]"
    assert _strip_json_fence('```json\n{"ok": true}') == '```json\n{"ok": true}'
