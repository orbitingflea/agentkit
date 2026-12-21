"""Unit tests for the zero-project `agentkit` hook adapter, replay, and write guard."""

from __future__ import annotations

import functools
import io
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    DEFAULT_NUDGE_LAUNCHES,
    ORGANIZER_ENV_VAR,
    ORGANIZER_PROMPT_PREFIX,
    HostPaths,
    Pool,
    StoreLayout,
    format_item,
    git_worktree_main_root,
    handle_agentkit_hook_payload,
    init_v3_pool,
    is_organizer_payload,
    load_host_paths,
    load_session_context,
    read_item,
)
from agentkit.memory._bookmarks import iter_bookmarks
from agentkit.memory._cli import main as cli_main
from tests.memory.conftest import record_injected

_REPO_ROOT = Path(__file__).resolve().parents[2]
S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
L1 = "l-03k9ma10001"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _seed(pool_root: Path, item_id: str, summary: str, body: str) -> Path:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(
        format_item(
            item_id, "test", summary, [SRC], body, as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    return path


def _transcript(path: Path) -> Path:
    path.write_text("{}\n", encoding="utf-8")
    return path


def _pending(state: Path) -> list[dict[str, Any]]:
    return [
        {
            "transcripts": [bm.target.origin],
            "reason": bm.reason,
            "force_extract": bm.force_extract,
            "stop_at": bm.stop_at,
        }
        for _, _, bm in iter_bookmarks(state)
    ]


def _stop_skips(events_file: Path, detail: str) -> set[str]:
    lines = events_file.read_text(encoding="utf-8").splitlines()
    return {
        e["session"]
        for e in map(json.loads, lines)
        if (e["event"], e["status"], e["detail"]) == ("hook_stop", "skipped", detail)
    }


def _any(
    paths: HostPaths,
    event: str,
    session: str,
    *,
    agent: str = "claude",
    launch: str = "interactive-cli",
    **fields: Any,
) -> dict[str, Any] | None:
    payload = {
        "event": event,
        "agent": agent,
        "launch": launch,
        "session_id": session,
        **fields,
    }
    return handle_agentkit_hook_payload(payload, paths, spawn_on_stop=False)


def _stop(paths: HostPaths, session: str, **fields: Any) -> dict[str, Any] | None:
    done: dict[str, Any] = {"last_assistant_message": "done", "stop_hook_active": False}
    return _any(paths, "Stop", session, **{**done, **fields})


def _context(reply: dict[str, Any] | None) -> str:
    assert reply is not None
    return reply["context"]


@dataclass(frozen=True)
class _Env:
    synced: Path
    local: Path
    state: Path
    ws: Path
    paths: HostPaths


@pytest.fixture
def env(tmp_path: Path) -> _Env:
    synced, local = tmp_path / "synced", tmp_path / "local"
    state, ws = tmp_path / "state", tmp_path / "ws"
    ws.mkdir()
    _seed(synced, S1, "Synced retries.", "Use backoff.")
    _seed(local, L1, "Local tool.", "Runs at ~/bin.")
    paths = HostPaths(layout=StoreLayout(synced=synced, local=local), state_dir=state)
    return _Env(synced, local, state, ws, paths)


@pytest.mark.parametrize("agent", ["claude", "codex", "agy"])
def test_agentkit_lifecycle_freshness_replay_and_stop(
    env: _Env, tmp_path: Path, agent: str
) -> None:
    assert env.paths.launches == DEFAULT_NUDGE_LAUNCHES
    session = f"{agent}-sess-1"
    transcript = _transcript(tmp_path / f"{agent}.jsonl")
    call = functools.partial(
        _any, env.paths, session=session, agent=agent, cwd=str(env.ws)
    )

    assert call("SessionStart", transcript_path=str(transcript)) is None
    assert call("PromptSubmit", transcript_path=str(transcript), prompt="Fix") is None
    assert load_session_context(session, state_dir=env.state).target == (
        FileSessionTarget.from_input(transcript)
    )

    record_injected(env.state, session, [S1, L1])
    read_item(env.synced, env.local, S1, session=session, state_dir=env.state)

    _seed(env.synced, S1, "Synced retries v2.", "Use jittered backoff.")
    notice = _context(call("PromptSubmit", prompt="Next"))
    assert f"- {S1}: test | Synced retries v2." in notice
    assert f"--session {session}" in notice
    assert call("PromptSubmit", prompt="Again") is None

    compact = _context(call("PostCompact"))
    assert f"- {S1} [new 2026-12-13]: test | Synced retries v2." in compact
    assert f"- {L1} [new 2026-12-13]: test | Local tool." in compact

    assert _stop(env.paths, session, agent=agent, cwd=str(env.ws)) is None
    assert [q["transcripts"] for q in _pending(env.state)] == [
        [str(transcript.resolve())]
    ]


@pytest.mark.parametrize(
    "launch, active",
    [
        ("subagent", False),
        ("t3-delegate", False),
        ("headless-cli", False),
        ("t3-thread", True),
    ],
)
def test_stop_skips_ineligible_launches(
    env: _Env, tmp_path: Path, launch: str, active: bool
) -> None:
    transcript = _transcript(tmp_path / "t.jsonl")
    reply = _stop(
        env.paths,
        "s-1",
        launch=launch,
        stop_hook_active=active,
        transcript_path=str(transcript),
        cwd=str(env.ws),
    )
    assert reply is None
    assert not (env.state / "bookmarks").exists()


def test_custom_extractor_launches_in_host_toml_enable_t3_delegate(
    env: _Env, tmp_path: Path
) -> None:
    host_file = tmp_path / "host.toml"
    host_file.write_text(
        f'[paths]\nsynced = "{env.synced}"\nlocal = "{env.local}"\n'
        f'state_dir = "{env.state}"\n\n'
        '[extractor]\nlaunches = ["interactive-cli", "acp", "t3-thread", "t3-delegate"]\n',
        encoding="utf-8",
    )
    host_paths = load_host_paths(host_file)
    assert "t3-delegate" in host_paths.launches
    transcript = _transcript(tmp_path / "t.jsonl")
    _stop(
        host_paths,
        "del-1",
        launch="t3-delegate",
        t3_thread_id="thr-del-1",
        transcript_path=str(transcript),
        cwd=str(env.ws),
    )
    pending = _pending(env.state)
    assert len(pending) == 1
    assert pending[0]["transcripts"] == ["t3:thr-del-1"]


def test_automated_and_organizer_signals_suppress_lifecycle_hooks(
    env: _Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_organizer_payload({"automated": True})
    assert not is_organizer_payload({"automated": False, "cwd": str(env.ws)})
    assert is_organizer_payload({"prompt": f"{ORGANIZER_PROMPT_PREFIX} ..."})

    transcript = _transcript(tmp_path / "auto.jsonl")
    record_injected(env.state, "skip-auto", [S1])
    assert (
        _any(env.paths, "PostCompact", "skip-auto", cwd=str(env.ws), automated=True)
        is None
    )
    assert (
        _stop(
            env.paths,
            "skip-auto",
            cwd=str(env.ws),
            transcript_path=str(transcript),
            automated=True,
        )
        is None
    )
    assert not (env.state / "bookmarks").exists()

    monkeypatch.setenv(ORGANIZER_ENV_VAR, "1")
    assert is_organizer_payload({"cwd": str(env.ws)})
    record_injected(env.state, "skip-s1", [S1])
    assert _any(env.paths, "PostCompact", "skip-s1", cwd=str(env.ws)) is None

    monkeypatch.setenv(ORGANIZER_ENV_VAR, "0")
    assert not is_organizer_payload({"cwd": str(env.ws)})


def test_hook_notices_include_custom_host_config(env: _Env, tmp_path: Path) -> None:
    custom_host = tmp_path / "custom dir" / "host.toml"
    session = "host-sess-1"
    record_injected(env.state, session, [S1])
    read_item(env.synced, env.local, S1, session=session, state_dir=env.state)
    _seed(env.synced, S1, "Synced retries v2.", "Use jittered backoff.")

    fresh = _context(
        handle_agentkit_hook_payload(
            {"event": "PromptSubmit", "session_id": session, "prompt": "Next"},
            env.paths,
            host_config=custom_host,
            spawn_on_stop=False,
        )
    )
    assert (
        f"agentkit memory read <id> --session {session} --host '{custom_host}'" in fresh
    )

    replayed = _context(
        handle_agentkit_hook_payload(
            {"event": "PostCompact", "session_id": session},
            env.paths,
            host_config=custom_host,
            spawn_on_stop=False,
        )
    )
    assert (
        f"agentkit memory read <id> --session {session} --host '{custom_host}'"
        in replayed
    )


def test_stop_without_transcript_and_unconfigured_store_log_diagnostics(
    env: _Env, tmp_path: Path
) -> None:
    _stop(env.paths, "missing-tr-s1", launch="interactive-cli", cwd=str(env.ws))
    assert "missing-tr-s1" in _stop_skips(
        env.state / "events.jsonl", "missing_transcript"
    )

    empty_state = tmp_path / "empty-state"
    empty_paths = HostPaths(layout=StoreLayout(), state_dir=empty_state)
    assert _stop(empty_paths, "unconf-1", launch="interactive-cli") is None
    assert _stop_skips(empty_state / "events.jsonl", "unconfigured_store") == {
        "unconf-1"
    }


def test_git_worktree_main_root_resolves_linked_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "main-repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )
    wt = tmp_path / "linked-wt"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "-b", "feat", str(wt)],
        check=True,
    )
    nested = wt / "sub" / "dir"
    nested.mkdir(parents=True)
    assert git_worktree_main_root(nested) == repo.resolve()
    assert git_worktree_main_root(repo) is None


@dataclass(frozen=True)
class _Guard:
    paths: dict[str, str]
    host_config: Path
    binary: Path

    def check(
        self, tool_class: str, *, cwd: str = "work", **fields: Any
    ) -> dict[str, Any] | None:
        payload = {
            "event": "PreTool",
            "session_id": "codex-1",
            "agent": "codex",
            "cwd": self.paths[cwd],
            "prompt": f"{ORGANIZER_PROMPT_PREFIX} ...",
            "tool_class": tool_class,
            **fields,
        }
        res = subprocess.run(
            [str(self.binary), "--host-config", str(self.host_config)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout) if res.stdout.strip() else None

    def run(self, cwd: str, command: str) -> dict[str, Any] | None:
        return self.check("shell", cwd=cwd, command=command.format(**self.paths))


@pytest.fixture
def guard(tmp_path: Path) -> _Guard:
    synced = tmp_path / "synced-mem"
    local = tmp_path / "local-mem"
    work = tmp_path / "repo"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    work.mkdir(parents=True)
    (work / "link_items").symlink_to(synced / "v3" / "items")
    host_config = tmp_path / "host.toml"
    host_config.write_text(
        f'[paths]\nsynced = "{synced}"\nlocal = "{local}"\n', encoding="utf-8"
    )
    built = _REPO_ROOT / "hooks-rs/target/release/agentkit-memory-write-guard"
    binary = built if built.is_file() else shutil.which("agentkit-memory-write-guard")
    assert binary is not None
    paths = {
        "tmp": tmp_path,
        "synced": synced,
        "local": local,
        "work": work,
        "items": synced / "v3" / "items",
        "s1": synced / "v3" / "items" / f"{S1}.md",
        "s2": synced / "v3" / "items" / f"{S2}.md",
        "l1": local / "v3" / "items" / f"{L1}.md",
    }
    return _Guard({k: str(v) for k, v in paths.items()}, host_config, Path(binary))


@pytest.mark.parametrize(
    "cwd, targets",
    [
        ("work", ["{work}/main.py", "{s1}"]),
        ("work", ["{l1}"]),
        ("synced", [f"v3/items/{S1}.md"]),
        ("work", [f"{{work}}/link_items/{S2}.md"]),
    ],
)
def test_pre_tool_blocks_live_memory_edits(
    guard: _Guard, cwd: str, targets: list[str]
) -> None:
    files = [{"file_path": t.format(**guard.paths)} for t in targets]
    reply = guard.check("edit", cwd=cwd, files=files, automated=True)
    assert reply is not None
    assert reply["decision"] == "block"
    assert "--session codex-1" in reply["reason"]
    assert "agentkit memory nudge" in reply["reason"]


def test_pre_tool_allows_edits_outside_live_memory(guard: _Guard) -> None:
    files = [{"file_path": "{work}/main.py".format(**guard.paths)}]
    assert guard.check("edit", files=files) is None


@pytest.mark.parametrize(
    "cwd, command",
    [
        ("work", "echo hi > {s1}"),
        ("work", "echo hi >>{s1}"),
        ("work", "echo hi &>{s1}"),
        ("work", "echo hi >|{s1}"),
        ("work", "echo hi <>{s1}"),
        ("work", "cat <<'EOF' > {s1}\nhello\nEOF"),
        ("work", "cat <<'EOF' | tee {s1}\nhello\nEOF"),
        ("work", "cat <<'EOF'\nbody\nEOF\nrm -f {s1}"),
        ("work", "mkdir -p {synced}/sub"),
        ("work", "rm -f {l1}"),
        ("work", "mv {s1} {work}/moved.md"),
        ("work", "cp {work}/src.md {s2}"),
        ("work", "sed -i 's/a/b/' {l1}"),
        ("items", f"touch {S2}.md"),
    ],
)
def test_pre_tool_shell_guard_blocks_live_writes(
    guard: _Guard, cwd: str, command: str
) -> None:
    reply = guard.run(cwd, command)
    assert reply is not None and reply["decision"] == "block"


@pytest.mark.parametrize(
    "cwd, command",
    [
        ("work", "cat {s1} 2>&1"),
        ("work", "cat {s1} > {work}/copy.md"),
        ("work", "cp {s1} {work}/backup.md"),
        ("work", "tee {work}/out.md < {s1}"),
        ("work", "# echo hi > {s1}"),
        ("work", 'echo --msg="a; rm -f {s1}"'),
        ("work", "agentkit memory lint --synced {synced}"),
        ("items", f"cat {S1}.md >/dev/null 2>&1"),
        ("items", "rm -f $TMPDIR/tmp.txt"),
    ],
)
def test_pre_tool_shell_guard_allows_safe_commands(
    guard: _Guard, cwd: str, command: str
) -> None:
    assert guard.run(cwd, command) is None


def test_cli_hook_agentkit_stdio_reads_host_toml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def run(stdin: str, *args: str) -> str:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        assert cli_main(["hook", "agentkit", *args]) == 0
        return capsys.readouterr().out

    assert run("{bad", "--host", str(tmp_path / "missing.toml")) == ""

    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    stop_event = {
        "event": "Stop",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "bad-cfg-1",
        "stop_hook_active": False,
    }
    assert run(json.dumps(stop_event), "--host", str(tmp_path / "missing.toml")) == ""
    events = xdg_state / "agentkit-memory" / "events.jsonl"
    assert "bad-cfg-1" in _stop_skips(events, "missing_or_invalid_config")

    synced, state = tmp_path / "synced", tmp_path / "state"
    _seed(synced, S1, "Default host config.", "Works.")
    xdg = tmp_path / "xdg"
    (xdg / "agentkit-memory").mkdir(parents=True)
    (xdg / "agentkit-memory" / "host.toml").write_text(
        f'[host]\nid = "h1"\ntag = "a1"\n[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    record_injected(state, "cli-s1", [S1])

    event = {
        "event": "PostCompact",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "cli-s1",
    }
    reply = json.loads(run(json.dumps(event), "--no-spawn"))
    assert f"- {S1} [new 2026-12-13]: test | Default host config." in reply["context"]


def test_agentkit_rule_files_and_shared_skill() -> None:
    def rule(name: str) -> dict[str, Any]:
        path = _REPO_ROOT / "src" / "agentkit" / "assets" / "memory" / "hooks" / name
        return json.loads(path.read_text(encoding="utf-8"))

    lifecycle = rule("agentkit-memory-lifecycle.json")
    assert lifecycle["events"] == ["PromptSubmit", "PostCompact", "Stop"]
    assert lifecycle["automated"] is False
    assert lifecycle["command"] == ["agentkit", "memory", "hook", "agentkit"]
    assert "toolClasses" not in lifecycle

    guard = rule("agentkit-memory-write-guard.json")
    assert guard["events"] == ["PreTool"]
    assert guard["toolClasses"] == ["edit", "shell"]
    assert guard["command"] == ["agentkit-memory-write-guard"]
    assert "automated" not in guard
