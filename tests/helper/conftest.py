"""Shared boundary fixtures for agentkit helper scenario and unit tests."""

from __future__ import annotations

import json
import sys
import time
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _cli

_UNSET: Any = object()

_INBOX_SCRIPT = """import json, pathlib, sys
log_p, fail_p, args = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
text = sys.stdin.read()
if fail_p.exists():
    raw = fail_p.read_text("utf-8").strip().split()
    rem, rc = (int(raw[0]) if raw else 0), (int(raw[1]) if len(raw) > 1 else 1)
    if rem > 0:
        fail_p.unlink(missing_ok=True) if rem == 1 else fail_p.write_text(f"{rem - 1} {rc}", "utf-8")
        sys.stderr.write("simulated inbox failure\\n")
        raise SystemExit(rc)
with log_p.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"args": args, "text": text}) + "\\n")
"""


class FakeClock:
    """Deterministic wall clock patched onto stdlib time.time and time.time_ns."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = float(start)

    def time(self) -> float:
        return self.now

    def time_ns(self) -> int:
        return int(self.now * 1_000_000_000)

    def set(self, ts: float) -> float:
        self.now = float(ts)
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class FakeTree:
    """Isolated XDG config/state/data tree under tmp_path."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.home = tmp_path / "home"
        self.config_home = tmp_path / "config"
        self.state_home = tmp_path / "state"
        self.data_home = tmp_path / "data"
        self.conf_dir = self.config_home / "agentkit-helper"
        self.conf_path = self.conf_dir / "config.toml"
        self.state_root = self.state_home / "agentkit-helper"
        self._seq = 0
        for d in (self.home, self.conf_dir, self.state_root, self.data_home):
            d.mkdir(parents=True, exist_ok=True)

    def write_config(self, toml_text: str) -> Path:
        self.conf_path.write_text(toml_text, "utf-8")
        return self.conf_path

    def root_for(self, session_id: str, helper: str) -> Path:
        return self.state_root / session_id.encode("utf-8").hex() / helper

    def enqueue(
        self,
        session_id: str,
        helper: str,
        event: Mapping[str, Any],
        *,
        name: str | None = None,
    ) -> Path:
        if name is None:
            self._seq += 1
            name = f"{self._seq:04d}.json"
        return self.enqueue_raw(session_id, helper, json.dumps(dict(event)), name=name)

    def enqueue_raw(self, session_id: str, helper: str, raw: str, *, name: str) -> Path:
        q = self.root_for(session_id, helper) / "queue"
        q.mkdir(parents=True, exist_ok=True)
        path = q / name
        path.write_text(raw, "utf-8")
        return path

    @staticmethod
    def _encode_lines(entries: Sequence[str | Mapping[str, Any]]) -> str:
        rows = [
            json.dumps(
                {"role": "user", "content": e} if isinstance(e, str) else dict(e)
            )
            for e in entries
        ]
        return "".join(f"{r}\n" for r in rows)

    def write_transcript(
        self, name: str, entries: Sequence[str | Mapping[str, Any]]
    ) -> Path:
        path = self.tmp / name
        path.write_text(self._encode_lines(entries), "utf-8")
        return path

    def append_transcript(
        self, path: Path, entries: Sequence[str | Mapping[str, Any]]
    ) -> Path:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(self._encode_lines(entries))
        return path

    def read_state(self, root: Path) -> dict[str, Any] | None:
        sf = root / "state.json"
        return json.loads(sf.read_text("utf-8")) if sf.is_file() else None

    def write_state(self, root: Path, state: Mapping[str, Any]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "state.json").write_text(json.dumps(dict(state)), "utf-8")

    def _q_glob(self, root: Path, pat: str) -> list[str]:
        q = root / "queue"
        return sorted(p.name for p in q.glob(pat)) if q.is_dir() else []

    def queue_files(self, root: Path) -> list[str]:
        return self._q_glob(root, "*.json")

    def dead_files(self, root: Path) -> list[str]:
        return self._q_glob(root, "*.dead")

    def read_telemetry(self) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for p in sorted(self.state_root.glob("concurrency*.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def make_script(self, name: str, body: str) -> Path:
        path = self.tmp / name
        path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        path.chmod(0o755)
        return path

    @staticmethod
    def event(**overrides: Any) -> dict[str, Any]:
        return {
            "event": "Stop",
            "agent": "claude",
            "launch": (
                "interactive-cli" if overrides.get("transcript_path") else "t3-thread"
            ),
            "session_id": "sess-1",
            "cwd": "/work",
            **overrides,
        }

    @staticmethod
    def conf(
        plugins: Mapping[str, str],
        *,
        workspace: str = "empty",
        launches: list[str] | None = None,
        when: list[dict[str, Any]] | None = None,
        inbox_cmd: list[str] | None = None,
        helper: str = "light",
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "helper": {
                helper: {
                    "workspace": workspace,
                    "launch": {"model": "m"},
                    "launches": launches or ["interactive-cli", "t3-thread"],
                    "when": when or [{"events": ["Stop"]}],
                }
            },
            "plugin": {k: {"entry": v, "helper": helper} for k, v in plugins.items()},
        }
        if inbox_cmd is not None:
            out["inbox_cmd"] = list(inbox_cmd)
        return out


class FakeAgent:
    """Fake launcher for agentkit.agent."""

    def __init__(self) -> None:
        self._turn_steps: list[dict[str, Any]] = []
        self._run_steps: list[dict[str, Any]] = []
        self._sid_seq = 0
        self.session_turns: list[dict[str, Any]] = []
        self.session_cwds: list[Path] = []
        self.runs: list[dict[str, Any]] = []
        self.module = self._build_module()

    def _next_sid(self) -> str:
        self._sid_seq += 1
        return f"native-{self._sid_seq}"

    def add_turn(
        self,
        reply: str = "",
        *,
        status: str = "ok",
        next_sid: Any = _UNSET,
        context_tokens: int | None = 100,
        cache_read_tokens: int | None = 0,
        error_kind: str | None = None,
        raise_exc: Exception | None = None,
        duration_ms: int | None = None,
        on_turn: Callable[[], None] | None = None,
    ) -> None:
        step: dict[str, Any] = {
            "reply": reply,
            "status": status,
            "context_tokens": context_tokens,
            "cache_read_tokens": cache_read_tokens,
            "error_kind": error_kind,
            "raise_exc": raise_exc,
            "duration_ms": duration_ms,
            "on_turn": on_turn,
        }
        if next_sid is not _UNSET:
            step["next_sid"] = next_sid
        self._turn_steps.append(step)

    def add_run(
        self,
        reply: str = "",
        *,
        status: str = "ok",
        error_kind: str | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._run_steps.append(
            {
                "reply": reply,
                "status": status,
                "error_kind": error_kind,
                "raise_exc": raise_exc,
            }
        )

    def _build_module(self) -> types.ModuleType:
        import agentkit.agent as real_agentkit

        agent = self
        mod: Any = types.ModuleType("agentkit.agent")
        mod.decode_transcript_bytes = real_agentkit.decode_transcript_bytes
        mod.estimate_event_work_tokens = real_agentkit.estimate_event_work_tokens
        mod.render_session_view = real_agentkit.render_session_view

        class HostWorkspace:
            def __init__(self, cwd: Path, writable: bool) -> None:
                self.cwd, self.writable = Path(cwd), writable

        class McpServer:
            def __init__(self, command: list[str], env: dict[str, str]) -> None:
                self.command, self.env = list(command), dict(env)

        class AllowlistTools:
            def __init__(
                self,
                mcp_servers: dict[str, Any],
                allowed_mcp_tools: Sequence[str],
                allow_readonly_builtins: bool,
            ) -> None:
                self.mcp_servers = dict(mcp_servers)
                self.allowed_mcp_tools = tuple(allowed_mcp_tools)
                self.allow_readonly_builtins = allow_readonly_builtins

        class LaunchConfig:
            def __init__(self, **kw: Any) -> None:
                self.kw = dict(kw)

        class Session:
            def __init__(
                self,
                config: LaunchConfig,
                workspace: HostWorkspace,
                tools: AllowlistTools,
                *,
                resume_id: str | None = None,
                source: str = "",
                store_prompt: bool = True,
                prior_context_tokens: int = 0,
                lane: str | None = None,
                expire_idle: bool = False,
            ) -> None:
                self._config, self._workspace, self._tools = config, workspace, tools
                self._source, self._store_prompt = source, store_prompt
                self._prior_context_tokens = prior_context_tokens
                self._lane = lane
                self.session_id = resume_id
                agent.session_cwds.append(workspace.cwd)

            def turn(self, prompt: str) -> SimpleNamespace:
                step = agent._turn_steps.pop(0) if agent._turn_steps else {}
                agent.session_turns.append(
                    {
                        "resume_id": self.session_id,
                        "prompt": prompt,
                        "launch": dict(self._config.kw),
                        "tools": list(self._tools.allowed_mcp_tools),
                        "read_files": self._tools.allow_readonly_builtins,
                        "prior_context_tokens": self._prior_context_tokens,
                        "source": self._source,
                        "store_prompt": self._store_prompt,
                    }
                )
                if (cb := step.get("on_turn")) is not None:
                    cb()
                if (exc := step.get("raise_exc")) is not None:
                    raise exc
                if "next_sid" in step:
                    self.session_id = step["next_sid"]
                elif self.session_id is None:
                    self.session_id = agent._next_sid()
                usage = SimpleNamespace(
                    context_tokens=step.get("context_tokens", 100),
                    cache_read_tokens=step.get("cache_read_tokens", 0),
                )
                rec_kw: dict[str, Any] = {
                    "status": step.get("status", "ok"),
                    "reply": step.get("reply", ""),
                    "error_kind": step.get("error_kind"),
                    "usage": usage,
                }
                if step.get("duration_ms") is not None:
                    rec_kw["duration_ms"] = step["duration_ms"]
                return SimpleNamespace(record=SimpleNamespace(**rec_kw))

        def run(
            prompt: str,
            *,
            config: LaunchConfig,
            workspace: HostWorkspace,
            tools: AllowlistTools,
            source: str = "",
            store_prompt: bool = True,
            system_prompt: str | None = None,
        ) -> SimpleNamespace:
            step = agent._run_steps.pop(0) if agent._run_steps else {}
            agent.runs.append(
                {
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "launch": dict(config.kw),
                    "tools": list(tools.allowed_mcp_tools),
                    "read_files": tools.allow_readonly_builtins,
                    "source": source,
                    "store_prompt": store_prompt,
                }
            )
            if (exc := step.get("raise_exc")) is not None:
                raise exc
            return SimpleNamespace(
                record=SimpleNamespace(
                    status=step.get("status", "ok"),
                    reply=step.get("reply", ""),
                    error_kind=step.get("error_kind"),
                )
            )

        for cls in (
            HostWorkspace,
            McpServer,
            AllowlistTools,
            LaunchConfig,
            Session,
            run,
        ):
            setattr(mod, cls.__name__, cls)
        return mod


class FakeSpawner:
    """Records worker spawn requests without invoking systemd-run or Popen."""

    def __init__(self) -> None:
        self.calls: list[tuple[Path, tuple[str, ...]]] = []

    @property
    def roots(self) -> list[Path]:
        return [root for root, _ in self.calls]

    def __call__(self, root: Path, *, extra_env: Iterable[str] = ()) -> None:
        self.calls.append((root, tuple(extra_env)))


class FakeInbox:
    """Real subprocess inbox_cmd target recording argv and stdin."""

    def __init__(self, tmp_path: Path) -> None:
        self._script = tmp_path / "_fake_inbox.py"
        self._log = tmp_path / "_fake_inbox.jsonl"
        self._fail = tmp_path / "_fake_inbox_fail"
        self._script.write_text(_INBOX_SCRIPT, encoding="utf-8")
        self.cmd = [
            sys.executable,
            str(self._script),
            str(self._log),
            str(self._fail),
        ]

    def fail_next(self, count: int = 1, rc: int = 1) -> None:
        self._fail.write_text(f"{count} {rc}", encoding="utf-8")

    def records(self) -> list[dict[str, Any]]:
        if not self._log.is_file():
            return []
        return [
            json.loads(line)
            for line in self._log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def texts(self) -> list[str]:
        return [r["text"] for r in self.records()]


class PluginRegistry:
    """Registers in-memory Plugin objects in sys.modules for config.toml entry."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._mp = monkeypatch
        self._seq = 0

    def register(self, plugin_obj: Plugin, *, name: str | None = None) -> str:
        self._seq += 1
        mod_name = name or f"_agentkit_helper_test_plugin_{self._seq}"
        mod: Any = types.ModuleType(mod_name)
        mod.PLUGIN = plugin_obj
        self._mp.setitem(sys.modules, mod_name, mod)
        return mod_name


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    c = FakeClock()
    monkeypatch.setattr(time, "time", c.time)
    monkeypatch.setattr(time, "time_ns", c.time_ns)
    return c


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeTree:
    t = FakeTree(tmp_path)
    monkeypatch.setenv("HOME", str(t.home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(t.config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(t.state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(t.data_home))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)
    return t


@pytest.fixture
def fake_agent(monkeypatch: pytest.MonkeyPatch) -> FakeAgent:
    agent = FakeAgent()
    monkeypatch.setattr("agentkit.agent", agent.module)
    return agent


@pytest.fixture
def spawner(monkeypatch: pytest.MonkeyPatch) -> FakeSpawner:
    sp = FakeSpawner()
    monkeypatch.setattr(_cli, "spawn", sp)
    return sp


@pytest.fixture
def inbox(tmp_path: Path) -> FakeInbox:
    return FakeInbox(tmp_path)


@pytest.fixture
def plugin(monkeypatch: pytest.MonkeyPatch) -> PluginRegistry:
    return PluginRegistry(monkeypatch)
