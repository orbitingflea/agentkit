"""Shared behavioral test helpers and fixtures for agentkit.review."""

from __future__ import annotations

import atexit
import functools
import json
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import (
    BUILT_IN_RUNNERS,
    GitTarget,
    RunnerFn,
    SeatRequest,
    SeatResult,
)
from agentkit.review._git import clean_env

SAMPLE_PROJECT = (
    '[code_review]\nrules = ["rules.md"]\nvote_quantile = 0\n'
    'verdicts = ["drop", "nit", "important"]\nblocking = ["important"]\ndrop_verdict = "drop"\n'
    '[classifiers.risk]\nrules = ["risk.md"]\nquestion = "Should this merge?"\n'
    'choices = [{name = "merge", meaning = "low risk"}, {name = "hold", meaning = "needs review"}]\n'
)
SAMPLE_PROFILES_2: dict[str, tuple[str, str]] = {
    "a": ("fake", "m1"),
    "b": ("fake", "m2"),
}
SAMPLE_PROFILES_3: dict[str, tuple[str, str]] = {
    **SAMPLE_PROFILES_2,
    "c": ("fake", "m3"),
}
SAMPLE_PANEL: dict[str, object] = {
    "finders": ["a", "b"],
    "deduper": "a",
    "voters": ["a", "b"],
    "classifier": "a",
}

ReplyItem = SeatResult | str | Mapping[str, object]
ReplyStep = ReplyItem | Callable[[SeatRequest], ReplyItem]
ReplySpec = ReplyStep | Sequence[ReplyStep]


@functools.cache
def _template_dir() -> Path:
    root = Path(tempfile.mkdtemp(prefix="agentkit-review-tpl-"))
    atexit.register(shutil.rmtree, root, True)
    return root


@functools.cache
def _empty_template() -> Path:
    path = _template_dir() / "empty"
    path.mkdir(parents=True, exist_ok=True)
    repo = GitRepo(path=path)
    repo.git("init", "-q", "-b", "main")
    repo.git("config", "user.name", "T")
    repo.git("config", "user.email", "t@example.invalid")
    return path


@functools.cache
def _sample_template() -> Path:
    path = _template_dir() / "sample"
    shutil.copytree(_empty_template(), path)
    repo = GitRepo(path=path)
    repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "risk.md": "RISK_RULE_TEXT\n",
            "agentkit.review.toml": SAMPLE_PROJECT,
            "hello.py": "def f():\n    return 1\n",
        },
    )
    repo.branch("feat")
    repo.commit("change", files={"hello.py": "def f():\n    return 2\n"})
    return path


@dataclass(frozen=True, slots=True)
class GitRepo:
    """Minimal git repository builder for behavioral tests."""

    path: Path
    SAMPLE_PROJECT = SAMPLE_PROJECT

    @classmethod
    def init(cls, path: Path) -> GitRepo:
        shutil.copytree(_empty_template(), path, dirs_exist_ok=True)
        return cls(path=path)

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.path), *args],
            env=clean_env(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def write(self, rel_path: str | Path, content: str | bytes) -> Path:
        target = self.path / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        return target

    def commit(
        self, message: str = "commit", *, files: Mapping[str, str | bytes] | None = None
    ) -> str:
        for rel_path, content in (files or {}).items():
            self.write(rel_path, content)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.head_sha()

    def branch(self, name: str) -> None:
        self.git("checkout", "-q", "-b", name)

    def checkout(self, ref: str) -> None:
        self.git("checkout", "-q", ref)

    def head_sha(self) -> str:
        return self.git("rev-parse", "HEAD").strip()

    def target(self, base: str = "main", head: str = "feat") -> GitTarget:
        return GitTarget(repo=self.path, base=base, head=head)

    def seed_sample(self, project_toml: str = SAMPLE_PROJECT) -> Path:
        if (
            project_toml == SAMPLE_PROJECT
            and not (self.path / ".git" / "refs" / "heads" / "main").exists()
            and [p.name for p in self.path.iterdir()] == [".git"]
        ):
            shutil.rmtree(self.path)
            shutil.copytree(_sample_template(), self.path)
            return self.path
        self.commit(
            "base",
            files={
                "rules.md": "No bugs.\n",
                "risk.md": "RISK_RULE_TEXT\n",
                "agentkit.review.toml": project_toml,
                "hello.py": "def f():\n    return 1\n",
            },
        )
        self.branch("feat")
        self.commit("change", files={"hello.py": "def f():\n    return 2\n"})
        return self.path


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (Path, str)):
        return json.dumps(str(value))
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"unsupported TOML test value: {type(value).__name__}")


def _write_table(lines: list[str], header: str, values: Mapping[str, object]) -> None:
    lines.append(f"[{header}]")
    lines.extend(f"{key} = {_toml_value(val)}" for key, val in values.items())


def _store_spec(spec: ReplySpec) -> ReplyStep | list[ReplyStep]:
    return (
        spec
        if callable(spec) or isinstance(spec, (SeatResult, str, Mapping))
        else list(spec)
    )


class ScriptedRunner:
    """Thread-safe scripted seat runner for behavioral tests via runner_override."""

    def __init__(
        self,
        replies: ReplySpec | None = None,
        *,
        by_stage: Mapping[str, ReplySpec] | None = None,
        by_seat: Mapping[str, ReplySpec] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._requests: list[SeatRequest] = []
        self._replies = None if replies is None else _store_spec(replies)
        self._by_stage = {k: _store_spec(v) for k, v in (by_stage or {}).items()}
        self._by_seat = {k: _store_spec(v) for k, v in (by_seat or {}).items()}

    @property
    def requests(self) -> list[SeatRequest]:
        with self._lock:
            return list(self._requests)

    @property
    def prompts(self) -> list[str]:
        return [req.prompt for req in self.requests]

    def override(self, name: str = "fake") -> dict[str, RunnerFn]:
        return {name: self}

    @staticmethod
    def finding_lines(prompt: str) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in prompt.splitlines() if ln.startswith('{"id":')]

    def _take(self, entry: ReplyStep | list[ReplyStep], label: str) -> ReplyStep:
        if isinstance(entry, list):
            if entry:
                return entry.pop(0)
            raise AssertionError(f"no scripted reply remaining for {label}")
        return entry

    def __call__(self, req: SeatRequest) -> SeatResult:
        with self._lock:
            self._requests.append(req)
            seat = req.seat.name
            stage = next(
                (
                    s
                    for marker, s in (
                        ("Report only problems", "find"),
                        ("Group duplicate findings", "dedupe"),
                        ("Return one JSON object giving one ballot", "vote"),
                        ("## Allowed choices", "classify"),
                    )
                    if marker in req.prompt
                ),
                "unknown",
            )
            if seat in self._by_seat:
                chosen = self._take(self._by_seat[seat], f"seat {seat!r}")
            elif stage in self._by_stage:
                chosen = self._take(self._by_stage[stage], f"stage {stage!r}")
            elif self._replies is not None:
                chosen = self._take(
                    self._replies, f"seat={seat!r} attempt={req.attempt}"
                )
            else:
                raise AssertionError(
                    f"no scripted reply for seat={seat!r} stage={stage!r}"
                )
        outcome = chosen(req) if callable(chosen) else chosen
        if isinstance(outcome, SeatResult):
            return outcome
        return SeatResult(
            reply=outcome if isinstance(outcome, str) else json.dumps(dict(outcome))
        )


@dataclass(frozen=True, slots=True)
class HostConfigWriter:
    """Fixture helper that writes host.toml files under tmp_path."""

    root: Path
    PROFILES_3 = SAMPLE_PROFILES_3
    PANEL = SAMPLE_PANEL

    def sample(
        self,
        name: str = "host.toml",
        *,
        profiles: Mapping[str, tuple[str, str]] | None = None,
        panel: Mapping[str, object] | None = None,
        **kw: Any,
    ) -> Path:
        return self(
            name,
            profiles=SAMPLE_PROFILES_2 if profiles is None else profiles,
            panel=SAMPLE_PANEL if panel is None else panel,
            **kw,
        )

    def privacy(self, name: str = "host.toml", **kw: Any) -> Path:
        """Write a host config that has a fast and two strong privacy profiles."""
        return self(
            name,
            profiles={
                "fast": ("fake", "m-fast"),
                "strong": ("fake", "m-strong"),
                "alt": ("fake", "m-alt"),
            },
            panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
            **kw,
        )

    def write_plugin(self, name: str, body: str) -> Path:
        path = self.root / name
        path.write_text(
            f"from agentkit.review import SeatResult\n{body}\n", encoding="utf-8"
        )
        return path

    def __call__(
        self,
        name: str = "host.toml",
        *,
        runs_database: Path | None = None,
        calls_database: Path | None = None,
        profiles: Mapping[str, tuple[str, str]] | None = None,
        panel: Mapping[str, object] | None = None,
        retries: Sequence[float] | None = (0.0, 0.0),
        limits: Mapping[str, object] | None = None,
        runners: Mapping[str, tuple[Path, str]] | None = None,
        extra_rules: Sequence[str | Path] = (),
        privacy_rules: Sequence[str | Path] = (),
        sandbox: bool | str | None = None,
        extra_toml: str = "",
    ) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if limits is None:
            limits = {"staging_dir": "/tmp"}
        lines = [
            f"runs_database = {_toml_value(False if runs_database is None else runs_database)}",
            f"calls_database = {_toml_value(False if calls_database is None else calls_database)}",
        ]
        if sandbox is not None:
            lines.append(f"sandbox = {_toml_value(sandbox)}")
        if extra_rules:
            lines.append(f"extra_rules = {_toml_value([str(i) for i in extra_rules])}")
        if limits:
            entries = ", ".join(f"{k} = {_toml_value(v)}" for k, v in limits.items())
            lines.append(f"limits = {{{entries}}}")
        if retries is not None:
            _write_table(lines, "retries", {"waits_seconds": list(retries)})

        runner_map = dict(runners or {})
        for rname, _model in (profiles or {}).values():
            if rname not in BUILT_IN_RUNNERS and rname not in runner_map:
                dummy = path.parent / f"dummy_{rname}_runner.py"
                if not dummy.exists():
                    dummy.write_text(
                        "from agentkit.review import SeatResult\n"
                        "def call(req): return SeatResult(reply='{}')\n",
                        encoding="utf-8",
                    )
                runner_map[rname] = (dummy, "call")

        for rname, (runner_file, func) in runner_map.items():
            _write_table(lines, f"runners.{rname}", {"file": runner_file, "func": func})
        for pname, (rname, model) in (profiles or {}).items():
            pkey = pname if pname.isidentifier() else json.dumps(pname)
            _write_table(lines, f"profiles.{pkey}", {"runner": rname, "model": model})
        if panel is not None:
            _write_table(lines, "panel", panel)
        if privacy_rules:
            _write_table(
                lines, "privacy_check", {"rules": [str(i) for i in privacy_rules]}
            )
        text = "\n".join(lines) + "\n"
        if extra_toml:
            text += extra_toml if extra_toml.endswith("\n") else extra_toml + "\n"
        path.write_text(text, encoding="utf-8")
        return path


@pytest.fixture(autouse=True)
def _clear_launch_hook_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)


@pytest.fixture(autouse=True)
def _isolate_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agentkit._issue_tracker._open._base_dir", lambda *_: tmp_path / "issues"
    )


@pytest.fixture
def git_repo(tmp_path: Path) -> GitRepo:
    return GitRepo.init(tmp_path / "repo")


@pytest.fixture
def host_config_writer(tmp_path: Path) -> HostConfigWriter:
    return HostConfigWriter(root=tmp_path)


@pytest.fixture
def scripted_runner() -> type[ScriptedRunner]:
    return ScriptedRunner
