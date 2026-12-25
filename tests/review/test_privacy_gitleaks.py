"""Tests for the gitleaks pre-scan of the privacy check."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import ConfigError, GitTarget, PathTarget, privacy_check
from agentkit.review._config import load_host_config
from agentkit.review._gitleaks import scan_gitleaks
from agentkit.review._workflow.privacy import _policy_for_slug
from agentkit.review._workflow.privacy_regex import (
    extract_added_diff,
    workspace_texts,
)
from agentkit.review._workspace import freeze_workspace

STUB = """\
import json, os, pathlib, sys
assert not [k for k in os.environ if k.startswith("GITLEAKS_")]
assert "--ignore-gitleaks-allow" in sys.argv
json.dump(
    [
        {"RuleID": "stub-rule", "File": str(p)}
        for p in pathlib.Path(".").rglob("*")
        if p.is_file() and "LEAKED" in p.read_text()
    ],
    sys.stdout,
)
"""
CONFIG = (
    "[privacy_check]\n"
    'mode = "inline"\n'
    'classifier = "fast"\n'
    "gitleaks = true\n"
    "[[privacy_check.regex_rules]]\n"
    'name = "word"\n'
    'pattern = "LEAKED"\n'
)
FAKE_TOKEN = "ghp_" + "x7Kq2ZpW9rTb4LmN8vCs1YdF5gHj3QaEu6Ro"

needs_gitleaks = pytest.mark.skipif(
    shutil.which("gitleaks") is None, reason="needs gitleaks on PATH"
)


@pytest.fixture
def stub_gitleaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "gitleaks"
    exe.write_text(f"#!{sys.executable}\n{STUB}", encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.setenv("GITLEAKS_CONFIG", "/nonexistent.toml")
    return exe


def test_gitleaks_runs_beside_regex_and_before_the_classifier(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any, stub_gitleaks: Path
) -> None:
    repo = git_repo.path
    (repo / "app.py").write_text("old = 'LEAKED'\n", encoding="utf-8")
    base = git_repo.commit("init")
    (repo / "app.py").write_text("new = 1\n", encoding="utf-8")
    clean = git_repo.commit("clean")
    (repo / "app.py").write_text("new = 'LEAKED'\n", encoding="utf-8")
    (repo / f"{'文' * 60}.md").write_text("LEAKED\n", encoding="utf-8")
    leaky = git_repo.commit("add value")
    host_toml = host_config_writer.privacy(extra_toml=CONFIG)
    runner = scripted_runner(by_seat={"fast": {"choice": "clean", "reason": "ok"}})

    def check(old: str, new: str) -> Any:
        return privacy_check(
            GitTarget(repo=repo, base=old, head=new),
            host_config=host_toml,
            runner_override=runner.override(),
        )

    assert check(base, clean).choice == "clean"
    assert len(runner.requests) == 1

    blocked = check(clean, leaky)
    assert blocked.choice == "leak"
    assert blocked.ballots == {"regex": "leak", "gitleaks": "leak"}
    assert "diff:word" in blocked.reason and "diff:stub-rule" in blocked.reason
    assert len(runner.requests) == 1


def test_gitleaks_failure_stops_the_check(
    tmp_path: Path,
    host_config_writer: Any,
    scripted_runner: Any,
    stub_gitleaks: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "a.txt").write_text("harmless\n", encoding="utf-8")
    host_toml = host_config_writer.privacy(extra_toml=CONFIG)
    runner = scripted_runner(by_seat={"fast": {"choice": "clean", "reason": "ok"}})

    def check() -> None:
        privacy_check(
            PathTarget(payload),
            host_config=host_toml,
            runner_override=runner.override(),
        )

    stub_gitleaks.write_text("#!/bin/sh\necho broken >&2\nexit 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="exit code 1: broken"):
        check()
    stub_gitleaks.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="needs gitleaks 8.24"):
        check()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(ConfigError, match="No such file"):
        check()
    assert runner.requests == []


def test_patch_files_are_scanned_by_changed_file_inside_the_scan_folder(
    tmp_path: Path, stub_gitleaks: Path
) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    outside = tmp_path / "outside"
    names = ("go.sum", "../../../../outside", str(outside), "x" * 300)
    raw_patch = "".join(
        f"diff --git a/{n} b/{n}\nnew file mode 100644\n--- /dev/null\n+++ b/{n}\n"
        f"@@ -0,0 +1 @@\n+added {i}\n"
        for i, n in enumerate(names)
    )
    (payload / "diff.patch").write_text(extract_added_diff(raw_patch), encoding="utf-8")
    with freeze_workspace(PathTarget(payload), staging_dir=tmp_path / "stage") as ws:
        texts = workspace_texts(ws, whole_patches=False)
    assert [(t.path, t.text) for t in texts if t.scope == "file"] == [
        (n, f"added {i}") for i, n in enumerate(names)
    ]
    assert scan_gitleaks(texts, scratch_dir=tmp_path / "scratch") == ()
    assert not outside.exists()


def test_gitleaks_setting_changes_the_policy_digest(host_config_writer: Any) -> None:
    on = load_host_config(host_config_writer.privacy(extra_toml=CONFIG))
    off = load_host_config(
        host_config_writer.privacy(
            extra_toml=CONFIG.replace("gitleaks = true", "gitleaks = false")
        )
    )
    assert _policy_for_slug(on, None)[1] != _policy_for_slug(off, None)[1]


@needs_gitleaks
def test_real_gitleaks_ignores_overrides_from_the_scanned_input(tmp_path: Path) -> None:
    line = f'token = "{FAKE_TOKEN}"  # gitleaks:allow\n'
    allow_all = "[allowlist]\npaths = ['''.*''']\n"
    hits = scan_gitleaks(
        [
            ("diff", ".gitleaks.toml", allow_all),
            ("diff", "src/app.py", line),
            ("commit", "commits.txt", "fix: harmless subject"),
        ],
        scratch_dir=tmp_path,
    )
    assert hits == ("diff:github-pat",)
    assert scan_gitleaks([("diff", "go.sum", line)], scratch_dir=tmp_path) == ()
    assert list(tmp_path.iterdir()) == []
