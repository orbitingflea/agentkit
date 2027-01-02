"""Tests for the gitleaks pre-scan of the privacy check."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from workspace_support import freeze_workspace

from agentkit.review import (
    Attachment,
    ConfigError,
    GitTarget,
    PathTarget,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._config import load_host_config
from agentkit.review._gitleaks import scan_gitleaks
from agentkit.review._workflow.privacy import _policy_for_slug
from agentkit.review._workflow.privacy_regex import (
    extract_added_diff,
    workspace_texts,
)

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


def test_prescan_only_repo_never_calls_the_classifier(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any, stub_gitleaks: Path
) -> None:
    (tmp_path / "secrets.md").write_text("Only secrets.\n", encoding="utf-8")
    secrets_only = CONFIG.replace(
        "gitleaks = true\n",
        "gitleaks = true\n"
        'recheck_classifier = "strong"\n'
        'secrets_only_repos = ["acme/notes", "acme/tools"]\n'
        'secrets_only_rules = ["secrets.md"]\n'
        'secrets_only_question = "Secrets?"\n'
        'secrets_only_choices = [{name = "leak", meaning = "no"}, {name = "clean", meaning = "yes"}]\n',
    )
    prescan_only = secrets_only.replace(
        'mode = "inline"\n', 'mode = "inline"\nprescan_only_repos = ["Acme/Notes"]\n'
    )
    before = host_config_writer.privacy("before.toml", extra_toml=secrets_only)
    after = host_config_writer.privacy(
        "after.toml", extra_toml=prescan_only, runs_database=tmp_path / "runs.sqlite"
    )
    for slug, same in (("acme/notes", False), ("acme/tools", True), (None, True)):
        digests = {
            _policy_for_slug(load_host_config(p), slug)[1] for p in (before, after)
        }
        assert (len(digests) == 1) is same

    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "clean", "reason": "ok"},
            "strong": {"choice": "clean", "reason": "example value"},
        }
    )

    def check(text: str, slug: str) -> Any:
        payload = tmp_path / "payload"
        payload.mkdir(exist_ok=True)
        (payload / "a.txt").write_text(text, encoding="utf-8")
        return privacy_check(
            PathTarget(payload),
            host_config=after,
            repo_slug=slug,
            runner_override=runner.override(),
        )

    clean = check("harmless\n", "acme/notes")
    assert (clean.status, clean.choice) == ("ok", "clean")
    assert clean.ballots == {"gitleaks": "clean"}
    assert check("harmless\n", "acme/notes").run_id == clean.run_id
    blocked = check("LEAKED\n", "acme/notes")
    assert blocked.choice == "leak" and blocked.recheck_hint is not None
    assert runner.requests == []

    assert (
        privacy_recheck(
            verdict_id=blocked.verdict_id,
            host_config=after,
            runner_override=runner.override(),
        ).choice
        == "clean"
    )
    assert check("LEAKED\n", "acme/notes").choice == "clean"
    assert len(runner.requests) == 1

    assert check("harmless\n", "acme/tools").choice == "clean"
    assert len(runner.requests) == 2

    stub_gitleaks.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="gitleaks: scan failed"):
        check("other text\n", "acme/notes")


def test_prescan_only_repo_allows_custom_default_choices_in_sandbox_mode(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any, stub_gitleaks: Path
) -> None:
    (tmp_path / "secrets.md").write_text("Only secrets.\n", encoding="utf-8")
    host_toml = host_config_writer.privacy(
        "sandbox_custom.toml",
        extra_toml=(
            "[privacy_check]\n"
            'classifier = "fast"\n'
            "gitleaks = true\n"
            'choices = [{name = "bad", meaning = "no"}, {name = "ok", meaning = "yes"}]\n'
            'secrets_only_repos = ["acme/notes"]\n'
            'prescan_only_repos = ["acme/notes"]\n'
            'secrets_only_rules = ["secrets.md"]\n'
            'secrets_only_question = "Secrets?"\n'
            'secrets_only_choices = [{name = "leak", meaning = "no"}, {name = "clean", meaning = "yes"}]\n'
        ),
    )
    runner = scripted_runner(by_seat={"fast": {"choice": "ok", "reason": "allowed"}})

    def check(text: str, slug: str | None) -> Any:
        payload = tmp_path / "payload"
        payload.mkdir(exist_ok=True)
        (payload / "a.txt").write_text(text, encoding="utf-8")
        return privacy_check(
            PathTarget(payload),
            host_config=host_toml,
            repo_slug=slug,
            runner_override=runner.override(),
        )

    assert check("harmless\n", "acme/notes").choice == "clean"
    assert check("LEAKED\n", "acme/notes").choice == "leak"
    assert runner.requests == []

    assert check("LEAKED\n", None).choice == "bad"
    assert runner.requests == []
    assert check("harmless\n", None).choice == "ok"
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
        texts = workspace_texts(ws)
    file_texts = [(t.path, t.text) for t in texts if t.scope == "file"]
    assert file_texts[0][0] == "diff.patch"
    assert file_texts[1:] == [(n, f"added {i}") for i, n in enumerate(names)]
    assert scan_gitleaks(texts, scratch_dir=tmp_path / "scratch") == ()
    assert not outside.exists()


def test_every_word_of_a_subject_and_no_git_hash_of_a_patch_is_scanned(
    tmp_path: Path, git_repo: Any
) -> None:
    repo = git_repo.path
    base = git_repo.commit("init", files={"a.txt": "v1\n"})
    subject = "fix\u2028one\x0btwo three\x85four"
    head = git_repo.commit(subject, files={"a.txt": "v2\n"})
    with freeze_workspace(
        GitTarget(repo=repo, base=base, head=head), staging_dir=tmp_path / "git"
    ) as ws:
        assert ws.commits == (f"{head} {subject}",)
        assert workspace_texts(ws)[0].text == subject

    payload = tmp_path / "payload"
    payload.mkdir()
    rename = "Subject: a rename\nrename from a\nrename to b"
    (payload / "r.patch").write_text(
        f"From {head} Mon Sep 17 00:00:00 2001\n{rename}\n", encoding="utf-8"
    )
    with freeze_workspace(PathTarget(payload), staging_dir=tmp_path / "path") as ws:
        texts = [t.text for t in workspace_texts(ws) if t.scope == "file"]
    assert texts == [rename]


@needs_gitleaks
def test_real_gitleaks_commit_hashes_patch_surrounding_timestamps_and_attachments(
    tmp_path: Path, git_repo: Any
) -> None:
    # #629: 40-hex commit hashes are stripped before scanning commit subjects.
    repo = git_repo.path
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    base = git_repo.commit("init")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    git_repo.commit("fix: update sourcegraph link")
    (repo / "a.txt").write_text("v3\n", encoding="utf-8")
    head = git_repo.commit("docs: explain api key:")
    with freeze_workspace(
        GitTarget(repo=repo, base=base, head=head), staging_dir=tmp_path / "stage-git"
    ) as ws:
        commit_texts = [t for t in workspace_texts(ws) if t.scope == "commit"]
        assert commit_texts == [
            (
                "commit",
                "commits.txt",
                "docs: explain api key:\nfix: update sourcegraph link",
            )
        ] or commit_texts == [
            (
                "commit",
                "commits.txt",
                "fix: update sourcegraph link\ndocs: explain api key:",
            )
        ]
        assert scan_gitleaks(workspace_texts(ws), scratch_dir=tmp_path / "s1") == ()

    # #630: preamble/Subject and removed lines in a .patch file are not hidden by a dummy hunk.
    payload = tmp_path / "p630"
    payload.mkdir()
    (payload / "a.patch").write_text(
        f"Subject: {FAKE_TOKEN}\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old = 1\n"
        "+new = 2\n",
        encoding="utf-8",
    )
    with freeze_workspace(
        PathTarget(payload), staging_dir=tmp_path / "stage-630a"
    ) as ws:
        assert scan_gitleaks(workspace_texts(ws), scratch_dir=tmp_path / "s2") == (
            "file:github-pat",
        )
    (payload / "a.patch").write_text(
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        f'-token = "{FAKE_TOKEN}"\n'
        "+token = ''\n",
        encoding="utf-8",
    )
    with freeze_workspace(
        PathTarget(payload), staging_dir=tmp_path / "stage-630b"
    ) as ws:
        assert scan_gitleaks(workspace_texts(ws), scratch_dir=tmp_path / "s3") == (
            "file:github-pat",
        )

    # #631: tab-separated timestamps on +++ lines and hunk section headings respect file path rules.
    ts_payload = tmp_path / "p631"
    ts_payload.mkdir()
    sha40 = "a" * 40
    (ts_payload / "u.diff").write_text(
        f"From {sha40} Mon Sep 17 00:00:00 2001\n"
        f"commit {sha40}\n"
        "Subject: fix sourcegraph link\n"
        "diff --git a/go.sum b/go.sum\n"
        f"index {sha40}..{'b' * 40} 100644\n"
        "--- a/go.sum\t2024-01-01 00:00:00 +0000\n"
        "+++ b/go.sum\t2024-01-01 00:00:00 +0000\n"
        f'@@ -1 +1 @@ token = "{FAKE_TOKEN}"\n'
        f'+token = "{FAKE_TOKEN}"\n',
        encoding="utf-8",
    )
    with freeze_workspace(
        PathTarget(ts_payload), staging_dir=tmp_path / "stage-631"
    ) as ws:
        assert scan_gitleaks(workspace_texts(ws), scratch_dir=tmp_path / "s4") == ()
    # extract_added_diff strips unchanged hunk section headings so pushes are not blocked by them.
    extracted = extract_added_diff(
        "diff --git a/app.py b/app.py\n"
        "+++ b/app.py\n"
        f'@@ -10,0 +11 @@ token = "{FAKE_TOKEN}"\n'
        "+# harmless\n"
    )
    assert FAKE_TOKEN not in extracted and "@@ -10,0 +11 @@" in extracted

    # #632: inspected .patch attachments are partitioned by changed file like path targets.
    att_patch = tmp_path / "c.patch"
    att_patch.write_text(
        f'--- a/go.sum\n+++ /dev/null\n@@ -1 +0,0 @@\n-token = "{FAKE_TOKEN}"\n',
        encoding="utf-8",
    )
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "note.txt").write_text("ok\n", encoding="utf-8")
    with freeze_workspace(
        PathTarget(clean_dir),
        staging_dir=tmp_path / "stage-632",
        attachments={"c.patch": Attachment(att_patch, inspect=True)},
    ) as ws:
        assert scan_gitleaks(workspace_texts(ws), scratch_dir=tmp_path / "s5") == ()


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
