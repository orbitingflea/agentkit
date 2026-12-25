"""Tests for deterministic privacy regex pre-scan and added-diff extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import (
    ConfigError,
    GitTarget,
    PathTarget,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._config import load_host_config
from agentkit.review._workflow.privacy_fast import build_inline_privacy_prompt
from agentkit.review._workflow.privacy_regex import (
    extract_added_diff,
    privacy_rules_digest,
    scan_workspace_regex,
)


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", str(path)], check=True, capture_output=True
    )
    for k, v in (("user.name", "Test"), ("user.email", "test@example.com")):
        subprocess.run(["git", "-C", str(path), "config", k, v], check=True)


def _commit(path: Path, message: str) -> str:
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", message],
        check=True,
        capture_output=True,
    )
    return (
        subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"])
        .decode()
        .strip()
    )


def _write_host(
    hcw: Any,
    *,
    runs_db: Path | None = None,
    extra_toml: str = "",
) -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={
            "fast": ("fake", "m-fast"),
            "strong": ("fake", "m-strong"),
        },
        panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
        extra_toml=extra_toml,
    )


def test_privacy_fast_config_parsing_and_validation(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer,
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'proxy_allowed_hosts = ["api.github.com", "GHE.EXAMPLE.COM"]\n'
            'git_gated_hosts = ["github.com", "ghe.example.com"]\n'
            "gate_all_git_remotes = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "token"\n'
            'pattern = "\\\\btok-[A-Za-z0-9]{10,}"\n'
            'allow = "tok-FAKE[A-Za-z0-9]*"\n'
            "secrets_only = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "priv-repo"\n'
            'pattern = "(?i)\\\\b(?:acme/)?secretrepo\\\\b"\n'
            "allow_self_repo = true\n"
        ),
    )
    cfg = load_host_config(host_toml)
    pc = cfg.privacy_check
    assert pc.mode == "inline"
    assert pc.proxy_allowed_hosts == ("api.github.com", "ghe.example.com")
    assert pc.git_gated_hosts == ("github.com", "ghe.example.com")
    assert pc.gate_all_git_remotes is True
    assert len(pc.regex_rules) == 2
    assert pc.regex_rules[0].secrets_only is True
    assert pc.regex_rules[1].allow_self_repo is True

    bad_chunk = _write_host(
        host_config_writer,
        extra_toml="[privacy_check]\ninline_chunk_bytes = 64000\n",
    )
    with pytest.raises(ConfigError, match="inline_chunk_bytes"):
        load_host_config(bad_chunk)

    bad_mode = _write_host(
        host_config_writer, extra_toml='[privacy_check]\nmode = "bogus"\n'
    )
    with pytest.raises(ConfigError, match="mode"):
        load_host_config(bad_mode)

    bad_regex = _write_host(
        host_config_writer,
        extra_toml=(
            "[privacy_check]\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "bad"\n'
            'pattern = "[unclosed"\n'
        ),
    )
    with pytest.raises(ConfigError, match="invalid regex"):
        load_host_config(bad_regex)

    dup_regex = _write_host(
        host_config_writer,
        extra_toml=(
            "[privacy_check]\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "r1"\n'
            'pattern = "abc"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "r1"\n'
            'pattern = "def"\n'
        ),
    )
    with pytest.raises(ConfigError, match="duplicate regex rule"):
        load_host_config(dup_regex)


def test_regex_prescan_short_circuits_and_respects_allow_self_repo_and_recheck(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("x = 'old-codename-removed'\n", encoding="utf-8")
    base = _commit(repo, "init")
    # Remove old line, add a FAKE token and self-repo mention -> should NOT trip regex.
    (repo / "app.py").write_text(
        "tok = 'tok-FAKE123456789'\nname = 'acme/myrepo'\n", encoding="utf-8"
    )
    head_clean = _commit(repo, "clean update")

    sec_rules = tmp_path / "sec.md"
    sec_rules.write_text("Block real secrets only.\n", encoding="utf-8")
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
            'secrets_only_repos = ["acme/notes"]\n'
            'secrets_only_rules = ["sec.md"]\n'
            'secrets_only_question = "Real secrets?"\n'
            'secrets_only_choices = [{name = "leak", meaning = "secret"}, {name = "clean", meaning = "none"}]\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "api-token"\n'
            'pattern = "\\\\btok-[A-Za-z0-9]{10,}"\n'
            'allow = "tok-FAKE[A-Za-z0-9]*"\n'
            "secrets_only = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "codename"\n'
            'pattern = "\\\\b(?:old-codename-removed|acme/myrepo|myrepo|internalword)\\\\b"\n'
            "allow_self_repo = true\n"
        ),
    )

    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "clean", "reason": "clean"},
            "strong": {"choice": "clean", "reason": "verified harmless collision"},
        }
    )

    r_clean = privacy_check(
        GitTarget(repo=repo, base=base, head=head_clean),
        host_config=host_toml,
        repo_slug="acme/myrepo",
        runner_override=runner.override(),
    )
    assert r_clean.status == "ok" and r_clean.choice == "clean"
    assert len(runner.requests) == 1  # Regex did not block; inline LLM ran once.

    # Now add a real non-FAKE token -> regex short-circuits with ZERO LLM calls.
    (repo / "app.py").write_text("tok = 'tok-REAL999999999'\n", encoding="utf-8")
    head_tok = _commit(repo, "oops token")
    r_tok = privacy_check(
        GitTarget(repo=repo, base=head_clean, head=head_tok),
        host_config=host_toml,
        repo_slug="acme/notes",  # secrets_only repo STILL runs secrets_only=true regex!
        runner_override=runner.override(),
    )
    assert r_tok.status == "ok" and r_tok.choice == "leak"
    assert r_tok.ballots == {"regex": "leak"}
    assert "diff:api-token" in r_tok.reason
    assert "REAL999999999" not in r_tok.reason  # Never echoes raw matched secret!
    assert len(runner.requests) == 1  # Zero LLM calls!

    # Non-secrets regex is skipped on secrets_only_repos.
    notes_dir = tmp_path / "notes_payload"
    notes_dir.mkdir()
    (notes_dir / "note.txt").write_text("mentions internalword\n", encoding="utf-8")
    r_notes = privacy_check(
        PathTarget(notes_dir),
        host_config=host_toml,
        repo_slug="acme/notes",
        runner_override=runner.override(),
    )
    assert r_notes.choice == "clean"
    assert len(runner.requests) == 2

    # Same payload on a regular repo hits regex -> strong recheck adjudicates -> retry passes!
    r_hit = privacy_check(
        PathTarget(notes_dir),
        host_config=host_toml,
        repo_slug="acme/other",
        runner_override=runner.override(),
    )
    assert r_hit.choice == "leak"
    assert r_hit.verdict_id is not None
    assert r_hit.recheck_hint is not None
    assert len(runner.requests) == 2  # Still zero LLM calls on regex hit.

    re = privacy_recheck(
        verdict_id=r_hit.verdict_id,
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert re.status == "ok" and re.choice == "clean"
    assert re.verdict_stage == "recheck"
    assert len(runner.requests) == 3

    # Retrying privacy_check hits the cached recheck 'clean' stamp (no regex re-block!).
    r_retry = privacy_check(
        PathTarget(notes_dir),
        host_config=host_toml,
        repo_slug="acme/other",
        runner_override=runner.override(),
    )
    assert r_retry.choice == "clean" and r_retry.verdict_stage == "recheck"
    assert len(runner.requests) == 3


def test_extract_added_diff_and_digest_invalidation(
    tmp_path: Path, host_config_writer: Any
) -> None:
    diff = (
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old_secret = 1\n"
        "+new_safe = 2\n"
        "diff --git a/del.py b/del.py\n"
        "--- a/del.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-removed_line\n"
    )
    added = extract_added_diff(diff)
    assert "+new_safe = 2" in added
    assert "old_secret" not in added
    assert "removed_line" not in added

    cfg = load_host_config(_write_host(host_config_writer))
    d_sandbox = privacy_rules_digest(
        cfg.privacy_check.spec, secrets_only=False, mode="sandbox"
    )
    d_inline = privacy_rules_digest(
        cfg.privacy_check.spec,
        secrets_only=False,
        mode="inline",
    )
    assert d_sandbox != d_inline
    # Ensure build_inline_privacy_prompt works cleanly on empty files dir.
    empty = tmp_path / "empty"
    empty.mkdir()
    from agentkit.review._workspace import freeze_workspace

    with freeze_workspace(PathTarget(empty), staging_dir=tmp_path / "stage") as ws:
        prompt = build_inline_privacy_prompt(ws, cfg.privacy_check.spec)
        assert "(empty)" in prompt


def test_hunk_tracking_keeps_plus_plus_lines_and_combined_diffs(
    tmp_path: Path, host_config_writer: Any
) -> None:
    diff = (
        "diff --git a/c.cpp b/c.cpp\n"
        "--- a/c.cpp\n"
        "+++ b/c.cpp\n"
        "@@ -1,1 +1,3 @@\n"
        " int i = 0;\n"
        "+++i; // SECRET_NO_SPACE\n"
        "+++ SECRET_WITH_SPACE\n"
        "diff --cc merge.txt\n"
        "--- a/merge.txt\n"
        "+++ b/merge.txt\n"
        "@@@ -1,1 -1,1 +1,1 @@@\n"
        "- old1\n"
        " -old2\n"
        "++SECRET_MERGE\n"
    )
    added = extract_added_diff(diff)
    assert "+++i; // SECRET_NO_SPACE" in added
    assert "+++ SECRET_WITH_SPACE" in added
    assert "++SECRET_MERGE" in added
    assert "old1" not in added and "old2" not in added

    repo = tmp_path / "r"
    _init_repo(repo)
    (repo / "c.cpp").write_text("int i = 0;\n", encoding="utf-8")
    base = _commit(repo, "base")
    (repo / "c.cpp").write_text(
        "int i = 0;\n++i; // tok-REAL123456789\n++ tok-REAL987654321\n",
        encoding="utf-8",
    )
    head = _commit(repo, "add plus-plus lines")
    host_toml = _write_host(
        host_config_writer,
        extra_toml=(
            "[privacy_check]\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "tok"\n'
            'pattern = "tok-REAL987654321"\n'
        ),
    )
    cfg = load_host_config(host_toml)
    from agentkit.review._workspace import freeze_workspace

    with freeze_workspace(
        GitTarget(repo=repo, base=base, head=head), staging_dir=tmp_path / "stage"
    ) as ws:
        hits = scan_workspace_regex(ws, cfg.privacy_check.regex_rules)
        assert hits == ("diff:tok",)


def test_iter_added_diff_lf_splitting_crlf_anchors_and_patch_regex(
    tmp_path: Path, host_config_writer: Any
) -> None:
    # Bare CR, FF, VT, FS-RS, NEL, LS, PS must not split hunk lines or drop later additions (#148).
    seps = ("\r", "\x0c", "\x0b", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
    for idx, sep in enumerate(seps):
        diff = (
            "diff --git a/f.txt b/f.txt\n"
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1,1 +1,2 @@\n"
            f"-old{sep}deleted\n"
            f"+first{sep}TAIL_{idx}\n"
            f"+AFTER_SEP_{idx}\n"
        )
        added = extract_added_diff(diff)
        assert f"+first{sep}TAIL_{idx}" in added
        assert f"+AFTER_SEP_{idx}" in added

    # Real git commit with embedded bare CR, form feed, and CRLF line for $-anchored regex (#148, I06).
    repo = tmp_path / "lf_repo"
    _init_repo(repo)
    (repo / "data.txt").write_bytes(b"base\x0cold\n")
    (repo / "win.txt").write_bytes(b"old\r\n")
    base = _commit(repo, "base")
    (repo / "data.txt").write_bytes(
        b"head\rMID_TOK_1\nAFTER_CR_TOK\n\x0cFORM_FEED_TOK\n"
    )
    (repo / "win.txt").write_bytes(b"CRLF_END_TOK\r\n")
    head = _commit(repo, "add control chars and crlf")
    host_toml = _write_host(
        host_config_writer,
        extra_toml=(
            "[privacy_check]\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "after-cr"\n'
            'pattern = "AFTER_CR_TOK"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "after-ff"\n'
            'pattern = "FORM_FEED_TOK"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "crlf-end"\n'
            'pattern = "(?m)^CRLF_END_TOK$"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "anchored-merge"\n'
            'pattern = "(?m)^\\\\^ANCHORED_MERGE$"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "keep-plus"\n'
            'pattern = "(?m)^\\\\+KEEP_ONE_PLUS$"\n'
        ),
    )
    cfg = load_host_config(host_toml)
    from agentkit.review._workspace import freeze_workspace

    with freeze_workspace(
        GitTarget(repo=repo, base=base, head=head), staging_dir=tmp_path / "stage"
    ) as ws:
        hits = scan_workspace_regex(ws, cfg.privacy_check.regex_rules)
        assert hits == ("diff:after-cr", "diff:after-ff", "diff:crlf-end")

    # PathTarget .patch scan strips combined-diff prefixes for anchored regex while preserving genuine '+' (#150).
    patch_dir = tmp_path / "patch_payload"
    patch_dir.mkdir()
    (patch_dir / "diff.patch").write_text(
        "diff --cc m.txt\n"
        "+++ b/m.txt\n"
        "@@@ -1,1 -1,1 +1,2 @@@\n"
        "++^ANCHORED_MERGE\n"
        "+++KEEP_ONE_PLUS\n",
        encoding="utf-8",
    )
    with freeze_workspace(PathTarget(patch_dir), staging_dir=tmp_path / "stage") as ws:
        hits = scan_workspace_regex(ws, cfg.privacy_check.regex_rules)
        assert hits == ("file:anchored-merge", "file:keep-plus")
