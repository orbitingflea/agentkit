"""Tests for decoupled [privacy_check] config, secrets_only_repos, repo context, and verdict ledger."""

from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from run_reader import read_run

from agentkit.agent import SecretScrubber
from agentkit.review import (
    ConfigError,
    ConfigFileDigest,
    PathTarget,
    RefusalError,
    classify,
    privacy_check,
)
from agentkit.review._config import (
    check_boundaries,
    load_host_config,
    load_project_config,
)
from agentkit.review._git import infer_github_repo_slug, parse_repo_slug
from agentkit.review._store import (
    SCHEMA_VERSION,
    PrivacyVerdict,
    RunRecord,
    read_privacy_verdict,
    read_privacy_verdict_by_id,
    save_privacy_verdict,
    save_run,
)


def test_privacy_check_config_seats_recheck_and_secrets_only_validation(
    tmp_path: Path, host_config_writer: Any
) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "priv.md").write_text("FULL_PRIV_RULE\n", encoding="utf-8")
    (cfg_dir / "secrets.md").write_text("SECRETS_ONLY_RULE\n", encoding="utf-8")

    host_path = host_config_writer.privacy(
        "cfg/host.toml",
        extra_toml=(
            "[privacy_check]\n"
            'rules = ["priv.md"]\n'
            'classifier = "fast"\n'
            'recheck_classifiers = ["strong", "alt"]\n'
            "min_recheck_classifiers = 1\n"
            'secrets_only_repos = ["Owner/Personal-Mem"]\n'
            'secrets_only_rules = ["secrets.md"]\n'
            'secrets_only_question = "Expose real secrets?"\n'
            "secrets_only_choices = [\n"
            '  {name = "leak", meaning = "Contains a real secret."},\n'
            '  {name = "clean", meaning = "No real secrets."},\n'
            "]\n"
        ),
    )
    host = load_host_config(host_path)
    pc = host.privacy_check
    assert [[s.name for s in chain] for chain in pc.classifiers] == [["fast"]]
    assert pc.effective_classifiers(
        host.panel.classifiers, host.panel.min_classifiers
    ) == (pc.classifiers, None)
    assert [[s.name for s in chain] for chain in pc.recheck_classifiers] == [
        ["strong"],
        ["alt"],
    ]
    assert pc.min_recheck_classifiers == 1
    assert pc.secrets_only_repos == frozenset({"owner/personal-mem"})
    assert pc.is_secrets_only("owner/personal-mem")
    assert not pc.is_secrets_only("owner/other")
    sec_spec = pc.spec_for_repo("owner/personal-mem")
    assert sec_spec.rules_text == "SECRETS_ONLY_RULE"
    assert sec_spec.question == "Expose real secrets?"
    assert [c.meaning for c in sec_spec.choices] == [
        "Contains a real secret.",
        "No real secrets.",
    ]
    assert pc.spec_for_repo("owner/other") == pc.spec
    assert (cfg_dir / "secrets.md").resolve() in host.source_paths

    with pytest.raises(RefusalError, match="host config file"):
        check_boundaries(host, None, {cfg_dir})

    fallback_host = load_host_config(host_config_writer.privacy("cfg/fb.toml"))
    assert fallback_host.privacy_check.effective_classifiers(
        fallback_host.panel.classifiers, fallback_host.panel.min_classifiers
    ) == (
        fallback_host.panel.classifiers,
        fallback_host.panel.min_classifiers,
    )

    for idx, (extra, match) in enumerate(
        (
            (
                '[privacy_check]\nclassifier = "fast"\nclassifiers = ["fast"]\n',
                "either classifier or classifiers",
            ),
            (
                '[privacy_check]\nrecheck_classifier = "strong"\nrecheck_classifiers = ["strong"]\n',
                "either recheck_classifier or recheck_classifiers",
            ),
            ('[privacy_check]\nclassifier = "nope"\n', "unknown profile"),
            (
                '[privacy_check]\nclassifier = "fast"\nmin_classifiers = 2\n',
                r"privacy_check\.min_classifiers",
            ),
            (
                "[privacy_check]\nmin_recheck_classifiers = 1\n",
                r"privacy_check\.min_recheck_classifiers",
            ),
            (
                '[privacy_check]\nsecrets_only_repos = ["badslug"]\nsecrets_only_rules = ["secrets.md"]\n',
                "owner/repo",
            ),
            (
                '[privacy_check]\nsecrets_only_repos = ["a/.."]\nsecrets_only_rules = ["secrets.md"]\n',
                "owner/repo",
            ),
            (
                '[privacy_check]\nsecrets_only_repos = ["owner/repo"]\n',
                "secrets_only_repos requires non-empty secrets_only_rules",
            ),
            (
                '[privacy_check]\nsecrets_only_question = "Secrets?"\n',
                "secrets_only_question requires non-empty secrets_only_rules",
            ),
            (
                '[privacy_check]\nsecrets_only_choices = [{name = "leak", meaning = "no"}, {name = "clean", meaning = "ok"}]\n',
                "secrets_only_choices requires non-empty secrets_only_rules",
            ),
            (
                '[privacy_check]\nsecrets_only_rules = ["secrets.md"]\n',
                "secrets_only_rules requires secrets_only_question",
            ),
            (
                '[privacy_check]\nsecrets_only_rules = ["secrets.md"]\nsecrets_only_question = "Secrets?"\n',
                "secrets_only_rules requires secrets_only_choices",
            ),
            (
                (
                    '[privacy_check]\nrecheck_classifier = "strong"\n'
                    'choices = [{name = "bad", meaning = "no"}, {name = "ok", meaning = "yes"}]\n'
                ),
                "requires a 'clean' choice",
            ),
            (
                (
                    '[privacy_check]\nmode = "inline"\n'
                    'choices = [{name = "bad", meaning = "no"}, {name = "safe", meaning = "yes"}]\n'
                ),
                "mode = 'inline' requires a 'clean' choice",
            ),
            (
                (
                    '[privacy_check]\nmode = "inline"\n'
                    'secrets_only_rules = ["secrets.md"]\n'
                    'secrets_only_question = "Secrets?"\n'
                    'secrets_only_choices = [{name = "bad", meaning = "no"}, {name = "safe", meaning = "yes"}]\n'
                ),
                "mode = 'inline' requires a 'clean' choice in secrets_only_choices",
            ),
            (
                '[privacy_check]\ngitleaks = true\nprescan_only_repos = ["a/notes"]\n',
                "also list in secrets_only_repos: a/notes",
            ),
            (
                (
                    '[privacy_check]\nsecrets_only_repos = ["a/notes"]\n'
                    'prescan_only_repos = ["a/notes"]\n'
                    'secrets_only_rules = ["secrets.md"]\n'
                    'secrets_only_question = "Secrets?"\n'
                    'secrets_only_choices = [{name = "leak", meaning = "no"}, {name = "clean", meaning = "yes"}]\n'
                    '[[privacy_check.regex_rules]]\nname = "word"\npattern = "x"\n'
                ),
                "prescan_only_repos requires gitleaks = true or a regex rule",
            ),
            (
                (
                    "[privacy_check]\ngitleaks = true\n"
                    'secrets_only_repos = ["a/notes"]\n'
                    'prescan_only_repos = ["a/notes"]\n'
                    'secrets_only_rules = ["secrets.md"]\n'
                    'secrets_only_question = "Secrets?"\n'
                    'secrets_only_choices = [{name = "bad", meaning = "no"}, {name = "ok", meaning = "yes"}]\n'
                ),
                "prescan_only_repos requires a 'clean' choice in secrets_only_choices",
            ),
        )
    ):
        with pytest.raises(ConfigError, match=match):
            load_host_config(
                host_config_writer.privacy(f"cfg/bad_{idx}.toml", extra_toml=extra)
            )

    custom_default_prescan = load_host_config(
        host_config_writer.privacy(
            "cfg/custom_default_prescan.toml",
            extra_toml=(
                "[privacy_check]\n"
                "gitleaks = true\n"
                'choices = [{name = "bad", meaning = "no"}, {name = "ok", meaning = "yes"}]\n'
                'secrets_only_repos = ["a/notes"]\n'
                'prescan_only_repos = ["a/notes"]\n'
                'secrets_only_rules = ["secrets.md"]\n'
                'secrets_only_question = "Secrets?"\n'
                'secrets_only_choices = [{name = "leak", meaning = "no"}, {name = "clean", meaning = "yes"}]\n'
            ),
        )
    )
    assert [c.name for c in custom_default_prescan.privacy_check.spec.choices] == [
        "bad",
        "ok",
    ]
    assert custom_default_prescan.privacy_check.prescan_only_repos == frozenset(
        {"a/notes"}
    )


def test_privacy_recheck_name_reserved_and_snapshot_dir_in_owned_paths(
    tmp_path: Path, host_config_writer: Any
) -> None:
    proj = tmp_path / "agentkit.review.toml"
    proj.write_text(
        '[classifiers."privacy-recheck"]\nquestion = "Bypass?"\n'
        'choices = [{name = "clean", meaning = "ok"}, {name = "leak", meaning = "no"}]\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="reserved name"):
        load_project_config(proj)

    folder = tmp_path / "target"
    folder.mkdir()
    (folder / "a.txt").write_text("hi\n", encoding="utf-8")
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = host_config_writer.privacy(runs_database=runs_db)
    with pytest.raises(RefusalError, match="host-owned"):
        classify("privacy-recheck", PathTarget(folder), host_config=host_toml)

    host = load_host_config(host_toml)
    snap_root = runs_db.parent / "privacy-recheck"
    assert ("privacy_recheck_dir", snap_root) in host.owned_paths()
    snap_child = snap_root / "deadbeef00000000" / "code"
    snap_child.mkdir(parents=True)
    for bad_root in (snap_root, snap_root / "deadbeef00000000", snap_child):
        with pytest.raises(RefusalError, match="privacy_recheck_dir"):
            check_boundaries(host, None, {bad_root})
    check_boundaries(
        host, None, {snap_child}, allowed_snapshot_dir=snap_root / "deadbeef00000000"
    )


def test_repo_slug_parsing_and_git_origin_inference(git_repo: Any) -> None:
    assert parse_repo_slug("Acme/Sample-Repo") == "acme/sample-repo"
    assert parse_repo_slug("org/.github") == "org/.github"
    for bad in ("", "noslash", "a/b/c", "../repo", "owner/..", "a b/c", "o/r\x00x"):
        with pytest.raises(ValueError):
            parse_repo_slug(bad)

    git_repo.commit("init", files={"a.txt": "hi\n"})
    assert infer_github_repo_slug(git_repo.path) is None

    for url, expected in (
        ("https://github.com/Owner/Repo.git", "owner/repo"),
        ("https://github.com/Owner/Repo/", "owner/repo"),
        ("https://x-access-token@github.com/Owner/My.Repo.git", "owner/my.repo"),
        ("git@github.com:Owner/Repo.git", "owner/repo"),
        ("ssh://git@github.com:22/Owner/Repo.git", "owner/repo"),
        ("https://gitlab.com/Owner/Repo.git", None),
        ("/tmp/local-bare.git", None),
    ):
        if git_repo.git("remote").strip():
            git_repo.git("remote", "remove", "origin")
        git_repo.git("remote", "add", "origin", url)
        assert infer_github_repo_slug(git_repo.path) == expected


def test_decoupled_seats_secrets_only_and_repo_context_in_prompt(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    git_repo.git("remote", "add", "origin", "git@github.com:Acme/My-Tool.git")
    (tmp_path / "priv.md").write_text("FULL_RULE_MARKER\n", encoding="utf-8")
    (tmp_path / "secrets.md").write_text("SECRETS_ONLY_MARKER\n", encoding="utf-8")
    runs_db = tmp_path / "runs.sqlite"
    host_toml = host_config_writer.privacy(
        runs_database=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'rules = ["priv.md"]\n'
            'classifier = "fast"\n'
            'secrets_only_repos = ["acme/personal-notes"]\n'
            'secrets_only_rules = ["secrets.md"]\n'
            'secrets_only_question = "Any exposed secret?"\n'
            "secrets_only_choices = [\n"
            '  {name = "leak", meaning = "Exposes a credential."},\n'
            '  {name = "clean", meaning = "No exposed credentials."},\n'
            "]\n"
        ),
    )

    runner = scripted_runner({"choice": "clean", "reason": "ok"})
    res_norm = privacy_check(
        git_repo.target(), host_config=host_toml, runner_override=runner.override()
    )
    assert res_norm.status == "ok" and res_norm.choice == "clean"
    assert [req.seat.name for req in runner.requests] == ["fast"]
    prompt_norm = runner.prompts[0]
    assert "### Target repository" in prompt_norm
    assert "- Repository: `acme/my-tool`" in prompt_norm
    assert "- Name: `my-tool`" in prompt_norm
    assert "FULL_RULE_MARKER" in prompt_norm
    assert "SECRETS_ONLY_MARKER" not in prompt_norm
    assert res_norm.recheck_hint is None

    cls_runner = scripted_runner({"choice": "merge", "reason": "low risk"})
    res_cls = classify(
        "risk",
        git_repo.target(),
        host_config=host_toml,
        runner_override=cls_runner.override(),
    )
    assert res_cls.status == "ok"
    assert [req.seat.name for req in cls_runner.requests] == ["strong"]
    assert "### Target repository" not in cls_runner.prompts[0]

    sec_runner = scripted_runner({"choice": "clean", "reason": "no secrets"})
    res_sec = privacy_check(
        git_repo.target(),
        host_config=host_toml,
        repo_slug="Acme/Personal-Notes",
        runner_override=sec_runner.override(),
    )
    assert res_sec.status == "ok" and res_sec.choice == "clean"
    prompt_sec = sec_runner.prompts[0]
    assert "Any exposed secret?" in prompt_sec
    assert "Exposes a credential." in prompt_sec
    assert "private leak" not in prompt_sec
    assert "SECRETS_ONLY_MARKER" in prompt_sec
    assert "FULL_RULE_MARKER" not in prompt_sec
    assert "Flag any exposed secret" not in prompt_sec
    assert "- Repository: `acme/personal-notes`" in prompt_sec
    saved_sec = read_run(runs_db, res_sec.run_id)
    assert saved_sec is not None
    archived_paths = {d.path for d in saved_sec.config_files}
    assert str((tmp_path / "secrets.md").resolve()) in archived_paths
    assert str((tmp_path / "priv.md").resolve()) not in archived_paths


def test_store_v1_to_v2_migration_and_monotonic_verdict_upsert(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite"
    with contextlib.closing(sqlite3.connect(str(db))) as con, con:
        con.execute(
            "CREATE TABLE review_run (run_id TEXT PRIMARY KEY, written TEXT NOT NULL, "
            "command TEXT NOT NULL, workflow TEXT NOT NULL, loader TEXT NOT NULL, "
            "input_id TEXT NOT NULL, base_commit TEXT, diff_base TEXT, head_commit TEXT, "
            "commits_json TEXT NOT NULL, changed_paths_json TEXT NOT NULL, diff_zlib BLOB NOT NULL, "
            "attachments_json TEXT NOT NULL, config_files_json TEXT NOT NULL, "
            "call_ids_json TEXT NOT NULL, outcome_json TEXT NOT NULL)"
        )
        con.execute("PRAGMA user_version=1")
    rec = RunRecord(
        run_id="r-v1",
        written="2026-12-08T00:00:00Z",
        command="privacy-check",
        workflow="classify",
        loader="files",
        input_id="inp-1",
        base_commit=None,
        diff_base=None,
        head_commit=None,
        commits=(),
        changed_paths=("a.txt",),
        diff_bytes=b"",
        attachments={},
        config_files=(ConfigFileDigest("host.toml", "abc"),),
        call_ids=("c1",),
        outcome={"status": "ok"},
    )
    assert read_privacy_verdict(db, "h1", "d1", "") is None
    save_run(db, rec, SecretScrubber())
    assert read_run(db, "r-v1") == rec
    with contextlib.closing(sqlite3.connect(str(db))) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    scrubber = SecretScrubber(["tok_secret_verdict_1234"])
    v_fast = PrivacyVerdict(
        payload_hash="h1",
        rules_digest="d1",
        repo_slug="o/r",
        verdict_id="aaaaaaaaaaaaaaaa",
        stage="fast",
        choice="leak",
        reason="leaks tok_secret_verdict_1234",
        run_id="r1",
        created_at="2026-12-13T00:00:00Z",
        updated_at="2026-12-13T00:00:00Z",
    )
    stored1 = save_privacy_verdict(db, v_fast, scrubber)
    assert stored1.verdict_id == "aaaaaaaaaaaaaaaa"
    assert "tok_secret_verdict_1234" not in stored1.reason

    stored_dup = save_privacy_verdict(
        db,
        replace(v_fast, verdict_id="bbbbbbbbbbbbbbbb", choice="clean", reason="flip"),
        scrubber,
    )
    assert stored_dup.verdict_id == "aaaaaaaaaaaaaaaa" and stored_dup.choice == "leak"

    stored_re = save_privacy_verdict(
        db,
        replace(
            v_fast, verdict_id="cccccccccccccccc", stage="recheck", reason="confirmed"
        ),
        scrubber,
    )
    assert stored_re.verdict_id == "aaaaaaaaaaaaaaaa"
    assert stored_re.stage == "recheck" and stored_re.choice == "leak"

    stored_reroll = save_privacy_verdict(
        db,
        replace(
            v_fast,
            verdict_id="dddddddddddddddd",
            stage="recheck",
            choice="clean",
            reason="reroll",
        ),
        scrubber,
    )
    assert stored_reroll.choice == "leak" and stored_reroll.reason == "confirmed"
    assert read_privacy_verdict_by_id(db, "aaaaaaaaaaaaaaaa") == stored_re
