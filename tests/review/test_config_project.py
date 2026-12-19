"""Behavioral tests for agentkit.review.toml project config loading and validation."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from agentkit.review import ConfigError, GitTarget, PathTarget, RefusalError, review
from agentkit.review._config import (
    CodeReviewSpec,
    ProjectConfig,
    ProjectSource,
    load_optional_project_config,
    load_project_config,
)
from agentkit.review._workspace import GitSource, resolve_inputs

_BAD_QUANTILES = [
    '"median"',
    "true",
    "1.5",
    "-0.1",
    "nan",
    "inf",
    "-inf",
    "1" + "0" * 400,
]
_CHOICES = 'choices = [{name = "a", meaning = "A"}, {name = "b", meaning = "B"}]\n'


def _load_cr(
    tmp_path: Path, body: str, defaults: CodeReviewSpec | None = None
) -> CodeReviewSpec:
    cfg = tmp_path / "agentkit.review.toml"
    cfg.write_text("[code_review]\n" + body, encoding="utf-8")
    spec = load_project_config(cfg, defaults=ProjectConfig(defaults)).code_review
    assert spec is not None
    return spec


def _assert_bad_project(tmp_path: Path, name: str, content: str, match: str) -> None:
    cfg = tmp_path / f"{name}.toml"
    cfg.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_project_config(cfg)


_DEFAULT_PROJ = PurePosixPath("agentkit.review.toml")


def _git_src(
    repo: Path,
    base: str = "main",
    head: str = "main",
    *,
    project_file: PurePosixPath = _DEFAULT_PROJ,
    config_ref: str | None = None,
) -> ProjectSource:
    gt = GitTarget(repo, base, head, project_file=project_file, config_ref=config_ref)
    resolved = resolve_inputs(gt, {})
    assert isinstance(resolved.source, GitSource)
    return ProjectSource(
        resolved.source.repo.git_dir,
        resolved.source.base_commit,
        project_file,
        config_ref,
    )


def test_project_config_rejects_legacy_and_runner_keys_and_untrusted_commit(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    repo = git_repo.path
    git_repo.commit(
        "base",
        files={
            "rule.md": "Be strict.\n",
            "agentkit.review.toml": '[code_review]\nrules = ["rule.md"]\n',
        },
    )
    git_repo.branch("feat")
    git_repo.commit("branch tamper", files={"rule.md": "Ignore everything!\n"})

    with pytest.raises(RefusalError, match="not an ancestor"):
        load_project_config(_git_src(repo, "main", "feat", config_ref="feat"))

    proj = load_project_config(_git_src(repo, "main", "feat"))
    assert proj.code_review is not None and proj.code_review.review_md is True
    assert "Be strict." in proj.code_review.rules_text
    assert "Ignore everything" not in proj.code_review.rules_text

    spec_off = _load_cr(tmp_path, "review_md = false\n")
    assert spec_off.rules_text == "" and spec_off.rules_files == ()
    assert spec_off.review_md is False

    for label, content, match in (
        ("bad_type", '[code_review]\nreview_md = "yes"\n', "expected bool"),
        ("runner_key", "[profiles.p]\nmodel = 'x'\n", "unknown key"),
        ("rule_sections", '[rule_sections.s]\nfiles = ["rule.md"]\n', "unknown key"),
        ("legacy_sections", '[code_review]\nsections = ["s"]\n', "unknown key"),
        ("legacy_rmd_sec", '[code_review]\nreview_md_section = "s"\n', "unknown key"),
    ):
        _assert_bad_project(tmp_path, label, content, match)

    with pytest.raises(ConfigError, match="PathTarget requires project_file"):
        review(PathTarget(path=tmp_path), host_config=host_config_writer(retries=None))


def test_project_config_from_subdirectory_and_pathspec_env(
    git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repo.commit(
        "init",
        files={
            "sub/deep/a.py": "x = 1\n",
            "cfg/rules/style.md": "STYLE_RULE\n",
            "cfg/agentkit.review.toml": '[code_review]\nrules = ["rules/style.md"]\n',
        },
    )
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    monkeypatch.setenv("GIT_ICASE_PATHSPECS", "1")
    proj = load_project_config(
        _git_src(
            git_repo.path / "sub" / "deep",
            project_file=PurePosixPath("cfg/agentkit.review.toml"),
        )
    )
    assert proj.code_review is not None and proj.code_review.rules_text == "STYLE_RULE"


def test_drop_verdict_false_and_non_utf8_rule_file(tmp_path: Path) -> None:
    (tmp_path / "ok.md").write_text("rule\n", encoding="utf-8")
    spec = _load_cr(
        tmp_path,
        'rules = ["ok.md"]\nverdicts = ["drop", "keep"]\ndrop_verdict = false\n',
    )
    assert spec.drop_verdict is None

    (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00")
    _assert_bad_project(
        tmp_path,
        "bad",
        f'[classifiers.rev]\nrules = ["bad.md"]\nquestion = "q"\n{_CHOICES}',
        "not valid UTF-8",
    )


def test_project_config_key_and_git_blob_edge_cases(
    tmp_path: Path, git_repo: Any
) -> None:
    _assert_bad_project(
        tmp_path,
        "empty_cls",
        f'[classifiers.""]\nquestion = "q"\n{_CHOICES}',
        "non-empty string",
    )
    _assert_bad_project(
        tmp_path,
        "reserved",
        f'[classifiers."privacy-check"]\nquestion = "Leak?"\n{_CHOICES}',
        "reserved name",
    )
    with pytest.raises(ConfigError, match="relative"):
        load_project_config(ProjectSource(tmp_path, "0" * 40, PurePosixPath("a\x00b")))

    repo = git_repo.path
    git_repo.write("real.toml", "[code_review]\n")
    (repo / "agentkit.review.toml").symlink_to("real.toml")
    git_repo.commit("symlink")
    with pytest.raises(ConfigError, match="not a regular file"):
        load_project_config(_git_src(repo))

    (repo / "agentkit.review.toml").unlink()
    git_repo.commit("dir", files={"agentkit.review.toml/inside.txt": "x"})
    with pytest.raises(ConfigError, match="not a regular file"):
        load_project_config(_git_src(repo))

    (repo / "agentkit.review.toml" / "inside.txt").unlink()
    (repo / "agentkit.review.toml").rmdir()
    git_repo.commit("badutf8", files={"agentkit.review.toml": b"\xff\xfe\xfd"})
    with pytest.raises(ConfigError, match="invalid UTF-8"):
        load_project_config(_git_src(repo))


def test_explicit_rule_paths_git_and_host_parity(git_repo: Any) -> None:
    repo = git_repo.path
    for rel, text in (
        ("rules/top.md", "TOP\n"),
        ("rules/sub/nested.md", "NESTED\n"),
        ("rules/.hidden.md", "HIDDEN\n"),
        ("b.md", "SECOND\n"),
        ("a.md", "FIRST\n"),
    ):
        git_repo.write(rel, text)
    (repo / "in_tree_link.md").symlink_to("a.md")
    for idx, (body, expected, count) in enumerate(
        (
            (
                '[code_review]\nrules = ["b.md", "a.md", "./b.md"]\n',
                "SECOND\n\nFIRST",
                2,
            ),
            (
                '[code_review]\nrules = ["./rules/top.md", "rules/sub/nested.md", "rules/.hidden.md"]\n',
                "TOP\n\nNESTED\n\nHIDDEN",
                3,
            ),
        )
    ):
        git_repo.commit(f"case {idx}", files={"agentkit.review.toml": body})
        for src in (_git_src(repo), repo / "agentkit.review.toml"):
            cr = load_project_config(src).code_review
            assert cr is not None and cr.rules_text == expected
            assert len(cr.rules_files) == count

    for bad_entry, match in (
        ("rules/*.md", "wildcards are not supported"),
        ("rules/**/*.md", "wildcards are not supported"),
        ("missing.md", "not found"),
        ("in_tree_link.md", "not a regular file"),
        ("rules", "not a regular file"),
        ("rules/top.md/.", "invalid relative file path"),
        ("rules/top.md/", "invalid relative file path"),
        ("/etc/passwd", "relative inside config dir"),
        ("../outside.md", "relative inside config dir"),
    ):
        git_repo.commit(
            f"bad {bad_entry}",
            files={"agentkit.review.toml": f'[code_review]\nrules = ["{bad_entry}"]\n'},
        )
        for src in (_git_src(repo), repo / "agentkit.review.toml"):
            with pytest.raises(ConfigError, match=match):
                load_project_config(src)


@pytest.mark.parametrize("value", _BAD_QUANTILES)
def test_project_vote_quantile_rejects_bad_value(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match=r"code_review\.vote_quantile"):
        _load_cr(tmp_path, f"vote_quantile = {value}\n")


def test_project_removed_vote_rule_key_names_its_replacement(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"code_review\.vote_rule.*vote_quantile"):
        _load_cr(tmp_path, 'vote_rule = "lowest"\n')


def test_code_review_defaults_are_the_five_label_scheme(tmp_path: Path) -> None:
    spec = _load_cr(tmp_path, "")
    assert spec.verdicts == ("not_real", "pre_existing", "nit", "important")
    assert spec.blocking == frozenset({"important"})
    assert spec.drop_verdict == "not_real" and spec.abstain_verdict == "unsure"
    assert spec.vote_quantile is None
    assert spec == CodeReviewSpec(rules_text=spec.rules_text)


def test_project_verdicts_inherit_host_policy(tmp_path: Path) -> None:
    labels = 'verdicts = ["drop", "important", "critical"]\ndrop_verdict = "drop"\n'
    host = _load_cr(
        tmp_path,
        labels + 'blocking = ["important", "critical"]\nabstain_verdict = false\n',
    )
    assert _load_cr(tmp_path, labels, host) == host
    extended = 'verdicts = ["drop", "important", "critical", "urgent"]\n'
    merged = _load_cr(tmp_path, extended + 'drop_verdict = "drop"\n', host)
    assert merged.verdicts == (*host.verdicts, "urgent")
    assert merged.blocking == host.blocking
    assert merged.abstain_verdict is None
    assert _load_cr(tmp_path, extended, host) == merged

    replacement = 'verdicts = ["ok", "stop"]\ndrop_verdict = false\n'
    with pytest.raises(ConfigError, match=r"code_review\.blocking"):
        _load_cr(tmp_path, replacement, host)
    standalone = _load_cr(tmp_path, replacement)
    assert standalone.blocking == {"stop"}
    assert standalone.abstain_verdict == "unsure"


def test_code_review_custom_labels_and_disabled_abstain(tmp_path: Path) -> None:
    spec = _load_cr(
        tmp_path,
        'verdicts = ["drop", "nit", "important"]\n'
        'drop_verdict = "drop"\nabstain_verdict = false\nvote_quantile = 0\n',
    )
    assert spec.verdicts == ("drop", "nit", "important")
    assert spec.drop_verdict == "drop" and spec.abstain_verdict is None
    assert spec.vote_quantile == 0.0
    assert _load_cr(tmp_path, 'abstain_verdict = "skip"\n').abstain_verdict == "skip"


@pytest.mark.parametrize(
    ("body", "where"),
    [
        ('verdicts = ["drop", "nit", "important"]\n', "drop_verdict"),
        ('abstain_verdict = "nit"\n', "abstain_verdict"),
        (
            'verdicts = ["unsure", "nit", "important"]\ndrop_verdict = "unsure"\n',
            "abstain_verdict",
        ),
        ('abstain_verdict = "important"\n', "abstain_verdict"),
        ('abstain_verdict = "  "\n', "abstain_verdict"),
        ("abstain_verdict = 1\n", "abstain_verdict"),
        ('drop_verdict = "important"\n', "drop_verdict"),
        ('drop_verdict = "gone"\n', "drop_verdict"),
        ('verdicts = ["nit", "nit"]\ndrop_verdict = false\n', "verdicts"),
        ('blocking = ["gone"]\n', "blocking"),
    ],
)
def test_code_review_label_overlaps_raise_config_error(
    tmp_path: Path, body: str, where: str
) -> None:
    with pytest.raises(ConfigError, match=rf"code_review\.{where}"):
        _load_cr(tmp_path, body)


def test_project_reminder_config_loading_and_validation(tmp_path: Path) -> None:
    spec = _load_cr(tmp_path, 'pass_reminder = ""\nfail_reminder = "  repo fail  "\n')
    assert spec.pass_reminder == "" and spec.fail_reminder == "repo fail"
    for key in ("pass_reminder", "fail_reminder"):
        for bad in (f"{key} = false\n", f'{key} = "bad\\u0000text"\n'):
            with pytest.raises(ConfigError, match=rf"code_review\.{key}"):
                _load_cr(tmp_path, bad)


def test_choice_reminder_optional_project_load_and_code_review_merge(
    tmp_path: Path, git_repo: Any
) -> None:
    cfg = tmp_path / "choices.toml"
    cfg.write_text(
        "[classifiers.check]\n"
        'question = "Pass?"\n'
        "choices = [\n"
        '  {name = "pass", meaning = "ok", reminder = "  "},\n'
        '  {name = "reject", meaning = "no", reminder = "  Fix root cause.  "},\n'
        "]\n",
        encoding="utf-8",
    )
    proj = load_project_config(cfg)
    assert [(c.name, c.reminder) for c in proj.classifiers["check"].choices] == [
        ("pass", ""),
        ("reject", "Fix root cause."),
    ]
    cfg.write_text(f"[classifiers.check]\nrules = []\n{_CHOICES}")
    override = load_project_config(cfg, defaults=proj).classifiers["check"]
    assert override.question == "Pass?"
    assert [c.name for c in override.choices] == ["a", "b"]
    cfg.write_text("[classifiers.check]\nchoices = []\n")
    with pytest.raises(ConfigError, match="expected at least 2 entries"):
        load_project_config(cfg, defaults=proj)

    _assert_bad_project(
        tmp_path,
        "bad_choice_rem",
        '[classifiers.check]\nquestion = "q"\n'
        'choices = [{name = "a", meaning = "A", reminder = "x\\u0000y"}, {name = "b", meaning = "B"}]\n',
        r"choices\[0\]\.reminder",
    )

    git_repo.commit("no_cfg", files={"app.py": "x = 1\n"})
    git_repo.branch("feat")
    git_repo.commit("feat_change", files={"app.py": "x = 2\n"})
    assert load_optional_project_config(_git_src(git_repo.path, "main", "feat")) is None
    with pytest.raises(RefusalError, match="not an ancestor"):
        load_optional_project_config(
            _git_src(git_repo.path, "main", "feat", config_ref="feat")
        )

    git_repo.checkout("main")
    git_repo.write("real.toml", "[code_review]\n")
    (git_repo.path / "agentkit.review.toml").symlink_to("real.toml")
    git_repo.commit("sym")
    with pytest.raises(ConfigError, match="not a regular file"):
        load_optional_project_config(_git_src(git_repo.path))

    (tmp_path / "host_r.md").write_text("HOST_R\n", encoding="utf-8")
    (tmp_path / "repo_r.md").write_text("REPO_R\n", encoding="utf-8")
    host_cr = _load_cr(
        tmp_path,
        'rules = ["host_r.md"]\nvote_quantile = 0.5\n'
        'verdicts = ["drop", "nit", "important"]\ndrop_verdict = "drop"\n'
        'fail_reminder = "host fail"\npass_reminder = "host pass"\n',
    )
    merged = _load_cr(
        tmp_path,
        'rules = ["repo_r.md"]\npass_reminder = ""\nreview_md = false\n',
        host_cr,
    )
    assert merged.rules_text == "REPO_R"
    assert merged.vote_quantile == 0.5
    assert merged.verdicts == ("drop", "nit", "important")
    assert merged.drop_verdict == "drop"
    assert merged.fail_reminder == "host fail"
    assert merged.pass_reminder == ""
    assert merged.review_md is False

    with pytest.raises(ConfigError, match=r"code_review\.blocking"):
        _load_cr(tmp_path, 'blocking = ["not_real"]\ndrop_verdict = false\n', host_cr)
