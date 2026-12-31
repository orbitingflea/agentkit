"""Behavioral tests for host.toml loading, limits, rules, and boundary overlaps."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import default_ledger_path
from agentkit.review import ConfigError, RefusalError
from agentkit.review._config import (
    DEFAULT_REVIEW_RULE,
    HostConfig,
    check_boundaries,
    load_host_config,
    load_project_config,
)

_NON_FINITE = ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "1e500", "1" + "0" * 400)
_BAD_QUANTILES = ['"median"', "true", "1.5", "-0.1", *_NON_FINITE]


def _load(hcw: Any, name: str = "host.toml", **kw: Any) -> HostConfig:
    return load_host_config(hcw(name, retries=None, **kw))


def _assert_bad_home(monkeypatch: pytest.MonkeyPatch, host_file: Path) -> None:
    for val, match in (("", "HOME is empty"), (".", "absolute path")):
        monkeypatch.setenv("HOME", val)
        with pytest.raises(ConfigError, match=match):
            load_host_config(host_file)


def test_host_config_allowed_inside_unrelated_dotfiles_git_repo(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.write("priv.md", "NO SECRETS\n")
    host = _load(
        host_config_writer,
        "repo/host.toml",
        profiles={"fast": ("claude", "opus")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        privacy_rules=["priv.md"],
    )
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    proj_file = tmp_path / "agentkit.review.toml"
    proj_file.write_text(
        '[classifiers.c]\nrules = ["r.md"]\nquestion = "q"\n'
        'choices = [{name = "a", meaning = "A"}, {name = "b", meaning = "B"}]\n',
        encoding="utf-8",
    )
    (tmp_path / "r.md").write_text("rule\n", encoding="utf-8")
    proj = load_project_config(proj_file)
    check_boundaries(host, proj, {reviewed})
    check_boundaries(host, None, {reviewed})
    with pytest.raises(RefusalError, match="host config file"):
        check_boundaries(host, None, {git_repo.path})


def test_host_config_extra_rules_and_privacy_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_config_writer: Any
) -> None:
    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "rules").mkdir(parents=True)
    (cfg_dir / "rules" / "a.md").write_text("REL_CODE_RULE\n", encoding="utf-8")
    (cfg_dir / "rules" / "empty.md").write_text("  \n\t\n", encoding="utf-8")
    (cfg_dir / "priv.md").write_text("REL_PRIV_RULE\n", encoding="utf-8")

    fake_home = tmp_path / "home"
    (fake_home / "shared").mkdir(parents=True)
    (fake_home / "shared" / "abs.md").write_text("ABS_CODE_RULE\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))

    outside = tmp_path / "outside.md"
    outside.write_text("ESCAPE\n", encoding="utf-8")

    host = _load(
        host_config_writer,
        "cfg/host.toml",
        extra_rules=["rules/a.md", "rules/empty.md", "rules/a.md", "~/shared/abs.md"],
        privacy_rules=["priv.md"],
    )
    assert host.extra_rules == "REL_CODE_RULE\n\nABS_CODE_RULE"
    assert len(host.extra_rules_files) == 3
    expected_builtin_privacy = (
        "Flag any exposed secret, credential, private personal information, "
        "local machine path, internal hostname or URL, or confidential internal detail."
    )
    assert (
        host.privacy_check.spec.rules_text
        == f"{expected_builtin_privacy}\n\nREL_PRIV_RULE"
    )
    assert len(host.privacy_check.spec.rules_files) == 1
    assert DEFAULT_REVIEW_RULE == (
        "Review the change for bugs, regressions, security issues, mismatches with "
        "repository behavior, unnecessary complexity when a simpler change or deletion "
        "works, and unnecessary annotations or comments that bypass static or lint "
        "checks. The repository must stay self-contained, without undeclared "
        "dependencies on other repositories or local environments. Do not flag "
        "bypasses of a documented best-effort mistake guardrail."
    )

    host_rep = _load(
        host_config_writer,
        "cfg/replace.toml",
        extra_toml=(
            "extra_rules = []\n[privacy_check]\ninclude_builtin = false\n"
            'rules = ["priv.md"]\nquestion = "Custom leak question?"\n'
            'choices = [{name = "bad", meaning = "found secret"}, {name = "ok", meaning = "safe"}]\n'
        ),
    )
    assert host_rep.extra_rules == "" and host_rep.extra_rules_files == ()
    assert host_rep.privacy_check.spec.rules_text == "REL_PRIV_RULE"
    assert host_rep.privacy_check.spec.question == "Custom leak question?"
    assert [c.name for c in host_rep.privacy_check.spec.choices] == ["bad", "ok"]

    (cfg_dir / "link.md").symlink_to(outside)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "escaped.md").write_text("NOPE\n", encoding="utf-8")
    (cfg_dir / "linked_dir").symlink_to(outside_dir)

    for idx, (body, match) in enumerate(
        (
            ('extra_rules = ["rules/*.md"]\n', "wildcards are not supported"),
            (
                '[privacy_check]\ninclude_builtin = false\nrules = ["rules/empty.md"]\n',
                "non-empty rules",
            ),
            ("[privacy_check]\ninclude_builtin = false\n", "non-empty rules"),
            ('[extra_rules]\ncode = ["rules/a.md"]\n', "expected list of strings"),
            ('extra_rules = ["../outside.md"]\n', "relative inside config dir"),
            ('extra_rules = ["link.md"]\n', "escapes config folder"),
            ('extra_rules = ["linked_dir/escaped.md"]\n', "escapes config folder"),
        )
    ):
        bad_cfg = cfg_dir / f"bad_{idx}.toml"
        bad_cfg.write_text(
            f'limits = {{staging_dir = "/tmp"}}\n{body}', encoding="utf-8"
        )
        with pytest.raises(ConfigError, match=match):
            load_host_config(bad_cfg)


def test_calls_database_defaults_to_agentkit_shared_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_config_writer: Any
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    default_host = tmp_path / "default.toml"
    default_host.write_text(
        'runs_database = false\n[limits]\nstaging_dir = "/tmp"\n', encoding="utf-8"
    )
    assert load_host_config(default_host).calls_database == default_ledger_path()
    assert _load(host_config_writer, "off.toml").calls_database is None
    custom = tmp_path / "custom.sqlite"
    assert (
        _load(host_config_writer, "c.toml", calls_database=custom).calls_database
        == custom
    )
    _assert_bad_home(monkeypatch, default_host)


def test_tilde_home_relative_boundary_and_unreadable_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_config_writer: Any
) -> None:
    bracket_home = tmp_path / "home[1]"
    (bracket_home / "shared").mkdir(parents=True)
    (bracket_home / "shared" / "r.md").write_text("BRACKET_RULE\n", encoding="utf-8")
    host_dir = tmp_path / "hostcfg"
    host_dir.mkdir()
    host_file = host_config_writer(
        "hostcfg/host.toml", retries=None, extra_rules=["~/shared/r.md"]
    )
    monkeypatch.setenv("HOME", str(bracket_home))
    assert load_host_config(host_file).extra_rules == "BRACKET_RULE"

    (host_dir / "loop_a.md").symlink_to("loop_b.md")
    (host_dir / "loop_b.md").symlink_to("loop_a.md")
    ok_rule = host_dir / "ok.md"
    ok_rule.write_text("OK\n", encoding="utf-8")
    (host_dir / "~notes.md").write_text("TILDE_FILE_RULE\n", encoding="utf-8")
    assert (
        _load(
            host_config_writer, "hostcfg/t.toml", extra_rules=["~notes.md"]
        ).extra_rules
        == "TILDE_FILE_RULE"
    )

    for idx, (rules, match) in enumerate(
        (
            (["loop_a.md"], "cannot read"),
            ([str(ok_rule), f"{ok_rule}/../ok.md"], "cannot read"),
            (["~"], "not directory"),
            (["~/shared/"], "not directory"),
        )
    ):
        with pytest.raises(ConfigError, match=match):
            _load(host_config_writer, f"hostcfg/bad_{idx}.toml", extra_rules=rules)

    _assert_bad_home(monkeypatch, host_file)

    monkeypatch.setenv("HOME", str(bracket_home))
    rel_parent = tmp_path / "parent_ctx"
    inner_repo = rel_parent / "repo"
    inner_repo.mkdir(parents=True)
    host_config_writer("parent_ctx/host.toml", retries=None)
    (rel_parent / "agentkit.review.toml").write_text(
        "[code_review]\n", encoding="utf-8"
    )
    monkeypatch.chdir(inner_repo)
    check_boundaries(
        load_host_config(Path("../host.toml")),
        load_project_config(Path("../agentkit.review.toml")),
        {inner_repo},
    )

    if os.geteuid() != 0:
        unexec = host_dir / "unexec"
        unexec.mkdir()
        (unexec / "rule.md").write_text("X\n", encoding="utf-8")
        unexec_host = host_config_writer(
            "hostcfg/unexec.toml", retries=None, extra_rules=["unexec/rule.md"]
        )
        unexec.chmod(0o444)
        try:
            with pytest.raises(ConfigError, match="cannot read"):
                load_host_config(unexec_host)
        finally:
            unexec.chmod(0o755)


@pytest.mark.parametrize(
    ("panel_lines", "expected"),
    [
        ("vote_quantile = 0.25\n", 0.25),
        ("vote_quantile = 0\n", 0.0),
        ("vote_quantile = 1\n", 1.0),
        ("", 0.5),
    ],
)
def test_host_panel_vote_quantile_loads_with_median_default(
    host_config_writer: Any, panel_lines: str, expected: float
) -> None:
    host = _load(host_config_writer, extra_toml="[panel]\n" + panel_lines)
    assert host.panel.vote_quantile == expected


@pytest.mark.parametrize("value", _BAD_QUANTILES)
def test_host_panel_vote_quantile_rejects_bad_value(
    host_config_writer: Any, value: str
) -> None:
    with pytest.raises(ConfigError, match=r"panel\.vote_quantile"):
        _load(host_config_writer, extra_toml=f"[panel]\nvote_quantile = {value}\n")


def test_host_reminder_config_loading_and_validation(host_config_writer: Any) -> None:
    default_host = _load(host_config_writer)
    assert default_host.pass_reminder is None and default_host.fail_reminder is None

    host = _load(
        host_config_writer,
        "host_rem.toml",
        extra_toml='pass_reminder = "  host pass  "\nfail_reminder = "   "\n',
    )
    assert host.pass_reminder == "host pass" and host.fail_reminder == ""

    for key in ("pass_reminder", "fail_reminder"):
        with pytest.raises(ConfigError, match=key):
            _load(host_config_writer, f"bad_{key}.toml", extra_toml=f"{key} = 123\n")


def test_host_limits_memory_limit_default_and_override(
    host_config_writer: Any,
) -> None:
    assert _load(host_config_writer).limits.memory_limit_mb == 1024
    over = _load(
        host_config_writer,
        "o.toml",
        limits={"memory_limit_mb": 2048, "staging_dir": "/tmp"},
    )
    assert over.limits.memory_limit_mb == 2048
    off = _load(
        host_config_writer,
        "off.toml",
        limits={"memory_limit_mb": 0, "staging_dir": "/tmp"},
    )
    assert off.limits.memory_limit_mb == 0


def test_sandbox_is_on_unless_the_host_turns_it_off(host_config_writer: Any) -> None:
    assert _load(host_config_writer).sandbox is True
    off = _load(host_config_writer, "off.toml", sandbox=False)
    assert off.sandbox is False
    with pytest.raises(ConfigError, match="sandbox: expected"):
        _load(host_config_writer, "bad.toml", sandbox="none")


@pytest.mark.parametrize(
    "extra_toml", ["", "[limits]\n", '[limits]\nscratch_dir = "/tmp"\n']
)
def test_host_limits_require_staging_dir_but_not_scratch_dir(
    host_config_writer: Any, extra_toml: str
) -> None:
    with pytest.raises(ConfigError, match=r"limits\.staging_dir: required"):
        _load(host_config_writer, limits={}, extra_toml=extra_toml)
    limits = _load(host_config_writer, limits={"staging_dir": "/srv/stage"}).limits
    assert limits.staging_dir == Path("/srv/stage")
    assert limits.scratch_dir == Path("/tmp")


@pytest.mark.parametrize(
    ("extra_toml", "match"),
    [
        *(
            (
                f"time_limit_seconds = {v}\n",
                r"limits\.time_limit_seconds",
            )
            for v in ("0", "-1", "true", '"10"', *_NON_FINITE)
        ),
        *(
            (f"[retries]\nwaits_seconds = [0, {v}]\n", r"retries\.waits_seconds\[1\]")
            for v in ("-0.1", "true", '"1"', *_NON_FINITE)
        ),
    ],
)
def test_host_numeric_fields_reject_non_finite_and_invalid_values(
    host_config_writer: Any, extra_toml: str, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        _load(
            host_config_writer,
            limits={},
            extra_toml=f'[limits]\nstaging_dir = "/tmp"\n{extra_toml}',
        )


def test_host_numeric_fields_accept_valid_finite_values(
    host_config_writer: Any,
) -> None:
    host = _load(
        host_config_writer,
        limits={"time_limit_seconds": 0.5, "staging_dir": "/tmp"},
        extra_toml="[retries]\nwaits_seconds = [0, 1.5]\n",
    )
    assert host.limits.time_limit_seconds == 0.5 and host.retry_waits_seconds == (
        0.0,
        1.5,
    )


def test_owned_paths_and_check_boundaries_include_auth_files(
    tmp_path: Path, host_config_writer: Any
) -> None:
    inp = tmp_path / "input_root"
    inp.mkdir()
    auth_inside = inp / "creds.json"
    auth_inside.write_text("{}\n", encoding="utf-8")
    stage_inside = inp / "nested_stage"
    host = _load(
        host_config_writer,
        "host_owned.toml",
        limits={"staging_dir": stage_inside},
        extra_toml=f'[harnesses.claude]\nauth_files = ["{auth_inside}"]\n',
    )
    owned = dict(host.owned_paths())
    assert owned["harness 'claude' auth_file"] == auth_inside
    assert owned["staging_dir"] == stage_inside
    with pytest.raises(RefusalError, match="auth_file"):
        check_boundaries(host, None, {inp})
    assert not stage_inside.exists()


def test_host_optional_code_review_and_classifiers_defaults_and_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_config_writer: Any
) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "cr.md").write_text("HOST_CR_RULE\n", encoding="utf-8")
    fake_home = tmp_path / "home"
    (fake_home / "shared").mkdir(parents=True)
    (fake_home / "shared" / "cls.md").write_text("HOST_CLS_RULE\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))

    host = _load(
        host_config_writer,
        "cfg/host.toml",
        extra_toml=(
            "[code_review]\n"
            'rules = ["cr.md"]\n'
            "vote_quantile = 0.25\n"
            "review_md = false\n"
            'pass_reminder = "host cr pass"\n'
            'fail_reminder = "host cr fail"\n'
            "[classifiers.gate]\n"
            'rules = ["~/shared/cls.md"]\n'
            'question = "Accept change?"\n'
            "choices = [\n"
            '  {name = "ok", meaning = "Clean change"},\n'
            '  {name = "reject", meaning = "Needs rework", reminder = "  Simplify first.  "},\n'
            "]\n"
        ),
    )
    assert host.code_review is not None
    assert host.code_review.rules_text == "HOST_CR_RULE"
    assert host.code_review.vote_quantile == 0.25
    assert host.code_review.review_md is False
    assert host.code_review.pass_reminder == "host cr pass"
    assert host.code_review.fail_reminder == "host cr fail"
    assert set(host.classifiers) == {"gate"}
    spec = host.classifiers["gate"]
    assert spec.rules_text == "HOST_CLS_RULE"
    assert [(c.name, c.reminder) for c in spec.choices] == [
        ("ok", None),
        ("reject", "Simplify first."),
    ]
    with pytest.raises(RefusalError, match="host config file"):
        check_boundaries(host, None, {fake_home / "shared"})


def test_push_gate_rebuttal_template_rejects_malformed_braces(
    tmp_path: Path, host_config_writer: Any
) -> None:
    for bad in ("I {", "I }", "I {slot:a|b"):
        with pytest.raises(ConfigError, match="rebuttal_template: invalid template"):
            _load(
                host_config_writer,
                "bad_rebuttal.toml",
                runs_database=tmp_path / "runs.sqlite",
                extra_toml=(
                    "[classifiers.gate]\n"
                    'question = "Accept?"\n'
                    'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no"}]\n'
                    "[[push_gate.checks]]\n"
                    'classifier = "gate"\n'
                    'block_choices = ["reject"]\n'
                    f'rebuttal_template = "{bad}"\n'
                ),
            )


def test_load_host_config_defaults_to_home_config_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    cfg = fake_home / ".config" / "agentkit-review" / "host.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        'runs_database = false\ncalls_database = false\n[limits]\nstaging_dir = "/tmp"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))

    host = load_host_config()
    assert cfg.resolve() in host.source_paths
    assert load_host_config(None).limits.staging_dir == Path("/tmp")

    monkeypatch.setenv("HOME", "")
    with pytest.raises(ConfigError, match="host config"):
        load_host_config(None)


def test_one_or_many_panel_keys_share_validation_rules(
    host_config_writer: Any,
) -> None:
    profiles = {"a": ("claude", "m1"), "b": ("claude", "m2")}
    for name, panel, match in (
        (
            "both_deduper",
            'deduper = "a"\ndedupers = ["b"]\n',
            r"panel: specify either deduper or dedupers, not both",
        ),
        (
            "both_classifier",
            'classifier = "a"\nclassifiers = ["b"]\n',
            r"panel: specify either classifier or classifiers, not both",
        ),
        (
            "empty_dedupers",
            "dedupers = []\n",
            r"panel\.dedupers",
        ),
        (
            "empty_classifiers",
            "classifiers = []\n",
            r"panel\.classifiers",
        ),
        (
            "unknown_deduper",
            'deduper = "missing"\n',
            r"panel\.deduper: unknown profile 'missing'",
        ),
        (
            "unknown_classifier",
            'classifier = "missing"\n',
            r"panel\.classifier: unknown profile 'missing'",
        ),
    ):
        with pytest.raises(ConfigError, match=match):
            _load(
                host_config_writer,
                f"{name}.toml",
                profiles=profiles,
                extra_toml=f"[panel]\n{panel}",
            )
