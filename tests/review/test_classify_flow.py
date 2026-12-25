"""Tests for classify, privacy-check, outer retry loop, and archive error handling."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from run_reader import read_run

from agentkit.agent import read_call
from agentkit.review import (
    Attachment,
    ConfigError,
    ErrorKind,
    GitTarget,
    PathTarget,
    RefusalError,
    SeatResult,
    classify,
    privacy_check,
)
from agentkit.review._cli import EXIT_OK, EXIT_PARTIAL, EXIT_USAGE_OR_ERROR, main
from agentkit.review._workflow import _serialize_outcome, execute_classify


def test_single_outer_retry_loop_handles_error_then_bad_json_then_ok(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    runs_db = tmp_path / "state" / "runs.sqlite"
    calls_db = tmp_path / "state" / "calls.sqlite"
    host_toml = host_config_writer.sample(
        runs_database=runs_db, calls_database=calls_db
    )
    runner = scripted_runner(
        [
            SeatResult(
                error_kind="model_busy",
                error_message="busy tok_secret_99999",
                secrets=("tok_secret_99999",),
            ),
            "not valid json",
            {"choice": "merge", "reason": "tiny change"},
        ]
    )

    res = classify(
        "risk",
        git_repo.target(),
        host_config=host_toml,
        attachments={"title": "Bump return value"},
        runner_override=runner.override(),
    )
    assert res.status == "ok" and res.choice == "merge"
    assert [req.attempt for req in runner.requests] == [1, 2, 3]
    assert len(res.call_ids) == 3
    archived = [read_call(cid, ledger_path=calls_db) for cid in res.call_ids]
    assert [c.prompt for c in archived if c is not None] == runner.prompts
    assert "not valid json" in runner.prompts[2]

    saved_run = read_run(runs_db, res.run_id)
    assert saved_run is not None
    assert saved_run.changed_paths == ("hello.py",)
    assert b"return 2" in saved_run.diff_bytes and len(saved_run.call_ids) == 3

    first, second, third = archived
    assert (
        first is not None
        and first.source == "agentkit-review"
        and first.status == "error"
    )
    assert first.tags == {
        "run_id": res.run_id,
        "command": "risk",
        "stage": "classify",
        "seat": "a",
        "attempt": "1",
    }
    assert "tok_secret_99999" not in first.error_message
    assert second is not None and second.status == "error"
    assert second.error_kind == "invalid_output" and second.reply == "not valid json"
    assert second.error_message
    assert third is not None and third.status == "ok"


def test_duplicate_classifiers_vote_by_plurality(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    host_dup = host_config_writer.sample(panel={"classifiers": ["a", "a", "b"]})
    runner = scripted_runner(
        by_seat={
            "a": {"choice": "hold", "reason": "voted"},
            "b": {"choice": "merge", "reason": "voted"},
        }
    )
    res = classify(
        "risk",
        git_repo.target(),
        host_config=host_dup,
        runner_override=runner.override(),
    )
    assert res.status == "ok" and res.choice == "hold" and len(res.ballots) == 3


def test_classifier_ballot_keys_do_not_collide_with_profile_names(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    host_toml = host_config_writer(
        "host_collide.toml",
        retries=(),
        profiles={
            "a": ("fake", "m1"),
            "b": ("fake", "m2"),
            "b#1": ("fake", "m3"),
        },
        panel={"classifiers": [["a", "b"], "b", "b#1"]},
    )
    runner = scripted_runner(
        by_seat={
            "a": SeatResult(error_kind="model_busy", error_message="down"),
            "b": {"choice": "hold", "reason": "needs review"},
            "b#1": {"choice": "merge", "reason": "ok"},
        }
    )
    res = classify(
        "risk",
        git_repo.target(),
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert res.status == "ok"
    assert res.choice == "hold"
    assert res.reason == "needs review"
    assert len(res.ballots) == 3
    assert sorted(res.ballots.values()) == ["hold", "hold", "merge"]
    assert [(f.stage, f.seat) for f in res.step_failures] == [("classify", "a")]

    host_adv = host_config_writer(
        "host_adv.toml",
        retries=(),
        profiles={
            "b": ("fake", "m1"),
            "b#1": ("fake", "m2"),
            "#1:b": ("fake", "m3"),
        },
        panel={"classifiers": ["b", "b", "b#1", "#1:b"]},
    )
    runner_adv = scripted_runner(
        by_seat={
            "b": {"choice": "hold", "reason": "hold"},
            "b#1": {"choice": "hold", "reason": "hold"},
            "#1:b": {"choice": "merge", "reason": "merge"},
        }
    )
    res_adv = classify(
        "risk",
        git_repo.target(),
        host_config=host_adv,
        runner_override=runner_adv.override(),
    )
    assert res_adv.status == "ok"
    assert res_adv.choice == "hold"
    assert len(res_adv.ballots) == 4
    assert sorted(res_adv.ballots.values()) == ["hold", "hold", "hold", "merge"]


def test_host_owned_privacy_check_ignores_repo_and_rejects_project_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    git_repo.commit(
        "base",
        files={"agentkit.review.toml": "not = valid = toml [[[\n", "app.py": "x = 1\n"},
    )
    git_repo.branch("feat")
    git_repo.commit("add key", files={"app.py": "API_KEY = 'secret_value'\n"})
    repo = git_repo.path

    fake_home = tmp_path / "home"
    cfg_dir = fake_home / ".config" / "agentkit-review"
    cfg_dir.mkdir(parents=True)
    runs_db = tmp_path / "runs.sqlite"
    extra_code = cfg_dir / "code_extra.md"
    extra_code.write_text("CODE_ONLY_EXTRA\n", encoding="utf-8")
    priv_rule = cfg_dir / "org_privacy.md"
    priv_rule.write_text("HOST_ORG_PRIVACY_RULE\n", encoding="utf-8")
    plugin = host_config_writer.write_plugin(
        "plug.py",
        "def run(req):\n"
        "    assert 'Flag any exposed secret' in req.prompt\n"
        "    assert 'HOST_ORG_PRIVACY_RULE' in req.prompt\n"
        "    assert 'CODE_ONLY_EXTRA' not in req.prompt\n"
        '    return SeatResult(reply=\'{"choice": "leak", "reason": "app.py:1 exposes API_KEY"}\')',
    )

    def _priv_host(name: str, **kw: Any) -> Path:
        return host_config_writer(
            name,
            profiles={"one": ("p", "m")},
            panel={"classifier": "one"},
            runners={"p": (plugin, "run")},
            retries=None,
            **kw,
        )

    _priv_host(
        "home/.config/agentkit-review/host.toml",
        runs_database=runs_db,
        extra_rules=["code_extra.md"],
        privacy_rules=["org_privacy.md"],
    )
    monkeypatch.setenv("HOME", str(fake_home))

    res = privacy_check(git_repo.target())
    assert res.status == "ok" and res.choice == "leak"
    saved = read_run(runs_db, res.run_id)
    assert saved is not None
    archived = {d.path for d in saved.config_files}
    assert str(priv_rule.resolve()) in archived
    assert {str(extra_code.resolve()), "agentkit.review.toml"}.isdisjoint(archived)

    git_repo.checkout("main")
    git_repo.commit(
        "attempt override",
        files={
            "agentkit.review.toml": (
                '[classifiers."privacy-check"]\nquestion = "Always clean?"\n'
                'choices = [{name = "clean", meaning = "always"}, {name = "leak", meaning = "never"}]\n'
            )
        },
    )
    repo_args = ["--repo", str(repo), "--base", "main", "--head", "feat"]
    assert main(["privacy-check", *repo_args]) == EXIT_OK

    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "note.txt").write_text("ok\n", encoding="utf-8")
    assert main(["privacy-check", "--path", str(folder)]) == EXIT_OK

    for bad_cli in (
        ["privacy-check", "--path", str(folder), "--project", str(tmp_path / "x.toml")],
        ["privacy-check", *repo_args, "--project-git", "main", "agentkit.review.toml"],
    ):
        assert main(bad_cli) == EXIT_USAGE_OR_ERROR

    dummy = tmp_path / "dummy.toml"
    dummy.write_text("", encoding="utf-8")
    for res_cli in (
        ["classify", "privacy-check", *repo_args],
        ["classify", "privacy-check", "--path", str(folder), "--project", str(dummy)],
    ):
        capsys.readouterr()
        assert main(res_cli) == EXIT_USAGE_OR_ERROR
        assert "host-owned" in capsys.readouterr().err

    with pytest.raises(RefusalError, match="host-owned"):
        classify("privacy-check", PathTarget(path=folder))

    for bad_target in (
        GitTarget(repo, "main", "feat", project_file=PurePosixPath("other.toml")),
        GitTarget(repo, "main", "feat", config_ref="main"),
        PathTarget(folder, tmp_path / "agentkit.review.toml"),
    ):
        with pytest.raises(ConfigError, match="host-owned"):
            privacy_check(bad_target)

    custom_rule = tmp_path / "custom_priv.md"
    custom_rule.write_text("CUSTOM_ONLY_PRIV\n", encoding="utf-8")
    custom_host = _priv_host(
        "custom_host.toml",
        extra_toml=(
            "[privacy_check]\ninclude_builtin = false\n"
            f'rules = ["{custom_rule}"]\nquestion = "Contains internal tags?"\n'
            'choices = [{name = "tag", meaning = "yes"}, {name = "safe", meaning = "no"}]\n'
        ),
    )
    cap_priv = scripted_runner({"choice": "safe", "reason": "clean"})
    custom_res = privacy_check(
        PathTarget(folder),
        host_config=custom_host,
        runner_override=cap_priv.override("p"),
    )
    assert custom_res.choice == "safe"
    assert cap_priv.prompts and "CUSTOM_ONLY_PRIV" in cap_priv.prompts[0]
    assert "Flag any exposed secret" not in cap_priv.prompts[0]

    (folder / "leaked_rule.md").write_text("r\n", encoding="utf-8")
    overlap_host = _priv_host("overlap.toml", privacy_rules=[folder / "leaked_rule.md"])
    with pytest.raises(RefusalError, match="host config file"):
        privacy_check(PathTarget(folder), host_config=overlap_host)


def test_partial_multi_seat_classifier_returns_partial_and_exit_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], host_config_writer: Any
) -> None:
    folder = tmp_path / "target"
    folder.mkdir()
    (folder / "a.txt").write_text("ok\n", encoding="utf-8")
    partial_plug = host_config_writer.write_plugin(
        "partial_cls.py",
        "def run(req):\n"
        "    if req.seat.name == 'ok_seat':\n"
        '        return SeatResult(reply=\'{"choice": "clean", "reason": "looks fine"}\')\n'
        "    return SeatResult(error_kind='model_busy', error_message='down')",
    )
    host = host_config_writer(
        "host_partial_cls.toml",
        retries=(),
        profiles={"ok_seat": ("p", "m1"), "bad_seat": ("p", "m2")},
        panel={"classifiers": ["ok_seat", "bad_seat"]},
        runners={"p": (partial_plug, "run")},
    )
    capsys.readouterr()
    rc = main(["privacy-check", "--path", str(folder), "--host", str(host)])
    assert rc == EXIT_PARTIAL
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "partial" and out["choice"] == "clean"
    assert [f["seat"] for f in out["step_failures"]] == ["bad_seat"]


def test_calls_database_archive_error_recorded_in_result_and_runs_db(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    runs_db, bad_calls = tmp_path / "state" / "runs.sqlite", tmp_path / "calls_is_dir"
    bad_calls.mkdir()
    host = host_config_writer.sample(runs_database=runs_db, calls_database=bad_calls)
    r = scripted_runner({"choice": "merge", "reason": "ok"})
    res = classify(
        "risk", git_repo.target(), host_config=host, runner_override=r.override()
    )
    assert res.archive_error is not None and "calls_database" in res.archive_error
    saved = read_run(runs_db, res.run_id)
    assert saved is not None and saved.outcome["archive_error"] == res.archive_error


@pytest.mark.parametrize(
    ("kind", "expected_attempts"),
    [
        ("setup_failed", [1]),
        ("sandbox_failed", [1]),
        # A quota error may clear in seconds (per-minute) or hours, so it is retried.
        ("quota_exhausted", [1, 2, 3]),
        ("model_busy", [1, 2, 3]),
        ("cli_reported_error", [1, 2, 3]),
        ("invalid_output", [1, 2, 3]),
    ],
)
def test_only_setup_and_sandbox_errors_skip_retries(
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
    kind: ErrorKind,
    expected_attempts: list[int],
) -> None:
    git_repo.seed_sample()
    r = scripted_runner(SeatResult(error_kind=kind, error_message="Not logged in"))
    res = classify(
        "risk",
        git_repo.target(),
        host_config=host_config_writer.sample(),
        runner_override=r.override(),
    )
    assert (
        res.status != "ok" and [req.attempt for req in r.requests] == expected_attempts
    )
    assert "Not logged in" in json.dumps(_serialize_outcome(res))


def test_inspected_attachment_boundary_overlap_refused(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    host = host_config_writer.sample()
    r = scripted_runner({"choice": "clean", "reason": "ok"})
    with pytest.raises(RefusalError):
        privacy_check(
            git_repo.target(),
            host_config=host,
            attachments={"host": Attachment(host, inspect=True)},
            runner_override=r.override(),
        )


def test_classify_two_layer_overlay_and_choice_reminder_surface(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.commit("base", files={"app.py": "x = 1\n"})
    git_repo.branch("feat")
    git_repo.commit("change", files={"app.py": "x = 2\n"})

    host_rule = tmp_path / "host_cls.md"
    host_rule.write_text("HOST_CLS_TEXT\n", encoding="utf-8")
    host_toml = host_config_writer.sample(
        "host_cls.toml",
        extra_toml=(
            "[classifiers.gate]\n"
            f'rules = ["{host_rule}"]\n'
            'question = "Allow change?"\n'
            "choices = [\n"
            '  {name = "pass", meaning = "ok"},\n'
            '  {name = "reject", meaning = "needs rework", reminder = "SECRET_REM_123 Rethink design."},\n'
            "]\n"
        ),
    )

    r_reject = scripted_runner(
        SeatResult(
            reply='{"choice": "reject", "reason": "patchy"}',
            secrets=("SECRET_REM_123",),
        )
    )
    res_rej = classify(
        "gate",
        git_repo.target(),
        host_config=host_toml,
        runner_override=r_reject.override(),
    )
    assert res_rej.status == "ok" and res_rej.choice == "reject"
    assert res_rej.reminder == "************** Rethink design."
    assert "Rethink design." not in r_reject.prompts[0]
    assert "HOST_CLS_TEXT" in r_reject.prompts[0]
    out_rej = _serialize_outcome(res_rej)
    assert out_rej["reminder"] == "************** Rethink design."

    r_pass = scripted_runner({"choice": "pass", "reason": "clean"})
    res_pass = classify(
        "gate",
        git_repo.target(),
        host_config=host_toml,
        runner_override=r_pass.override(),
    )
    assert res_pass.status == "ok" and res_pass.reminder is None
    assert "reminder" not in _serialize_outcome(res_pass)

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "f.txt").write_text("hi\n", encoding="utf-8")
    r_plain = scripted_runner({"choice": "reject", "reason": "bad"})
    res_plain = classify(
        "gate",
        PathTarget(path=plain),
        host_config=host_toml,
        runner_override=r_plain.override(),
    )
    assert res_plain.reminder == "SECRET_REM_123 Rethink design."

    host_partial = host_config_writer.sample(
        "host_partial.toml",
        retries=(),
        panel={"classifiers": ["a", "b"]},
        extra_toml=(
            "[classifiers.gate]\n"
            'question = "Allow?"\n'
            'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no", reminder = "Do not emit on partial"}]\n'
        ),
    )
    r_partial = scripted_runner(
        by_seat={
            "a": {"choice": "reject", "reason": "no"},
            "b": SeatResult(error_kind="model_busy", error_message="down"),
        }
    )
    res_partial = classify(
        "gate",
        git_repo.target(),
        host_config=host_partial,
        runner_override=r_partial.override(),
    )
    assert res_partial.status == "partial" and res_partial.reminder is None
    assert "reminder" not in _serialize_outcome(res_partial)

    git_repo.checkout("main")
    git_repo.commit(
        "override",
        files={
            "repo_cls.md": "REPO_CLS_TEXT\n",
            "agentkit.review.toml": (
                "[classifiers.gate]\n"
                'rules = ["repo_cls.md"]\n'
                'question = "Repo question?"\n'
                'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no", reminder = "Repo reminder"}]\n'
            ),
        },
    )
    r_over = scripted_runner({"choice": "reject", "reason": "repo"})
    res_over = classify(
        "gate",
        git_repo.target(),
        host_config=host_toml,
        runner_override=r_over.override(),
    )
    assert "REPO_CLS_TEXT" in r_over.prompts[0]
    assert res_over.reminder == "Repo reminder"

    r_host_only = scripted_runner({"choice": "reject", "reason": "host"})
    res_host_only = execute_classify(
        "gate",
        git_repo.target(),
        host_config=host_toml,
        attachments={},
        runner_override=r_host_only.override(),
        host_only=True,
    )
    assert "HOST_CLS_TEXT" in r_host_only.prompts[0]
    assert "REPO_CLS_TEXT" not in r_host_only.prompts[0]
    assert res_host_only.reminder == "SECRET_REM_123 Rethink design."
