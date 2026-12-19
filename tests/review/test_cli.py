"""Tests for CLI entry point, exit codes, plain-folder mode, and argument checks."""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import pytest

from agentkit.review._cli import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_PARTIAL,
    EXIT_USAGE_OR_ERROR,
    entrypoint,
    main,
)


def test_cli_exit_codes_0_1_2_3(
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    repo = git_repo.seed_sample()

    def _host(name: str, body: str) -> Path:
        plug = host_config_writer.write_plugin(f"{name}.py", body)
        return host_config_writer.sample(
            f"{name}.toml", runners={"fake": (plug, "call")}
        )

    host_toml = _host(
        "ok",
        'def call(req): return SeatResult(reply=\'{"choice": "hold", "reason": "ok"}\')',
    )
    for missing_rev_args in (
        ["classify", "risk", "--repo", str(repo)],
        ["classify", "risk", "--repo", str(repo), "--base", "main"],
        ["classify", "risk", "--repo", str(repo), "--head", "feat"],
        ["code-review", "--repo", str(repo), "--base", "main"],
        ["privacy-check", "--repo", str(repo), "--base", "main"],
    ):
        capsys.readouterr()
        assert main(missing_rev_args) == EXIT_USAGE_OR_ERROR
        assert "--repo requires --base and --head" in capsys.readouterr().err

    repo_args = ["--repo", str(repo), "--base", "main", "--head", "feat"]
    assert (
        main(["classify", "nope", *repo_args, "--host", str(host_toml)])
        == EXIT_USAGE_OR_ERROR
    )
    assert main(["classify", "risk", *repo_args, "--host", str(host_toml)]) == EXIT_OK

    host_bad = _host(
        "bad",
        'def call(req): return SeatResult(error_kind="model_busy", error_message="down")',
    )
    assert (
        main(["classify", "risk", *repo_args, "--host", str(host_bad)]) == EXIT_FAILED
    )

    host_partial = _host(
        "partial",
        "def call(req):\n"
        "    if req.seat.name == 'a':\n"
        "        return SeatResult(reply='{\"issues\": []}')\n"
        "    return SeatResult(error_kind='model_busy', error_message='down')",
    )
    assert (
        main(["code-review", *repo_args, "--host", str(host_partial)]) == EXIT_PARTIAL
    )


def test_cli_plain_folder_files_mode(tmp_path: Path, host_config_writer: Any) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "doc.txt").write_text("hi\n", encoding="utf-8")
    rules = tmp_path / "cfg"
    rules.mkdir()
    (rules / "r.md").write_text("Check docs.\n", encoding="utf-8")
    proj = rules / "agentkit.review.toml"
    proj.write_text(
        '[code_review]\nrules = ["r.md"]\n'
        '[classifiers.triage]\nrules = ["r.md"]\nquestion = "Valid?"\n'
        'choices = [{name = "yes", meaning = "ok"}, {name = "no", meaning = "bad"}]\n',
        encoding="utf-8",
    )
    plugin = host_config_writer.write_plugin(
        "plug.py",
        "def run(req):\n"
        "    if 'Allowed choices' in req.prompt:\n"
        '        return SeatResult(reply=\'{"choice": "yes", "reason": "clean"}\')\n'
        "    return SeatResult(reply='{\"issues\": []}')",
    )
    host = host_config_writer(
        profiles={"one": ("p", "m")},
        panel={"finders": ["one"], "voters": ["one"], "classifier": "one"},
        runners={"p": (plugin, "run")},
        retries=None,
    )
    common = ["--path", str(folder), "--project", str(proj), "--host", str(host)]
    assert (
        main(["classify", "triage", *common, "--attachment-text", "note=hello"])
        == EXIT_OK
    )
    assert main(["code-review", *common]) == EXIT_OK


def test_cli_uses_default_host_config_when_host_flag_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    repo = git_repo.seed_sample()
    plugin = host_config_writer.write_plugin(
        "ok_runner.py",
        'def call(req):\n    return SeatResult(reply=\'{"choice": "merge", "reason": "ok"}\')',
    )
    fake_home = tmp_path / "home"
    host_config_writer.sample(
        "home/.config/agentkit-review/host.toml",
        runners={"fake": (plugin, "call")},
    )
    monkeypatch.setenv("HOME", str(fake_home))
    assert (
        main(
            [
                "classify",
                "risk",
                "--repo",
                str(repo),
                "--base",
                "main",
                "--head",
                "feat",
            ]
        )
        == EXIT_OK
    )


def test_cli_rejects_trailing_directory_paths_and_invalid_args(
    git_repo: Any, host_config_writer: Any
) -> None:
    repo = git_repo.seed_sample()
    host_toml = host_config_writer.sample()
    repo_args = ["--repo", str(repo), "--base", "main", "--head", "feat"]

    h = ["--host", str(host_toml)]
    for bad in ("agentkit.review.toml/", "agentkit.review.toml/.", ".", ""):
        assert (
            main(["code-review", *repo_args, "--project-git", "main", bad, *h])
            == EXIT_USAGE_OR_ERROR
        )
    assert (
        main(["code-review", *repo_args, "--host", f"{host_toml}/"])
        == EXIT_USAGE_OR_ERROR
    )
    for bad_args in (
        ["privacy-check", "--path", "", *h],
        ["privacy-check", "--path", "bad\x00p", *h],
        ["privacy-check", "--repo", "", "--base", "main", "--head", "feat", *h],
        ["privacy-check", "--repo", "bad\x00r", "--base", "main", "--head", "feat", *h],
        ["privacy-check", *repo_args, *h, "--attachment", "doc=bad\x00path"],
    ):
        assert main(bad_args) == EXIT_USAGE_OR_ERROR


def test_cli_inspect_attachment_flags_and_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    repo = git_repo.seed_sample()
    captured_prompt = tmp_path / "captured_prompt.txt"
    plugin = tmp_path / "capture_runner.py"
    plugin.write_text(
        "from pathlib import Path\n"
        "from agentkit.review import SeatResult\n"
        "def call(req):\n"
        f"    Path({str(captured_prompt)!r}).write_text(req.prompt, encoding='utf-8')\n"
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n',
        encoding="utf-8",
    )
    host_toml = host_config_writer.sample(runners={"fake": (plugin, "call")})
    body_file = tmp_path / "body.md"
    body_file.write_text("PR body\n", encoding="utf-8")
    ev_file = tmp_path / "ev.txt"
    ev_file.write_text("local evidence\n", encoding="utf-8")

    base_args = [
        "privacy-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--head",
        "feat",
        "--host",
        str(host_toml),
    ]
    rc = main(
        [
            *base_args,
            "--inspect-attachment",
            f"pr-body.md={body_file}",
            "--inspect-attachment-text",
            "pr-title=feat: demo",
            "--attachment",
            f"evidence={ev_file}",
            "--attachment-text",
            "note=context only",
        ]
    )
    assert rc == EXIT_OK
    capsys.readouterr()
    prompt = captured_prompt.read_text(encoding="utf-8")
    insp_idx = prompt.index("### Inspected attachments")
    ref_idx = prompt.index("### Reference attachments")
    assert '"pr-body.md": "/attachments/pr-body.md"' in prompt[insp_idx:ref_idx]
    assert '"pr-title": "/attachments/pr-title"' in prompt[insp_idx:ref_idx]
    assert '"evidence": "/attachments/evidence"' in prompt[ref_idx:]
    assert '"note": "/attachments/note"' in prompt[ref_idx:]

    for bad_flags in (
        ["--attachment", f"dup={ev_file}", "--inspect-attachment", f"dup={body_file}"],
        ["--attachment-text", "dup=a", "--inspect-attachment-text", "dup=b"],
        ["--inspect-attachment", "missing-equals"],
        ["--inspect-attachment", "=no-name"],
        ["--inspect-attachment", "empty-path="],
        ["--inspect-attachment", "nul=bad\x00path"],
        ["--inspect-attachment-text", "missing-equals"],
    ):
        assert main([*base_args, *bad_flags]) == EXIT_USAGE_OR_ERROR
        capsys.readouterr()


def test_cli_path_uses_host_defaults_and_emits_choice_reminder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], host_config_writer: Any
) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "doc.txt").write_text("hi\n", encoding="utf-8")
    plugin = host_config_writer.write_plugin(
        "plug.py",
        "def run(req):\n"
        "    if 'Allowed choices' in req.prompt:\n"
        '        return SeatResult(reply=\'{"choice": "reject", "reason": "patchy"}\')\n'
        "    return SeatResult(reply='{\"issues\": []}')",
    )
    host = host_config_writer(
        profiles={"one": ("p", "m")},
        panel={"finders": ["one"], "voters": ["one"], "classifier": "one"},
        runners={"p": (plugin, "run")},
        retries=None,
        extra_toml=(
            "[code_review]\n"
            'pass_reminder = "CLI_PASS_REM"\n'
            "[classifiers.gate]\n"
            'question = "Accept?"\n'
            "choices = [\n"
            '  {name = "pass", meaning = "ok"},\n'
            '  {name = "reject", meaning = "no", reminder = "CLI_CLS_REM"},\n'
            "]\n"
        ),
    )
    capsys.readouterr()
    assert main(["code-review", "--path", str(folder), "--host", str(host)]) == EXIT_OK
    cr_out = json.loads(capsys.readouterr().out)
    assert cr_out["reminder"] == "CLI_PASS_REM"

    assert (
        main(["classify", "gate", "--path", str(folder), "--host", str(host)])
        == EXIT_OK
    )
    cls_out = json.loads(capsys.readouterr().out)
    assert cls_out["choice"] == "reject" and cls_out["reminder"] == "CLI_CLS_REM"


@pytest.mark.parametrize("explicit", [False, True])
def test_partial_classifier_overrides(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
    capsys: pytest.CaptureFixture[str],
    explicit: bool,
) -> None:
    override = '[classifiers.gate]\nquestion = "Project question?"\n'
    repo = git_repo.seed_sample("" if explicit else override)
    args = ["--repo", str(repo), "--base", "main", "--head", "feat"]
    if explicit:
        project = tmp_path / "project.toml"
        project.write_text(override)
        args.extend(["--project", str(project)])
    (tmp_path / "rule.md").write_text("Host rule")
    plugin = host_config_writer.write_plugin(
        "plug.py",
        "def run(req):\n"
        "    if 'Allowed choices' in req.prompt:\n"
        "        assert 'Project question?' in req.prompt and 'Host rule' in req.prompt\n"
        '        return SeatResult(reply=\'{"choice":"pass","reason":"ok"}\')\n'
        "    return SeatResult(reply='{\"issues\":[]}')",
    )
    host = host_config_writer(
        profiles={"one": ("p", "m")},
        panel={"finders": ["one"], "voters": ["one"], "classifier": "one"},
        runners={"p": (plugin, "run")},
        extra_toml=(
            '[code_review]\n[classifiers.gate]\nquestion = "Host?"\nrules = ["rule.md"]\n'
            'choices = [{name="pass",meaning="ok",reminder="Passed"},{name="reject",meaning="bad"}]\n'
        ),
    )
    args.extend(["--host", str(host)])
    assert main(["classify", "gate", *args]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["reminder"] == "Passed"
    assert main(["code-review", *args]) == EXIT_OK


def test_entrypoint_accepts_dispatched_arguments(
    capsys: pytest.CaptureFixture[str],
) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    assert entrypoint(["git-push-gate", "--print-wrapper"]) == EXIT_OK
    assert "exec agentkit review git-push-gate " in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) == previous
