from __future__ import annotations

import io
import os
import stat
from pathlib import Path

import pytest

from agentkit.task import ValidationError, _skill
from agentkit.task._cli import main
from agentkit.task._skill import LOCAL_END, LOCAL_START, render_skill

TEMPLATE = f"# Skill\n\nIntro.\n\n{LOCAL_START}\nplaceholder\n{LOCAL_END}\n\nOutro.\n"


def _expected(local: str) -> str:
    return f"# Skill\n\nIntro.\n\n{LOCAL_START}\n{local}\n{LOCAL_END}\n\nOutro.\n"


def _write_template(tmp_path: Path, text: str = TEMPLATE) -> Path:
    path = tmp_path / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_render_replaces_block_and_is_idempotent() -> None:
    once = render_skill(TEMPLATE, "\n    indented code\n\nSecond line.\n")
    assert once == _expected("    indented code\n\nSecond line.")
    assert render_skill(once, "    indented code\n\nSecond line.") == once
    assert render_skill(once, "Other") == _expected("Other")


def test_render_handles_empty_block() -> None:
    template = f"{LOCAL_START}\n{LOCAL_END}\n"
    assert render_skill(template, "x") == f"{LOCAL_START}\nx\n{LOCAL_END}\n"


@pytest.mark.parametrize(
    ("template", "match"),
    [
        ("no markers\n", "exactly once \\(found 0\\)"),
        (f"{LOCAL_START}\nx\n", "exactly once \\(found 0\\)"),
        (f"{LOCAL_START}\n{LOCAL_START}\n{LOCAL_END}\n", "found 2"),
        (f"{LOCAL_START}\n{LOCAL_END}\n{LOCAL_END}\n", "found 2"),
        (f"{LOCAL_END}\nx\n{LOCAL_START}\n", "must come after"),
        (f"{LOCAL_START} x {LOCAL_END}\n", "separate lines"),
    ],
)
def test_render_rejects_bad_markers(template: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        render_skill(template, "local")


@pytest.mark.parametrize(
    "local",
    [
        "",
        "  \n\t ",
        "a\x00b",
        "a\ud800b",
        f"bad {LOCAL_START}",
        f"bad {LOCAL_END}",
    ],
)
def test_render_rejects_bad_local_text(local: str) -> None:
    with pytest.raises(ValidationError, match="local text"):
        render_skill(TEMPLATE, local)


def test_cli_render_skill_local_text_to_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    template = _write_template(tmp_path)
    rc = main(["render-skill", "--local", "Hi", "--template", str(template)])
    assert rc == 0
    assert capsys.readouterr().out == _expected("Hi")
    assert template.read_text(encoding="utf-8") == TEMPLATE


def test_cli_render_skill_local_file_and_stdin(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = _write_template(tmp_path)
    local = tmp_path / "local.md"
    local.write_text("From file\n", encoding="utf-8")
    args = ["render-skill", "--template", str(template), "--local-file"]
    assert main([*args, str(local)]) == 0
    assert capsys.readouterr().out == _expected("From file")

    monkeypatch.setattr("sys.stdin", io.StringIO("From stdin\n"))
    assert main([*args, "-"]) == 0
    assert capsys.readouterr().out == _expected("From stdin")

    assert main([*args, str(tmp_path / "missing.md")]) == 1
    assert "cannot read local file" in capsys.readouterr().err


def test_cli_render_skill_requires_exactly_one_local_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    template = str(_write_template(tmp_path))
    with pytest.raises(SystemExit):
        main(["render-skill", "--template", template])
    with pytest.raises(SystemExit):
        main(
            ["render-skill", "--template", template, "--local", "a"]
            + ["--local-file", "b"]
        )
    capsys.readouterr()


def test_cli_render_skill_writes_output_atomically(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    template = _write_template(tmp_path)
    output = tmp_path / "out" / "nested" / "SKILL.md"
    args = ["render-skill", "--template", str(template), "--output", str(output)]
    assert main([*args, "--local", "One"]) == 0
    assert capsys.readouterr().out == ""
    assert output.read_text(encoding="utf-8") == _expected("One")

    output.chmod(0o640)
    assert main([*args, "--local", "Two"]) == 0
    assert output.read_text(encoding="utf-8") == _expected("Two")
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
    assert sorted(p.name for p in output.parent.iterdir()) == ["SKILL.md"]

    # Rendering the output as its own template is idempotent.
    assert main(["render-skill", "--template", str(output), "--local", "Two"]) == 0
    assert capsys.readouterr().out == _expected("Two")


def test_cli_render_skill_refuses_symlink_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    template = _write_template(tmp_path)
    target = tmp_path / "target.md"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    rc = main(
        ["render-skill", "--template", str(template), "--local", "x"]
        + ["--output", str(link)]
    )
    assert rc == 1
    assert "symlink" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "keep"
    assert os.path.islink(link)


def test_cli_render_skill_output_failure_leaves_no_temp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = _write_template(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def _fail(src: object, dst: object) -> None:
        raise OSError("boom")

    monkeypatch.setattr(_skill.os, "replace", _fail)
    rc = main(
        ["render-skill", "--template", str(template), "--local", "x"]
        + ["--output", str(out_dir / "SKILL.md")]
    )
    assert rc == 1
    assert "boom" in capsys.readouterr().err
    assert list(out_dir.iterdir()) == []


def test_cli_render_skill_bad_template_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = _write_template(tmp_path, "no markers\n")
    assert main(["render-skill", "--template", str(bad), "--local", "x"]) == 1
    assert "exactly once" in capsys.readouterr().err
    assert (
        main(["render-skill", "--template", str(tmp_path / "nope"), "--local", "x"])
        == 1
    )
    assert "cannot read template" in capsys.readouterr().err


def test_write_atomic_restricts_temp_mode_and_handles_missing_fchmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "SKILL.md"
    output.write_text("old", encoding="utf-8")
    output.chmod(0o600)

    seen_modes: list[int] = []
    real_open = os.open

    def _spy_open(
        path: str | bytes | os.PathLike[str], flags: int, mode: int = 0o777
    ) -> int:
        seen_modes.append(mode)
        return real_open(path, flags, mode)

    monkeypatch.setattr(_skill.os, "open", _spy_open)
    _skill.write_atomic(output, "new")
    assert seen_modes == [0o600]
    assert stat.S_IMODE(output.stat().st_mode) == 0o600

    monkeypatch.delattr(_skill.os, "fchmod", raising=False)
    _skill.write_atomic(output, "again")
    assert output.read_text(encoding="utf-8") == "again"


def test_default_template_resolves_repo_and_bundled_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_skill = Path(__file__).resolve().parents[1] / "skills" / "agentkit-task" / "SKILL.md"
    assert _skill.read_default_template() == repo_skill.read_text(encoding="utf-8")
    assert main(["render-skill", "--local", "Use Chinese."]) == 0
    assert "Use Chinese." in capsys.readouterr().out

    fake_module = tmp_path / "src" / "agentkit-task" / "_skill.py"
    monkeypatch.setattr(_skill, "__file__", str(fake_module))

    def _missing_pkg(_name: str) -> object:
        raise ModuleNotFoundError("agentkit.task._skills")

    monkeypatch.setattr(_skill.importlib.resources, "files", _missing_pkg)
    with pytest.raises(ValidationError, match="default skill template not found"):
        _skill.read_default_template()
