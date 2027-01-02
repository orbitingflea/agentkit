"""Tests for the Windows branches of agentkit.review that also run on POSIX."""

from __future__ import annotations

import ntpath
import os
import shutil
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import write_exe

from agentkit import cli
from agentkit.agent._file_lock import link_directory
from agentkit.review import InputError, _cli, _git, _git_windows, _gitleaks, _shell
from agentkit.review._egress.git_push_args import (
    classify_git_remote,
    local_remote_path,
)
from agentkit.review._git import GIT_WRAPPER_NOTE
from agentkit.review._inspect import Inspector, call_tool
from agentkit.review._workflow import privacy
from agentkit.review._workspace.stage import _SENTINEL, _STAGE_PREFIX, StageBusy
from agentkit.review._workspace.stage_windows import open_stage

_WINDOWS = SimpleNamespace(platform="win32")


@pytest.fixture
def real_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the wrapper folder and then a fake Git on PATH, as on a set-up machine."""
    program = tmp_path / "Git" / "git.exe"
    program.parent.mkdir()
    write_exe(program)
    launcher = tmp_path / "Scripts" / "agentkit.exe"
    launcher.parent.mkdir()
    launcher.write_bytes(b"launcher")
    wrapper = tmp_path / "wrapper"
    folders = (wrapper, launcher.parent, program.parent)
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, folders)))
    monkeypatch.setattr("agentkit.agent._platform.IS_WINDOWS", True)
    monkeypatch.setattr(_git, "sys", _WINDOWS)
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    return program


def test_git_wrapper_is_the_launcher_and_never_counts_as_git(
    real_git: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "wrapper"
    wrapper = _git_windows.write_git_wrapper(folder)
    assert wrapper == folder / "git.exe"
    assert wrapper.read_bytes() == b"launcher"
    assert _git.git_program() == str(real_git)
    real_git.unlink()
    with pytest.raises(InputError, match="git.exe not found on PATH"):
        _git.git_program()


@pytest.mark.parametrize(
    "args",
    [
        ["commit", "-m", "push", "", 'a "b" ^c'],
        ["-C", "push", "status"],
        ["stash", "push", "--", "a,b"],
        [],
    ],
)
def test_git_wrapper_passes_other_commands_on(
    real_git: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        _git_windows.subprocess, "call", lambda argv: calls.append(argv) or 7
    )
    folder = tmp_path / "wrapper"
    _git_windows.write_git_wrapper(folder)
    assert _git_windows.run_as_git(args, folder) == 7
    (folder / GIT_WRAPPER_NOTE).unlink()
    assert _git_windows.run_as_git(args, folder) == 7
    assert calls == [[str(real_git), *args]] * 2


def test_git_wrapper_never_replaces_the_real_git(real_git: Path) -> None:
    before = real_git.read_bytes()
    with pytest.raises(InputError, match="already holds another git.exe"):
        _git_windows.write_git_wrapper(real_git.parent)
    assert real_git.read_bytes() == before
    assert _git.git_program() == str(real_git)


def test_git_wrapper_gates_push_with_its_host_config(
    real_git: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(_cli, "entrypoint", lambda argv: calls.append(argv) or 1)
    folder = tmp_path / "wrapper"
    host = tmp_path / "host.toml"
    push = ["-C", "x", "push", "origin", "main"]
    gate = ["--real-git", str(real_git), "--exec", "--", *push]

    _git_windows.write_git_wrapper(folder)
    assert _git_windows.run_as_git(push, folder) == 1
    _git_windows.write_git_wrapper(folder, host_config=host)
    assert _git_windows.run_as_git(push, folder) == 1
    assert calls == [
        ["git-push-gate", *gate],
        ["git-push-gate", "--host", str(host), *gate],
    ]

    (folder / GIT_WRAPPER_NOTE).write_text("{}", encoding="utf-8")
    assert _git_windows.run_as_git(push, folder) == 1
    assert len(calls) == 2


def test_drive_paths_are_local_remotes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os.path, "splitdrive", ntpath.splitdrive)
    for url, slug, local in [
        ("C:/repos/tool.git", None, Path("C:/repos/tool.git")),
        ("C:\\repos\\tool.git", None, Path("C:\\repos\\tool.git")),
        ("git@github.com:o/r.git", "o/r", None),
    ]:
        assert classify_git_remote(
            url, gated_hosts=["github.com"], gate_all_remotes=True
        ) == (True, slug)
        assert local_remote_path(url) == local
    monkeypatch.setattr(os, "name", "nt")
    assert local_remote_path("file://remotehost/share/tool.git") is None


def test_a_launcher_named_git_acts_as_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(
        _git_windows, "run_as_git", lambda args, folder: calls.append((args, folder))
    )
    argv = [str(tmp_path / "git"), "sync", "--version"]
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert calls == [(["sync", "--version"], tmp_path)]


@pytest.mark.parametrize(
    "name", ["chat", "doc", "helper", "hooks", "memory", "store", "task"]
)
def test_unsupported_commands_fail_on_windows(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    # "hook" and "sweep" are background commands, which stay silent when disabled.
    for rest in ([], ["--help"], ["hook"], ["sweep"]):
        assert cli.main([name, *rest]) == 1
        captured = capsys.readouterr()
        assert captured.err == f"agentkit: {name} is not supported on Windows\n"
        assert captured.out == ""


def test_windows_help_lists_only_supported_commands(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "Review changes." in out
    assert "Track issues." in out
    assert "Apply agent settings." in out
    assert "Manage tasks." not in out
    assert "Manage hooks" not in out


@pytest.mark.skipif(shutil.which("rg") is None, reason="rg unavailable")
def test_review_tools_use_mount_names_for_host_folders(tmp_path: Path) -> None:
    code = tmp_path / "stage" / "code"
    (code / "src").mkdir(parents=True)
    (code / "src" / "a.txt").write_bytes(b"needle\n" + b"needle " * 40_000)
    note = tmp_path / "stage" / "note"
    note.write_bytes(b"needle in note\n")
    (tmp_path / "stage" / "code-secret").write_text("private\n", encoding="utf-8")
    rg = shutil.which("rg", path="/usr/bin:/bin") or shutil.which("rg")
    assert rg is not None
    tools = Inspector({"/code": code, "/attachments/note": note}, rg=rg)

    def reply(name: str, **arguments: Any) -> str:
        return call_tool(tools, name, arguments).text

    assert reply("read_file", path="/code/src/a.txt", line_count=1) == "1\tneedle\n"
    assert reply("read_file", path="src/a.txt", line_count=1) == "1\tneedle\n"
    assert reply("read_file", path="/attachments/note") == "1\tneedle in note\n"
    found = reply("search_text", pattern="needle", path="/code")
    assert found.startswith("/code/src/a.txt")
    assert str(tmp_path) not in found
    for outside in ("/code-secret", "/code/../code-secret", "/attachments/other"):
        assert call_tool(tools, "read_file", {"path": outside}).is_error


def test_windows_stage_is_deleted_or_left_for_the_next_run(tmp_path: Path) -> None:
    with open_stage(tmp_path) as stage:
        locked = stage / "code" / "sub"
        locked.mkdir(parents=True)
        (locked / "a.txt").write_text("x", encoding="utf-8")
        (locked / "a.txt").chmod(0o400)
        locked.chmod(0o500)
        with open_stage(tmp_path):
            assert locked.is_dir()
    assert not stage.exists()

    with pytest.raises(StageBusy), open_stage(tmp_path) as busy:
        (busy / "a.txt").touch()
        raise StageBusy
    assert (busy / "a.txt").exists()


def test_stale_stage_cleanup_never_follows_a_link(tmp_path: Path) -> None:
    staging, other = tmp_path / "staging", tmp_path / "other"
    staging.mkdir()
    other.mkdir()
    for name in (_SENTINEL, "a.txt"):
        (other / name).touch()
    link_directory(other, staging / f"{_STAGE_PREFIX}old")
    with open_stage(staging):
        assert (other / "a.txt").exists()


def test_windows_reaps_pr_repo_and_push_gate_stages(tmp_path: Path) -> None:
    staging, other = tmp_path / "staging", tmp_path / "other"
    staging.mkdir()
    other.mkdir()
    for name in (_SENTINEL, "keep.txt"):
        (other / name).touch()
    pr_stale = staging / "agentkit-review-pr-repo-old"
    pg_stale = staging / "agentkit-review-push-gate-old"
    for stage in (pr_stale, pg_stale):
        sub = stage / "repo" / "pack"
        sub.mkdir(parents=True)
        (stage / _SENTINEL).touch()
        pack = sub / "p.pack"
        pack.write_text("x", encoding="utf-8")
        pack.chmod(0o400)
        sub.chmod(0o500)
    unmanaged = staging / "agentkit-review-pr-repo-unmanaged"
    unmanaged.mkdir()
    (unmanaged / "keep.txt").write_text("keep", encoding="utf-8")
    link_directory(other, staging / "agentkit-review-push-gate-link")

    with open_stage(staging):
        assert not pr_stale.exists()
        assert not pg_stale.exists()
        assert (unmanaged / "keep.txt").exists()
        assert (other / "keep.txt").exists()

    for prefix in ("agentkit-review-pr-repo-", "agentkit-review-push-gate-"):
        with open_stage(staging, prefix=prefix) as stage:
            assert stage.name.startswith(prefix)
            assert (stage / _SENTINEL).is_file()
        assert not stage.exists()

    protected_stage = staging / "agentkit-review-pr-repo-protected"
    protected_stage.mkdir()
    (protected_stage / _SENTINEL).touch()
    (protected_stage / "keep.txt").write_text("keep", encoding="utf-8")
    with (
        open_stage(
            staging,
            prefix="agentkit-review-push-gate-",
            protected_dirs=frozenset(
                {(protected_stage.stat().st_dev, protected_stage.stat().st_ino)}
            ),
        ),
        open_stage(staging),
    ):
        assert (protected_stage / "keep.txt").exists()
    with open_stage(staging):
        assert not protected_stage.exists()

    with (
        pytest.raises(ValueError, match="unsupported stage prefix"),
        open_stage(staging, prefix="unrelated-"),
    ):
        pass


def test_gitleaks_paths_are_plain_files_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_gitleaks, "sys", _WINDOWS)
    assert _gitleaks._safe_parts("a:b/nul/NUL.txt/x. /console.log") == [
        "a_b",
        "_nul",
        "_NUL.txt",
        "x_",
        "console.log",
    ]


def test_recheck_hint_quotes_for_powershell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_shell, "sys", _WINDOWS)
    host = Path("it's host.toml")
    hint = privacy.format_recheck_hint("ab12", host_config=host)
    assert hint.endswith("--host 'it''s host.toml'")
