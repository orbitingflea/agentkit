"""Tests that incremental git pack-objects disables delta search via --window=0."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from agentkit.review._git import copy_history, discover_repo, run_git


def _init_bare(dest_git: Path) -> Path:
    dest_git.parent.mkdir(parents=True, exist_ok=True)
    run_git(
        dest_git.parent,
        "init",
        "-q",
        "--bare",
        "--template=",
        str(dest_git),
        safe_config=False,
    )
    return dest_git


def _install_git_pack_logger(bin_dir: Path) -> None:
    real_git = shutil.which("git")
    assert real_git is not None
    bin_dir.mkdir(parents=True, exist_ok=True)
    wrapper = bin_dir / "git"
    wrapper.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" pack-objects "*) printf "%s\\n" "$*" >> "$GIT_PACK_LOG" ;;\n'
        "esac\n"
        f'exec "{real_git}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)


def test_copy_history_passes_window_zero_only_to_incremental_pack(
    tmp_path: Path, git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "pack_calls.log"
    bin_dir = tmp_path / "bin"
    _install_git_pack_logger(bin_dir)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("GIT_PACK_LOG", str(log_file))

    # Incremental path: repo has an existing pack plus loose commits on top.
    git_repo.commit("base", files={"base.txt": "base-content\n"})
    git_repo.git("repack", "-adq")
    loose_sha = git_repo.commit("loose", files={"loose.txt": "loose-content\n"})

    dest_inc = _init_bare(tmp_path / "dest_inc" / ".git")
    copy_history(discover_repo(git_repo.path), loose_sha, dest_inc)
    run_git(dest_inc, "fsck", "--full", "--strict")
    assert run_git(dest_inc, "rev-list", "--count", loose_sha).stdout.strip() == b"2"
    assert (
        run_git(dest_inc, "cat-file", "-p", f"{loose_sha}:loose.txt").stdout
        == b"loose-content\n"
    )

    inc_calls = log_file.read_text(encoding="utf-8").splitlines()
    assert len(inc_calls) == 1
    assert "--incremental" in inc_calls[0].split()
    assert "--window=0" in inc_calls[0].split()

    # Full pack fallback: repo has no packs, so full pack keeps normal delta search.
    log_file.write_text("", encoding="utf-8")
    unpacked = type(git_repo).init(tmp_path / "unpacked")
    unpacked_sha = unpacked.commit("only-loose", files={"u.txt": "unpacked-content\n"})

    dest_full = _init_bare(tmp_path / "dest_full" / ".git")
    copy_history(discover_repo(unpacked.path), unpacked_sha, dest_full)
    run_git(dest_full, "fsck", "--full", "--strict")
    assert (
        run_git(dest_full, "rev-list", "--count", unpacked_sha).stdout.strip() == b"1"
    )
    assert (
        run_git(dest_full, "cat-file", "-p", f"{unpacked_sha}:u.txt").stdout
        == b"unpacked-content\n"
    )

    full_calls = log_file.read_text(encoding="utf-8").splitlines()
    assert len(full_calls) == 1
    assert "--incremental" not in full_calls[0].split()
    assert "--window=0" not in full_calls[0].split()
