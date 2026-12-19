"""Behavioral tests for git helpers and sequential packfile history copying."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import InputError
from agentkit.review._git import (
    BlobTooLargeError,
    clean_env,
    copy_history,
    discover_repo,
    read_blob,
    run_git,
)


def _init_bare(dest_git: Path, *, object_format: str = "sha1") -> Path:
    dest_git.parent.mkdir(parents=True, exist_ok=True)
    run_git(
        dest_git.parent,
        "init",
        "-q",
        "--bare",
        f"--object-format={object_format}",
        "--template=",
        str(dest_git),
        safe_config=False,
    )
    return dest_git


def _install_cp_reflink_shim(bin_dir: Path) -> None:
    real_cp = shutil.which("cp")
    assert real_cp is not None
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "cp"
    shim.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        "  shift\n"
        '  [ "$arg" = "--reflink=always" ] && continue\n'
        '  set -- "$@" "$arg"\n'
        "done\n"
        f'exec "{real_cp}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)


def test_read_blob_from_subdirectory_and_pathspec_env(
    git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repo.write("sub/deep/a.py", "x = 1\n")
    git_repo.write("cfg/rules/style.md", "STYLE_RULE\n")
    git_repo.write("huge.bin", b"z" * 1024)
    (git_repo.path / "link.md").symlink_to("cfg/rules/style.md")
    sha = git_repo.commit("init")

    nested = git_repo.path / "sub" / "deep"
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    monkeypatch.setenv("GIT_ICASE_PATHSPECS", "1")

    assert read_blob(nested, sha, "cfg/rules/style.md", 1024) == b"STYLE_RULE\n"
    assert read_blob(nested, sha, "missing.txt", 1024) is None
    assert read_blob(nested, sha, "cfg", 1024) is None
    assert read_blob(nested, sha, "cfg/", 1024) is None
    assert read_blob(nested, sha, "cfg/rules/style.md/.", 1024) is None
    assert read_blob(nested, sha, ".", 1024) is None
    assert read_blob(nested, sha, "", 1024) is None
    assert read_blob(nested, sha, "link.md", 1024) is None
    assert read_blob(nested, sha, "../escape", 1024) is None
    with pytest.raises(BlobTooLargeError, match="exceeding limit"):
        read_blob(nested, sha, "huge.bin", 100)


def test_copy_history_full_pack_reflink_incremental_alternates_shallow_and_sha256(
    tmp_path: Path, git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repo.commit("c1", files={"a.txt": "one\n"})
    sha2 = git_repo.commit("c2", files={"b.txt": "two\n"})
    info = discover_repo(git_repo.path)

    # Full pack copy without reflink succeeds, passes fsck, and leaves no stray files.
    dest_full = _init_bare(tmp_path / "full" / ".git")
    before_entries = {p.name for p in dest_full.iterdir()}
    copy_history(info, sha2, dest_full)
    assert {p.name for p in dest_full.iterdir()} == before_entries
    run_git(dest_full, "fsck", "--full", "--strict")
    assert run_git(dest_full, "rev-list", "--count", sha2).stdout.strip() == b"2"

    # Unknown commit fails with InputError and leaves no stray temp pack files.
    dest_bad = _init_bare(tmp_path / "bad" / ".git")
    bad_before = {p.name for p in dest_bad.iterdir()}
    with pytest.raises(InputError, match="failed to pack git history"):
        copy_history(info, "0" * 40, dest_bad)
    assert {p.name for p in dest_bad.iterdir()} == bad_before

    # Reflink + incremental pack path: 0 loose objects and loose commit on top of packs.
    git_repo.git("repack", "-adq")
    shim_bin = tmp_path / "cp_shim"
    _install_cp_reflink_shim(shim_bin)
    monkeypatch.setenv("PATH", f"{shim_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    dest_packed = _init_bare(tmp_path / "packed" / ".git")
    assert copy_history(discover_repo(git_repo.path), sha2, dest_packed) is True
    run_git(dest_packed, "fsck", "--full", "--strict")
    assert run_git(dest_packed, "rev-list", "--count", sha2).stdout.strip() == b"2"

    sha3 = git_repo.commit("c3-loose", files={"c.txt": "three\n"})
    dest_inc = _init_bare(tmp_path / "inc" / ".git")
    assert copy_history(discover_repo(git_repo.path), sha3, dest_inc) is True
    run_git(dest_inc, "fsck", "--full", "--strict")
    assert run_git(dest_inc, "rev-list", "--count", sha3).stdout.strip() == b"3"

    # Alternates repo skips reflink and produces a self-contained pack copy.
    alt_src = type(git_repo).init(tmp_path / "alt_src")
    alt_sha = alt_src.commit("base", files={"x.txt": "alt\n"})
    alt_src.git("repack", "-adq")
    alt_clone = tmp_path / "alt_clone"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(alt_src.path), str(alt_clone)],
        env=clean_env(),
        check=True,
    )
    alt_info = discover_repo(alt_clone)
    assert alt_info.has_alternates is True
    dest_alt = _init_bare(tmp_path / "alt_dest" / ".git")
    assert copy_history(alt_info, alt_sha, dest_alt) is False
    shutil.rmtree(alt_src.path)
    run_git(dest_alt, "fsck", "--full", "--strict")
    assert b"alt\n" in run_git(dest_alt, "cat-file", "-p", f"{alt_sha}:x.txt").stdout

    # Shallow clone preserves shallow boundary file.
    shallow_dir = tmp_path / "shallow_clone"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--depth=1",
            git_repo.path.as_uri(),
            str(shallow_dir),
        ],
        env=clean_env(),
        check=True,
    )
    shallow_info = discover_repo(shallow_dir)
    assert shallow_info.shallow is not None
    dest_shallow = _init_bare(tmp_path / "shallow_dest" / ".git")
    copy_history(shallow_info, sha3, dest_shallow)
    assert (dest_shallow / "shallow").read_bytes() == shallow_info.shallow.read_bytes()
    assert run_git(dest_shallow, "rev-list", "--count", sha3).stdout.strip() == b"1"

    # SHA-256 object format repository packs and indexes cleanly.
    repo_cls = type(git_repo)
    r256 = repo_cls(tmp_path / "sha256_repo")
    r256.path.mkdir()
    r256.git("init", "-q", "--object-format=sha256", "-b", "main")
    r256.git("config", "user.name", "T")
    r256.git("config", "user.email", "t@example.invalid")
    sha256_commit = r256.commit("init-256", files={"s.txt": "sha256\n"})
    dest_256 = _init_bare(tmp_path / "dest_256" / ".git", object_format="sha256")
    copy_history(discover_repo(r256.path), sha256_commit, dest_256)
    run_git(dest_256, "fsck", "--full", "--strict")
    assert (
        run_git(dest_256, "cat-file", "-p", f"{sha256_commit}:s.txt").stdout
        == b"sha256\n"
    )


@pytest.mark.parametrize("blocked_stage", ["pack-objects", "index-pack"])
def test_copy_history_kills_and_reaps_child_on_sigint(
    tmp_path: Path,
    git_repo: Any,
    monkeypatch: pytest.MonkeyPatch,
    blocked_stage: str,
) -> None:
    sha = git_repo.commit("init", files={"a.txt": "payload\n"})
    info = discover_repo(git_repo.path)
    dest_git = _init_bare(tmp_path / f"dest_{blocked_stage}" / ".git")
    before_entries = {p.name for p in dest_git.iterdir()}

    real_git = shutil.which("git")
    assert real_git is not None
    pid_file = tmp_path / f"{blocked_stage}.pid"
    stage_log = tmp_path / f"{blocked_stage}.log"
    bin_dir = tmp_path / f"bin_{blocked_stage}"
    bin_dir.mkdir()
    wrapper = bin_dir / "git"
    wrapper.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" pack-objects "*) printf "pack-objects\\n" >> "$STAGE_LOG" ;;\n'
        '  *" index-pack "*) printf "index-pack\\n" >> "$STAGE_LOG" ;;\n'
        "esac\n"
        'case " $* " in\n'
        '  *" $BLOCKED_STAGE "*)\n'
        '    printf "%s\\n" "$$" > "$PID_FILE.tmp"\n'
        '    mv "$PID_FILE.tmp" "$PID_FILE"\n'
        "    exec sleep 30\n"
        "    ;;\n"
        "esac\n"
        f'exec "{real_git}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("PID_FILE", str(pid_file))
    monkeypatch.setenv("STAGE_LOG", str(stage_log))
    monkeypatch.setenv("BLOCKED_STAGE", blocked_stage)

    main_tid = threading.get_ident()
    seen_pid: list[int] = []

    def send_sigint_once_started() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.exists():
                seen_pid.append(int(pid_file.read_text(encoding="ascii").strip()))
                signal.pthread_kill(main_tid, signal.SIGINT)
                return
            time.sleep(0.01)

    watcher = threading.Thread(target=send_sigint_once_started, daemon=True)
    watcher.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            copy_history(info, sha, dest_git)
    finally:
        watcher.join(timeout=2.0)

    assert len(seen_pid) == 1
    with pytest.raises(ProcessLookupError):
        os.kill(seen_pid[0], 0)
    assert {p.name for p in dest_git.iterdir()} == before_entries
    stages_run = stage_log.read_text(encoding="ascii").splitlines()
    if blocked_stage == "pack-objects":
        assert stages_run == ["pack-objects"]
    else:
        assert stages_run == ["pack-objects", "index-pack"]
