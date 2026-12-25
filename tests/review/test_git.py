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
    resolve_commit,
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


def _install_cp_reflink_shim(bin_dir: Path, *, deny_pattern: str | None = None) -> None:
    real_cp = shutil.which("cp")
    assert real_cp is not None
    bin_dir.mkdir(parents=True, exist_ok=True)
    guard = (
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        f"    {deny_pattern}) exit 1 ;;\n"
        "  esac\n"
        "done\n"
        if deny_pattern is not None
        else ""
    )
    shim = bin_dir / "cp"
    shim.write_text(
        "#!/bin/sh\n" + guard + 'for arg in "$@"; do\n'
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

    # Alternates repo reflinks alternate packs and produces a self-contained copy.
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
    assert (alt_info.common_dir / "objects" / "info" / "alternates").is_file()
    dest_alt = _init_bare(tmp_path / "alt_dest" / ".git")
    assert copy_history(alt_info, alt_sha, dest_alt) is True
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


def test_copy_history_reflinks_through_alternates_and_push_gate_probe(
    tmp_path: Path, git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.review._egress.git_push_commits import _branch_target

    shim_bin = tmp_path / "cp_shim"
    _install_cp_reflink_shim(shim_bin)
    monkeypatch.setenv("PATH", f"{shim_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    repo_cls = type(git_repo)
    base_repo = repo_cls.init(tmp_path / 'base "quoted"')
    base_sha = base_repo.commit("main1", files={"base.bin": b"A" * 4096})
    base_repo.git("checkout", "-q", "--orphan", "upstream")
    base_repo.git("rm", "-rfq", ".")
    up_sha = base_repo.commit("up1", files={"up.bin": b"B" * 4096})
    base_repo.git("checkout", "-q", "main")
    base_repo.git("merge", "-q", "--allow-unrelated-histories", "-m", "merge", up_sha)
    head_sha = base_repo.commit("after", files={"after.txt": "ok\n"})
    base_repo.git("repack", "-adq")
    loose_sha = base_repo.commit("loose-in-base", files={"loose.txt": "from-base\n"})

    scratch = _init_bare(tmp_path / "scratch")
    (scratch / "objects" / "info" / "alternates").write_text(
        f"{base_repo.path / '.git' / 'objects'}\n", encoding="utf-8"
    )
    target = _branch_target(base_repo.path, loose_sha, [base_sha, up_sha], scratch)
    probe_info = discover_repo(target.repo)
    assert (probe_info.common_dir / "objects" / "info" / "alternates").is_file()

    dest_probe = _init_bare(tmp_path / "dest_probe" / ".git")
    assert copy_history(probe_info, target.base, dest_probe) is True

    mid = _init_bare(tmp_path / "mid.git")
    quoted_base_obj = (
        str(base_repo.path / ".git" / "objects")
        .replace("\\", "\\\\")
        .replace('"', '\\"')
    )
    (mid / "objects" / "info" / "alternates").write_text(
        f'# comment\n\n"{quoted_base_obj}"\n', encoding="utf-8"
    )
    leaf = _init_bare(tmp_path / "sub" / "leaf.git")
    (leaf / "objects" / "info" / "alternates").write_text(
        "../../../mid.git/objects\n", encoding="utf-8"
    )
    dest_chain = _init_bare(tmp_path / "dest_chain" / ".git")
    assert copy_history(discover_repo(leaf), head_sha, dest_chain) is True

    stale_tmp = base_repo.path / ".git" / "objects" / "pack" / "tmp_pack_leftover"
    stale_tmp.write_bytes(b"junk")
    dest_garbage = _init_bare(tmp_path / "dest_garbage" / ".git")
    assert copy_history(discover_repo(leaf), head_sha, dest_garbage) is True
    stale_tmp.unlink()

    cyc_a = _init_bare(tmp_path / "cyc_a.git")
    cyc_b = _init_bare(tmp_path / "cyc_b.git")
    (cyc_a / "objects" / "info" / "alternates").write_text(
        f'{cyc_b / "objects"}\n"{quoted_base_obj}"\n', encoding="utf-8"
    )
    (cyc_b / "objects" / "info" / "alternates").write_text(
        f"{cyc_a / 'objects'}\n", encoding="utf-8"
    )
    dest_cyc = _init_bare(tmp_path / "dest_cyc" / ".git")
    assert copy_history(discover_repo(cyc_a), loose_sha, dest_cyc) is True

    broken = _init_bare(tmp_path / "broken.git")
    (broken / "objects" / "info" / "alternates").write_text(
        f'"{quoted_base_obj}"\n{tmp_path / "missing_alt"}\n', encoding="utf-8"
    )
    dest_broken = _init_bare(tmp_path / "dest_broken" / ".git")
    assert copy_history(discover_repo(broken), base_sha, dest_broken) is False

    shutil.rmtree(base_repo.path)
    shutil.rmtree(scratch)
    shutil.rmtree(mid)
    shutil.rmtree(leaf)
    shutil.rmtree(cyc_a)
    shutil.rmtree(cyc_b)
    shutil.rmtree(broken)

    for dest, commit in (
        (dest_probe, target.base),
        (dest_chain, head_sha),
        (dest_cyc, loose_sha),
        (dest_broken, base_sha),
    ):
        run_git(dest, "fsck", "--full", "--strict")
        assert run_git(dest, "rev-parse", "--verify", commit).stdout.strip()
    assert (
        run_git(dest_cyc, "cat-file", "-p", f"{loose_sha}:loose.txt").stdout
        == b"from-base\n"
    )


def test_copy_history_non_reflink_copies_packs_incrementally_and_caps_threads(
    tmp_path: Path, git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_git = shutil.which("git")
    real_cp = shutil.which("cp")
    assert real_git is not None and real_cp is not None

    git_repo.commit("c1", files={"big.bin": b"X" * 8192})
    git_repo.git("repack", "-adq")
    sha2 = git_repo.commit("c2-loose", files={"loose.txt": "delta\n"})

    log_file = tmp_path / "git_calls.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    git_wrap = bin_dir / "git"
    git_wrap.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" pack-objects "*|*" index-pack "*) printf "%s\\n" "$*" >> "$GIT_CALL_LOG" ;;\n'
        "esac\n"
        f'exec "{real_git}" "$@"\n',
        encoding="utf-8",
    )
    git_wrap.chmod(0o755)

    cp_deny = bin_dir / "cp"
    cp_deny.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "--reflink=always" ]; then exit 1; fi\n'
        "done\n"
        f'exec "{real_cp}" "$@"\n',
        encoding="utf-8",
    )
    cp_deny.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("GIT_CALL_LOG", str(log_file))

    dest_non_reflink = _init_bare(tmp_path / "dest_ext4" / ".git")
    assert copy_history(discover_repo(git_repo.path), sha2, dest_non_reflink) is False
    run_git(dest_non_reflink, "fsck", "--full", "--strict")
    assert run_git(dest_non_reflink, "rev-list", "--count", sha2).stdout.strip() == b"2"

    calls = log_file.read_text(encoding="utf-8").splitlines()
    pack_calls = [c for c in calls if "pack-objects" in c]
    idx_calls = [c for c in calls if "index-pack" in c]
    assert len(pack_calls) == 1
    assert "--incremental" in pack_calls[0]
    assert "pack.threads=1" in pack_calls[0]
    assert len(idx_calls) == 1
    assert "pack.threads=1" in idx_calls[0]

    log_file.write_text("", encoding="utf-8")
    unpacked = type(git_repo).init(tmp_path / "unpacked")
    unpacked_sha = unpacked.commit("init", files={"u.txt": "loose\n"})
    dest_unpacked = _init_bare(tmp_path / "dest_unpacked" / ".git")
    assert (
        copy_history(discover_repo(unpacked.path), unpacked_sha, dest_unpacked) is False
    )
    unpacked_calls = log_file.read_text(encoding="utf-8").splitlines()
    assert any("pack-objects" in c and "pack.threads=1" in c for c in unpacked_calls)
    assert any("index-pack" in c and "pack.threads=1" in c for c in unpacked_calls)

    clone_repo = tmp_path / "mixed_clone"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(git_repo.path), str(clone_repo)],
        env=clean_env(),
        check=True,
    )
    clone_cls = type(git_repo)(clone_repo)
    clone_cls.git("config", "user.name", "T")
    clone_cls.git("config", "user.email", "t@example.invalid")
    sha3 = clone_cls.commit("c3-packed-local", files={"local.txt": "local\n"})
    clone_cls.git("repack", "-ldq")

    mixed_bin = tmp_path / "mixed_bin"
    mixed_bin.mkdir()
    (mixed_bin / "git").write_text(
        git_wrap.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (mixed_bin / "git").chmod(0o755)
    _install_cp_reflink_shim(mixed_bin, deny_pattern='*"/mixed_clone/"*')
    monkeypatch.setenv("PATH", f"{mixed_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    log_file.write_text("", encoding="utf-8")

    dest_mixed = _init_bare(tmp_path / "dest_mixed" / ".git")
    assert copy_history(discover_repo(clone_repo), sha3, dest_mixed) is True
    shutil.rmtree(clone_repo)
    run_git(dest_mixed, "fsck", "--full", "--strict")
    assert run_git(dest_mixed, "rev-list", "--count", sha3).stdout.strip() == b"3"
    mixed_pack_calls = [
        c
        for c in log_file.read_text(encoding="utf-8").splitlines()
        if "pack-objects" in c
    ]
    assert len(mixed_pack_calls) == 1 and "--incremental" in mixed_pack_calls[0]


def test_copy_history_copies_non_pack_prefix_packs_such_as_loose_packs(
    tmp_path: Path, git_repo: Any
) -> None:
    git_repo.commit("c1", files={"a.txt": "one\n"})
    git_repo.git("repack", "-adq")
    pack_dir = git_repo.path / ".git" / "objects" / "pack"
    first_packs = set(pack_dir.glob("pack-*.pack"))
    sha2 = git_repo.commit("c2", files={"b.txt": "two\n"})
    git_repo.git("repack", "-dq")

    new_packs = [p for p in pack_dir.glob("pack-*.pack") if p not in first_packs]
    assert len(new_packs) == 1
    second = new_packs[0]
    stem = second.stem.removeprefix("pack-")
    for suf in (".pack", ".idx", ".rev"):
        src = second.with_suffix(suf)
        if src.exists():
            src.rename(src.with_name(f"loose-{stem}{suf}"))

    dest = _init_bare(tmp_path / "dest_loose_pack" / ".git")
    copy_history(discover_repo(git_repo.path), sha2, dest)
    run_git(dest, "fsck", "--full", "--strict")
    assert run_git(dest, "cat-file", "-t", sha2).stdout.strip() == b"commit"
    assert run_git(dest, "cat-file", "-p", f"{sha2}:b.txt").stdout == b"two\n"


def test_copy_history_preserves_colliding_custom_pack_names_across_alternates(
    tmp_path: Path, git_repo: Any
) -> None:
    def _rename_pack(pack_dir: Path, new_stem: str) -> None:
        packs = sorted(pack_dir.glob("pack-*.pack"))
        assert len(packs) == 1
        for suf in (".pack", ".idx", ".rev"):
            src = packs[0].with_suffix(suf)
            if src.exists():
                src.rename(pack_dir / f"{new_stem}{suf}")

    git_repo.commit("c1", files={"from_alt.txt": "alt-payload\n"})
    git_repo.git("repack", "-adq")
    _rename_pack(git_repo.path / ".git" / "objects" / "pack", "base")

    clone_path = tmp_path / "shared_clone"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(git_repo.path), str(clone_path)],
        env=clean_env(),
        check=True,
    )
    clone = type(git_repo)(clone_path)
    clone.git("config", "user.name", "Test")
    clone.git("config", "user.email", "test@example.invalid")
    clone.commit("c2", files={"from_clone_1.txt": "clone-one\n"})
    clone.git("repack", "-ldq")
    _rename_pack(clone_path / ".git" / "objects" / "pack", "base")

    head_sha = clone.commit("c3", files={"from_clone_2.txt": "clone-two\n"})
    clone.git("repack", "-ldq")
    _rename_pack(clone_path / ".git" / "objects" / "pack", "alt-1-base")

    dest = _init_bare(tmp_path / "dest_colliding" / ".git")
    copy_history(discover_repo(clone_path), head_sha, dest)
    run_git(dest, "fsck", "--full", "--strict")
    rev_out = run_git(dest, "rev-list", "--objects", head_sha).stdout
    assert rev_out.strip()
    assert (
        run_git(dest, "cat-file", "-p", f"{head_sha}:from_alt.txt").stdout
        == b"alt-payload\n"
    )
    assert (
        run_git(dest, "cat-file", "-p", f"{head_sha}:from_clone_1.txt").stdout
        == b"clone-one\n"
    )
    assert (
        run_git(dest, "cat-file", "-p", f"{head_sha}:from_clone_2.txt").stdout
        == b"clone-two\n"
    )


def test_discover_repo_rejects_non_utf8_and_handles_control_char_paths(
    tmp_path: Path, git_repo: Any
) -> None:
    non_utf8 = tmp_path / os.fsdecode(b"repo_\xe9")
    type(git_repo).init(non_utf8)
    with pytest.raises(InputError, match="not valid UTF-8"):
        discover_repo(non_utf8)

    ctrl_path = tmp_path / "repo\x0cdir"
    repo = type(git_repo).init(ctrl_path)
    sha = repo.commit("init", files={"a.txt": "ok\n"})
    info = discover_repo(ctrl_path)
    assert info.work_tree == Path(os.path.realpath(ctrl_path))
    assert info.git_dir.is_dir()
    assert run_git(info.git_dir, "rev-parse", "HEAD").stdout.strip() == sha.encode()
    with pytest.raises(InputError, match="unexpected commit oid"):
        resolve_commit(info.git_dir, "^HEAD")
