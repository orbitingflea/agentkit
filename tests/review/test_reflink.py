"""Tests for Linux ioctl(FICLONE) reflink checkout seeding and parity guards."""

from __future__ import annotations

import errno
import os
import shlex
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import CODE_MOUNT, GitTarget
from agentkit.review._git import clean_env
from agentkit.review._workspace import freeze_workspace
from agentkit.review._workspace import reflink as reflink_mod


def _fake_clone_bytes(dst_fd: int, src_fd: int) -> None:
    """Copy exact bytes between open fds to test ioctl(FICLONE) without btrfs/XFS."""
    os.lseek(src_fd, 0, os.SEEK_SET)
    data = b""
    while chunk := os.read(src_fd, 65536):
        data += chunk
    os.lseek(dst_fd, 0, os.SEEK_SET)
    written = 0
    while written < len(data):
        written += os.write(dst_fd, data[written:])


def _stage_blob(repo: Any, rel: str, data: bytes, mode: str = "100644") -> None:
    blob = (
        subprocess.run(
            ["git", "-C", str(repo.path), "hash-object", "-w", "--stdin"],
            input=data,
            env=clean_env(),
            capture_output=True,
            check=True,
        )
        .stdout.decode("ascii")
        .strip()
    )
    repo.git("update-index", "--add", "--cacheinfo", f"{mode},{blob},{rel}")


def _snapshot_tree(root: Path) -> dict[str, tuple[str, bytes | str]]:
    out: dict[str, tuple[str, bytes | str]] = {}
    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        rel_base = Path(cur).relative_to(root)
        for name in sorted(dirs):
            p = Path(cur) / name
            if p.is_symlink():
                out[(rel_base / name).as_posix()] = ("link", os.readlink(p))
        for name in sorted(files):
            p = Path(cur) / name
            rel = (rel_base / name).as_posix()
            out[rel] = (
                ("link", os.readlink(p)) if p.is_symlink() else ("file", p.read_bytes())
            )
    return out


def test_reflink_checkout_seeds_clean_files_and_handles_drift_and_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    repo_cls = type(git_repo)
    sub_src = repo_cls.init(tmp_path / "sub_src")
    sub_sha = sub_src.commit("sub", files={"m.txt": "m\n"})

    repo = git_repo.path
    deep = repo / "ro" / "sub"
    git_repo.write("ro/sub/keep.txt", "unchanged-content\n")
    git_repo.write("empty.txt", b"")
    git_repo.write("same_size.txt", "aaaa\n")
    git_repo.write("diff_size.txt", "short\n")
    git_repo.write("a\\b.txt", "backslash-ok\n")
    git_repo.write("target.txt", "link-target\n")
    os.symlink("target.txt", repo / "sym.txt")
    run_sh = git_repo.write("run.sh", "#!/bin/sh\necho ok\n")
    os.chmod(run_sh, 0o2755)
    git_repo.write(
        ".gitmodules",
        '[submodule "vendor/m"]\n\tpath = vendor/m\n\turl = ../sub_src\n\tignore = all\n',
    )
    git_repo.git("add", "-A")
    git_repo.git("update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor/m")
    git_repo.git("commit", "-qm", "base")

    git_repo.branch("feat")
    git_repo.write("delta.txt", "feature-change\n")
    git_repo.git("add", "delta.txt")
    git_repo.git("commit", "-qm", "feat")

    # Dirty live worktree with same-size and different-size edits.
    git_repo.write("same_size.txt", "bbbb\n")
    git_repo.write("diff_size.txt", "much-longer-dirty\n")
    # Lock source directory read-only to prove clone never copies 0o555 dir modes.
    os.chmod(deep, 0o555)
    os.chmod(repo / "ro", 0o555)
    try:
        cloned_sizes: list[int] = []
        cloned_inos: set[int] = set()

        def tracking_clone(dst_fd: int, src_fd: int) -> None:
            cloned_sizes.append(os.fstat(src_fd).st_size)
            cloned_inos.add(os.fstat(dst_fd).st_ino)
            _fake_clone_bytes(dst_fd, src_fd)

        monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: True)
        monkeypatch.setattr(reflink_mod, "_ficlone", tracking_clone)
        with freeze_workspace(
            GitTarget(repo=repo, base="main", head="feat"),
            {},
            staging_dir=tmp_path / "stage_ok",
        ) as ws:
            assert ws.reflink_used is True
            # Never probes 0-byte files (`empty.txt`).
            assert 0 not in cloned_sizes
            code = ws.mounts[CODE_MOUNT]
            assert (code / "ro" / "sub" / "keep.txt").stat().st_ino in cloned_inos
            assert (
                code / "ro" / "sub" / "keep.txt"
            ).read_text() == "unchanged-content\n"
            assert (code / "empty.txt").read_bytes() == b""
            assert (code / "same_size.txt").read_text() == "aaaa\n"
            assert (code / "diff_size.txt").read_text() == "short\n"
            assert (code / "a\\b.txt").read_text() == "backslash-ok\n"
            assert (code / "delta.txt").read_text() == "feature-change\n"
            assert (code / "sym.txt").is_symlink()
            assert os.readlink(code / "sym.txt") == "target.txt"
            assert (code / "vendor" / "m").is_dir()
            # Special setgid bit must never propagate into staged inode.
            mode = stat.S_IMODE((code / "run.sh").stat().st_mode)
            assert (mode & 0o7000) == 0
            assert (mode & 0o100) == 0o100
            # HEAD must stay detached under both files and reftable backends.
            sym_res = subprocess.run(
                ["git", "-C", str(code), "symbolic-ref", "-q", "HEAD"],
                env=clean_env(),
                capture_output=True,
                check=False,
            )
            assert sym_res.returncode != 0
            assert (
                repo_cls(code).git("rev-parse", "--verify", "HEAD").strip()
                == ws.diff_base
            )

        # First-probe EOPNOTSUPP stops after a single probe and falls back cleanly.
        probe_calls = 0

        def fail_probe(dst_fd: int, src_fd: int) -> None:
            nonlocal probe_calls
            probe_calls += 1
            raise OSError(errno.EOPNOTSUPP, "unsupported")

        monkeypatch.setattr(reflink_mod, "_ficlone", fail_probe)
        with freeze_workspace(
            GitTarget(repo=repo, base="main", head="feat"),
            {},
            staging_dir=tmp_path / "stage_eop",
        ) as ws:
            assert ws.reflink_used is False
            assert probe_calls == 1
            assert (
                ws.mounts[CODE_MOUNT] / "delta.txt"
            ).read_text() == "feature-change\n"

        # Per-file EXDEV after a passing probe falls back only that file.
        call_n = 0

        def fail_second(dst_fd: int, src_fd: int) -> None:
            nonlocal call_n
            call_n += 1
            if call_n == 2:
                raise OSError(errno.EXDEV, "cross-device")
            _fake_clone_bytes(dst_fd, src_fd)

        monkeypatch.setattr(reflink_mod, "_ficlone", fail_second)
        with freeze_workspace(
            GitTarget(repo=repo, base="main", head="feat"),
            {},
            staging_dir=tmp_path / "stage_exdev",
        ) as ws:
            assert ws.reflink_used is True
            assert call_n >= 2
            code_ex = ws.mounts[CODE_MOUNT]
            assert (code_ex / "run.sh").read_text() == "#!/bin/sh\necho ok\n"
            assert (stat.S_IMODE((code_ex / "run.sh").stat().st_mode) & 0o100) == 0o100
            assert (code_ex / "a\\b.txt").read_text() == "backslash-ok\n"
            assert (code_ex / "same_size.txt").read_text() == "aaaa\n"
            assert (code_ex / "target.txt").read_text() == "link-target\n"
            assert (
                code_ex / "ro" / "sub" / "keep.txt"
            ).read_text() == "unchanged-content\n"
    finally:
        os.chmod(repo / "ro", 0o755)
        os.chmod(deep, 0o755)


def test_reflink_checkout_smudge_attributes_filters_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    repo_cls = type(git_repo)
    # Submodule with an evil clean filter driver that must never run.
    sub_src = repo_cls.init(tmp_path / "sub_evil")
    sub_src.commit(
        "sub",
        files={".gitattributes": "*.txt filter=evil\n", "s.txt": "v1\n"},
    )

    # Separate real git dir behind a symlinked `.git` plus includeIf `gitdir:`.
    repo = repo_cls.init(tmp_path / "attr_repo")
    repo.commit(
        "init",
        files={
            ".gitattributes": (
                "[attr]dos eol=crlf\n"
                "auto.txt text=auto\n"
                "norm.txt text\n"
                "legacy.txt crlf\n"
                "dirty_crlf.txt crlf\n"
                "asset.png binary\n"
                "macro.txt dos\n"
                "ecrlf.txt eol=crlf\n"
                "ident.txt ident\n"
                "enc.txt working-tree-encoding=UTF-16LE-BOM\n"
                "lfs.bin filter=lfs\n"
            ),
            "auto.txt": b"line1\nline2\n",
            "norm.txt": b"n1\nn2\n",
            "legacy.txt": b"c1\nc2\n",
            "dirty_crlf.txt": b"d1\r\nd2\r\n",
            "asset.png": b"\x89PNG\r\n\x1a\n",
            "macro.txt": b"m1\nm2\n",
            "ecrlf.txt": b"e1\ne2\n",
            "ident.txt": b"$Id$\n",
            "enc.txt": b"\xff\xfeh\x00i\x00\n\x00",
            "lfs.bin": b"version https://git-lfs.github.com/spec/v1\n",
        },
    )
    repo.git(
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub_src.path),
        "vendor/sub",
    )
    repo.git("commit", "-qm", "add sub")

    # Hydrate lfs.bin with different content in the worktree (still works with LFS!).
    repo.write("lfs.bin", b"FAKE_BIG_HYDRATED_LFS_PAYLOAD_BYTES\n" * 4)

    # Wire symlinked `.git`, conditional filter driver, and submodule filter driver.
    marker = tmp_path / "filter_marker"
    inc_cfg = tmp_path / "evil.gitconfig"
    inc_cfg.write_text(
        f'[filter "lfs"]\n\tclean = touch {shlex.quote(str(marker))} && cat\n',
        encoding="utf-8",
    )
    repo_cls(repo.path / "vendor" / "sub").git(
        "config", "filter.evil.clean", f"touch {shlex.quote(str(marker))} && cat"
    )
    real_git = tmp_path / "real_git_dir"
    (repo.path / ".git").rename(real_git)
    os.symlink(real_git, repo.path / ".git")
    repo.git("config", f"includeIf.gitdir:{repo.path}/.path", str(inc_cfg))
    # Invalid GIT_ATTR_SOURCE must be stripped by clean_env (else git exits 128).
    monkeypatch.setenv("GIT_ATTR_SOURCE", "0" * 40)

    # Put an observable info/attributes rule on disk to verify isolation from dest_git.
    info_dir = real_git / "info"
    info_dir.mkdir(exist_ok=True)
    (info_dir / "attributes").write_text("*.txt eol=crlf\n", encoding="utf-8")

    # Overwrite enc.txt on disk with raw UTF-8 blob bytes so `_smudged_paths`
    # must explicitly catch `working-tree-encoding` (non-vacuous parity check).
    repo.write("enc.txt", b"hi\n")

    # Baseline checkout (`_can_ficlone` disabled).
    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: False)
    with freeze_workspace(
        GitTarget(repo=repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_base",
    ) as ws_base:
        assert ws_base.reflink_used is False
        expected = _snapshot_tree(ws_base.mounts[CODE_MOUNT])

    # Reflink checkout must produce bit-for-bit identical tree AND stay fast on auto.txt / asset.png.
    clone_calls = 0

    def count_clone(dst_fd: int, src_fd: int) -> None:
        nonlocal clone_calls
        clone_calls += 1
        _fake_clone_bytes(dst_fd, src_fd)

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: True)
    monkeypatch.setattr(reflink_mod, "_ficlone", count_clone)
    with freeze_workspace(
        GitTarget(repo=repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_reflink",
    ) as ws_fast:
        assert ws_fast.reflink_used is True
        assert clone_calls >= 4
        actual = _snapshot_tree(ws_fast.mounts[CODE_MOUNT])

    assert actual == expected
    assert not marker.exists()
    assert actual["auto.txt"] == ("file", b"line1\nline2\n")
    assert actual["norm.txt"] == ("file", b"n1\nn2\n")
    assert actual["ecrlf.txt"] == ("file", b"e1\r\ne2\r\n")
    assert actual["macro.txt"] == ("file", b"m1\r\nm2\r\n")
    ident_bytes = actual["ident.txt"][1]
    assert isinstance(ident_bytes, bytes) and ident_bytes.startswith(b"$Id: ")
    assert actual["enc.txt"][1] == b"\xff\xfeh\x00i\x00\n\x00"
    assert actual["dirty_crlf.txt"] == ("file", b"d1\nd2\n")
    assert actual["lfs.bin"] == (
        "file",
        b"version https://git-lfs.github.com/spec/v1\n",
    )


def test_reflink_checkout_guards_symlinks_fifos_corrupt_clones_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    repo_cls = type(git_repo)
    assert reflink_mod._is_safe_git_rel_bytes(b"a/b/c.py")
    assert reflink_mod._is_safe_git_rel_bytes(b"a\\b.txt")
    for bad in (
        b"",
        b"/abs",
        b"a/",
        b"../x",
        b"a/../b",
        b".git/config",
        b"a/.GIT/x",
        b"a\0b",
    ):
        assert not reflink_mod._is_safe_git_rel_bytes(bad), bad

    # Symlink dir, symlink leaf, and FIFO in live worktree must never escape or hang.
    # Outside files match the committed blobs, so only the clone count shows an escape.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("in-repo\n", encoding="utf-8")
    (outside / "leaf.txt").write_text("plain!!\n", encoding="utf-8")

    safe_repo = repo_cls.init(tmp_path / "safe_repo")
    safe_repo.commit(
        "init",
        files={
            "keep.txt": "base-ok\n",
            "dir/secret.txt": "in-repo\n",
            "fifo.txt": "regular\n",
            "leaf.txt": "plain!!\n",
        },
    )
    (safe_repo.path / "dir" / "secret.txt").unlink()
    (safe_repo.path / "dir").rmdir()
    os.symlink(outside, safe_repo.path / "dir")
    (safe_repo.path / "fifo.txt").unlink()
    os.mkfifo(safe_repo.path / "fifo.txt")
    (safe_repo.path / "leaf.txt").unlink()
    os.symlink(outside / "leaf.txt", safe_repo.path / "leaf.txt")

    clone_calls = 0

    def count_clone(dst_fd: int, src_fd: int) -> None:
        nonlocal clone_calls
        clone_calls += 1
        _fake_clone_bytes(dst_fd, src_fd)

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: True)
    monkeypatch.setattr(reflink_mod, "_ficlone", count_clone)
    with freeze_workspace(
        GitTarget(repo=safe_repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_safe",
    ) as ws:
        assert ws.reflink_used is True
        code = ws.mounts[CODE_MOUNT]
        assert (code / "keep.txt").read_text() == "base-ok\n"
        assert (code / "dir" / "secret.txt").read_text() == "in-repo\n"
        assert (code / "fifo.txt").read_text() == "regular\n"
        assert (code / "leaf.txt").read_text() == "plain!!\n"
    assert clone_calls == 1  # keep.txt only

    # Same-size flipped-byte clone and oversized clone are both rejected by OID verification.
    def flip_byte_clone(dst_fd: int, src_fd: int) -> None:
        _fake_clone_bytes(dst_fd, src_fd)
        os.lseek(dst_fd, 0, os.SEEK_SET)
        os.write(dst_fd, b"X")

    def corrupt_clone(dst_fd: int, src_fd: int) -> None:
        _fake_clone_bytes(dst_fd, src_fd)
        os.write(dst_fd, b"X")

    for stage_name, fn in (
        ("stage_flip", flip_byte_clone),
        ("stage_bad", corrupt_clone),
    ):
        monkeypatch.setattr(reflink_mod, "_ficlone", fn)
        with freeze_workspace(
            GitTarget(repo=safe_repo.path, base="main", head="main"),
            {},
            staging_dir=tmp_path / stage_name,
        ) as ws:
            assert ws.reflink_used is False
            assert (ws.mounts[CODE_MOUNT] / "keep.txt").read_text() == "base-ok\n"

    # Non-lowercase .GITATTRIBUTES safely falls back to git checkout.
    mix = repo_cls.init(tmp_path / "mix_repo")
    mix.commit("init", files={".GITATTRIBUTES": "*.txt text\n", "ok.txt": "hello\n"})
    monkeypatch.setattr(reflink_mod, "_ficlone", _fake_clone_bytes)
    with freeze_workspace(
        GitTarget(repo=mix.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_mix",
    ) as ws:
        assert ws.reflink_used is False
        assert (ws.mounts[CODE_MOUNT] / "ok.txt").read_text() == "hello\n"

    # Case-insensitive file collision (ASCII & Unicode) staged in index safely falls back.
    for name, a_name, b_name in (
        ("col", "Foo.txt", "foo.txt"),
        ("ucol", "\u00c9.txt", "\u00e9.txt"),
    ):
        crepo = repo_cls.init(tmp_path / f"{name}_repo")
        _stage_blob(crepo, "ok.txt", b"present\n")
        _stage_blob(crepo, a_name, b"upper\n")
        _stage_blob(crepo, b_name, b"lower\n")
        crepo.git("commit", "-qm", "init")
        crepo.write("ok.txt", b"present\n")
        with freeze_workspace(
            GitTarget(repo=crepo.path, base="main", head="main"),
            {},
            staging_dir=tmp_path / f"stage_{name}",
        ) as ws:
            assert ws.reflink_used is False

    # SHA-256 object format repository works end-to-end.
    r256 = repo_cls(tmp_path / "sha256_repo")
    r256.path.mkdir()
    r256.git("init", "-q", "--object-format=sha256", "-b", "main")
    r256.git("config", "user.name", "Test")
    r256.git("config", "user.email", "t@example.invalid")
    r256.commit("init", files={"data.txt": "sha256-payload\n"})
    with freeze_workspace(
        GitTarget(repo=r256.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_256",
    ) as ws:
        assert ws.reflink_used is True
        assert (ws.mounts[CODE_MOUNT] / "data.txt").read_text() == "sha256-payload\n"


def test_reflink_checkout_nested_smudged_gitattributes_and_unnormalized_blobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    repo_cls = type(git_repo)
    # Nested .gitattributes transformed by parent working-tree-encoding and ident rules.
    enc_repo = repo_cls.init(tmp_path / "nested_attrs")
    blobs = {
        ".gitattributes": b"sub/** working-tree-encoding=UTF-16LE-BOM\nidsub/** ident\n",
        "sub/.gitattributes": b"*.txt eol=crlf\n",
        "sub/sub2/.gitattributes": b"*.bin -working-tree-encoding\n",
        "sub/a.txt": b"hi\nworld\n",
        "sub/sub2/x.bin": b"\x00\x01\x02raw",
        "idsub/.gitattributes": b"$Id$\n*.txt eol=crlf\n",
        "idsub/b.txt": b"line1\nline2\n",
        "empty.txt": b"",
        "plain.txt": b"unchanged-raw-file\n",
    }
    for rel, data in blobs.items():
        _stage_blob(enc_repo, rel, data)
    enc_repo.git("commit", "-qm", "init")
    enc_repo.write("plain.txt", b"unchanged-raw-file\n")

    def _read_all(root: Path) -> dict[str, bytes]:
        return {rel: (root / rel).read_bytes() for rel in blobs}

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: False)
    with freeze_workspace(
        GitTarget(repo=enc_repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_enc_base",
    ) as ws_base:
        expected = _read_all(ws_base.mounts[CODE_MOUNT])

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: True)
    monkeypatch.setattr(reflink_mod, "_ficlone", _fake_clone_bytes)
    has_attr_source = (
        subprocess.run(
            [
                "git",
                "-C",
                str(enc_repo.path),
                "--attr-source=HEAD",
                "rev-parse",
                "--git-dir",
            ],
            env=clean_env(),
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    with freeze_workspace(
        GitTarget(repo=enc_repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_enc_fast",
    ) as ws_fast:
        if has_attr_source:
            assert ws_fast.reflink_used is True
        actual = _read_all(ws_fast.mounts[CODE_MOUNT])
    assert actual == expected
    assert actual["sub/sub2/x.bin"] == b"\x00\x01\x02raw"
    assert actual["sub/a.txt"] == "\ufeffhi\r\nworld\r\n".encode("utf-16-le")
    assert actual["idsub/b.txt"] == b"line1\r\nline2\r\n"

    # Unnormalized legacy CRLF blob under `text` and pre-expanded `$Id:` under `ident`:
    # refresh detects `needs update` and falls back to `git checkout`, stamping stat cache.
    for name, attr_body, blob_body in (
        ("legacy_crlf", b"legacy.txt text\n", b"a\r\nb\r\n"),
        (
            "legacy_ident",
            b"legacy.txt ident\n",
            b"$Id: 0000000000000000000000000000000000000000 $\n",
        ),
    ):
        lrepo = repo_cls.init(tmp_path / name)
        _stage_blob(lrepo, ".gitattributes", attr_body)
        _stage_blob(lrepo, "legacy.txt", blob_body)
        _stage_blob(lrepo, "other.txt", b"plain\n")
        lrepo.git("commit", "-qm", "base")
        lrepo.write("legacy.txt", blob_body)
        lrepo.write("other.txt", b"plain\n")
        with freeze_workspace(
            GitTarget(repo=lrepo.path, base="main", head="main"),
            {},
            staging_dir=tmp_path / f"stage_{name}",
        ) as ws:
            assert ws.reflink_used is False
            dbg = repo_cls(ws.mounts[CODE_MOUNT]).git(
                "ls-files", "--debug", "legacy.txt"
            )
            assert "mtime: 0:0" not in dbg
            assert "ino: 0\n" not in dbg

    sym_attr = repo_cls.init(tmp_path / "sym_attr_repo")
    _stage_blob(sym_attr, ".gitattributes", b"*.txt eol=crlf\n", mode="120000")
    _stage_blob(sym_attr, "note.txt", b"a\nb\n")
    _stage_blob(sym_attr, "plain.bin", b"raw-bytes\n")
    sym_attr.git("commit", "-qm", "symlink gitattributes")
    sym_attr.write("note.txt", b"a\nb\n")
    sym_attr.write("plain.bin", b"raw-bytes\n")

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: False)
    with freeze_workspace(
        GitTarget(repo=sym_attr.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_sym_base",
    ) as ws_sb:
        exp_note = (ws_sb.mounts[CODE_MOUNT] / "note.txt").read_bytes()

    monkeypatch.setattr(reflink_mod, "_can_ficlone", lambda: True)
    with freeze_workspace(
        GitTarget(repo=sym_attr.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_sym_fast",
    ) as ws_sf:
        assert ws_sf.reflink_used is False
        assert (ws_sf.mounts[CODE_MOUNT] / "note.txt").read_bytes() == exp_note

    long_s = repo_cls.init(tmp_path / "long_s_attr")
    _stage_blob(long_s, ".gitattribute\u017f", b"*.txt eol=crlf\n")
    _stage_blob(long_s, "ok.txt", b"hello\n")
    long_s.git("commit", "-qm", "long s gitattributes")
    long_s.write("ok.txt", b"hello\n")
    with freeze_workspace(
        GitTarget(repo=long_s.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage_long_s",
    ) as ws_ls:
        assert ws_ls.reflink_used is False
        assert (ws_ls.mounts[CODE_MOUNT] / "ok.txt").read_bytes() == b"hello\n"
