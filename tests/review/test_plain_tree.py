"""Tests for plain-folder tree staging, symlink guards, and attachment inputs."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from workspace_support import freeze_workspace

from agentkit.review import (
    CODE_MOUNT,
    Attachment,
    AttachmentInput,
    InputError,
    PathTarget,
)
from agentkit.review._workspace import FrozenWorkspace, resolve_inputs
from agentkit.review._workspace import reflink as reflink_mod
from agentkit.review._workspace import tree as tree_mod


def _hash_file(path: Path, update: Callable[[bytes], object]) -> None:
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                update(chunk)
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc


def _digest_tree(path: Path) -> str:
    h = hashlib.sha256()
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise InputError(f"cannot stat {path}: {exc}") from exc
    if stat.S_ISREG(st.st_mode):
        h.update(b"F\0")
        _hash_file(path, h.update)
        return h.hexdigest()
    if not stat.S_ISDIR(st.st_mode):
        raise InputError(f"unsupported file kind: {path}")
    h.update(b"D\0.\0")
    for entry in tree_mod.walk_tree(path):
        rel = entry.rel.as_posix()
        if entry.kind == "dir":
            h.update(f"D\0{rel}\0".encode("utf-8", "surrogateescape"))
        elif entry.kind == "symlink":
            h.update(
                f"L\0{rel}\0{entry.link_target}\0".encode("utf-8", "surrogateescape")
            )
        elif entry.kind == "file":
            h.update(f"F\0{rel}\0{entry.size}\0".encode("utf-8", "surrogateescape"))
            _hash_file(entry.path, h.update)
    return h.hexdigest()


@contextmanager
def _freeze(
    tmp_path: Path,
    src: Path,
    attachments: Mapping[str, AttachmentInput] | None = None,
    *,
    stage: str = "stage",
) -> Generator[FrozenWorkspace]:
    cfg = tmp_path / "agentkit.review.toml"
    cfg.write_text("", encoding="utf-8")
    with freeze_workspace(
        PathTarget(path=src, project_file=cfg),
        attachments or {},
        staging_dir=tmp_path / stage,
    ) as ws:
        yield ws


def test_plain_folder_preserves_empty_dirs_without_fake_git(tmp_path: Path) -> None:
    src, att_dir = tmp_path / "plain", tmp_path / "extra_dir"
    (src / "empty_sub").mkdir(parents=True)
    (src / "doc.md").write_text("hello\n", encoding="utf-8")
    att_dir.mkdir()
    (att_dir / "log.txt").write_text("ok\n", encoding="utf-8")

    with _freeze(tmp_path, src, {"logs": att_dir}) as ws:
        code_dir = ws.mounts[CODE_MOUNT]
        assert not (code_dir / ".git").exists()
        assert (code_dir / "empty_sub").is_dir()
        assert (code_dir / "doc.md").read_text("utf-8") == "hello\n"
        assert (ws.mounts[ws.attachments["logs"]] / "log.txt").is_file()


def test_escaping_symlink_and_case_colliding_attachments_refused(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("nope\n", encoding="utf-8")
    src = tmp_path / "folder"
    src.mkdir()
    os.symlink(outside, src / "escape")
    with pytest.raises(InputError, match="escaping symlink"), _freeze(tmp_path, src):
        pass

    good = tmp_path / "good"
    good.mkdir()
    (good / "a.txt").write_text("ok\n", encoding="utf-8")
    with (
        pytest.raises(InputError, match="collide"),
        _freeze(tmp_path, good, {"Notes": "one", "notes": "two"}),
    ):
        pass


def test_inspected_attachments_mount_and_affect_input_id(tmp_path: Path) -> None:
    src = tmp_path / "plain"
    src.mkdir()
    (src / "doc.md").write_text("hello\n", encoding="utf-8")
    body = tmp_path / "pr-body.md"
    body.write_text("PR body text\n", encoding="utf-8")

    with _freeze(tmp_path, src, {"pr-body.md": body, "title": "Fix bug"}) as ws:
        plain_id = ws.input_id
        assert ws.inspected_attachments == frozenset()

    for inspect, stage in ((False, "stage_false"), (True, "stage_inspected")):
        atts: dict[str, AttachmentInput] = {
            "pr-body.md": Attachment(body, inspect=inspect),
            "title": Attachment("Fix bug", inspect=inspect),
        }
        with _freeze(tmp_path, src, atts, stage=stage) as ws:
            assert (ws.input_id != plain_id) is inspect
            expected = frozenset({"pr-body.md", "title"}) if inspect else frozenset()
            assert ws.inspected_attachments == expected
            if inspect:
                m = ws.mounts
                body_p = m[ws.attachments["pr-body.md"]]
                assert body_p.read_text("utf-8") == "PR body text\n"
                assert m[ws.attachments["title"]].read_text("utf-8") == "Fix bug"
                resolved = resolve_inputs(PathTarget(path=src), atts)
                assert Path(os.path.realpath(body)) in resolved.input_roots

    with (
        pytest.raises(InputError, match="collide"),
        _freeze(tmp_path, src, {"Body": "a", "body": Attachment("b", inspect=True)}),
    ):
        pass
    bad_inspect: Any = "yes"
    with (
        pytest.raises(InputError, match="inspect must be a bool"),
        _freeze(tmp_path, src, {"bad": Attachment("x", inspect=bad_inspect)}),
    ):
        pass


def test_unreadable_subdir_raises_input_error(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root bypasses chmod 0000")
    src, att = tmp_path / "src", tmp_path / "att"
    (src / "secret").mkdir(parents=True)
    (src / "ok.txt").write_text("ok\n", encoding="utf-8")
    (src / "secret" / "hidden.txt").write_text("top-secret\n", encoding="utf-8")
    (src / ".git").mkdir()
    (att / "locked").mkdir(parents=True)
    (att / "locked" / "x.txt").write_text("x\n", encoding="utf-8")

    locked = (src / "secret", att / "locked", src / ".git")
    for d in locked:
        os.chmod(d, 0o000)
    try:
        with pytest.raises(InputError), _freeze(tmp_path, src):
            pass
        os.chmod(src / "secret", 0o700)
        with _freeze(tmp_path, src) as ws:
            assert ws.changed_paths == ("ok.txt", "secret/hidden.txt")
        os.chmod(src / "ok.txt", 0o000)
        with pytest.raises(InputError), _freeze(tmp_path, src):
            pass
        os.chmod(src / "ok.txt", 0o600)
        with pytest.raises(InputError), _freeze(tmp_path, src, {"extra": att}):
            pass
    finally:
        for d in locked:
            os.chmod(d, 0o700)
        os.chmod(src / "ok.txt", 0o600)


def test_dir_symlinks_tracked_in_changed_paths_digests_and_input_id(
    tmp_path: Path,
) -> None:
    def make_tree(root: Path) -> Path:
        for name in ("a", "b"):
            (root / name).mkdir(parents=True)
            (root / name / "f.txt").write_text("same\n", encoding="utf-8")
        os.symlink("a", root / "alias")
        return root / "alias"

    src_link = make_tree(tmp_path / "src")
    att_link = make_tree(tmp_path / "att")

    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws1:
        assert ws1.changed_paths == ("a/f.txt", "alias", "b/f.txt")
        staged = ws1.mounts[CODE_MOUNT] / "alias"
        assert staged.is_symlink() and os.readlink(staged) == "a"
        id1, att_digest1 = ws1.input_id, ws1.attachment_digests["extra"]

    src_link.unlink()
    os.symlink("b", src_link)
    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws2:
        assert ws2.input_id != id1
        assert ws2.attachment_digests["extra"] == att_digest1
        id2 = ws2.input_id

    att_link.unlink()
    os.symlink("b", att_link)
    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws3:
        assert ws3.attachment_digests["extra"] != att_digest1
        assert ws3.input_id != id2


@pytest.mark.parametrize(
    ("links", "should_fail"),
    [
        ({"sub/up": "..", "sub/escape": "up/../../nonexistent_outside"}, True),
        ({"dangling_escape": "../nonexistent_outside"}, True),
        ({"dir_escape": "../outside_dir"}, True),
        ({"reenter": "../case/doc.md"}, True),
        ({"sub/up": "..", "sub/reenter": "up/../case/doc.md"}, True),
        ({"a": "b", "b": "a"}, True),
        ({"sub/up": "..", "sub/dangling_ok": "../missing_inside"}, False),
    ],
)
def test_symlink_escape_guards_on_dangling_chains_and_reentry(
    tmp_path: Path, links: dict[str, str], should_fail: bool
) -> None:
    (tmp_path / "outside_dir").mkdir()
    src = tmp_path / "case"
    (src / "sub").mkdir(parents=True)
    (src / "doc.md").write_text("ok\n", encoding="utf-8")
    for rel, target in links.items():
        os.symlink(target, src / rel)

    if should_fail:
        with (
            pytest.raises(InputError, match="escaping symlink"),
            _freeze(tmp_path, src),
        ):
            pass
    else:
        with _freeze(tmp_path, src) as ws:
            assert set(links).issubset(ws.changed_paths)


def test_resolve_inputs_rejects_symlink_loops_before_staging(tmp_path: Path) -> None:
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)
    good = tmp_path / "good"
    good.mkdir()
    stage_dir = tmp_path / "never_created_stage"

    with pytest.raises(InputError, match="cannot stat path"):
        resolve_inputs(PathTarget(path=loop_a), {})
    with pytest.raises(InputError, match="cannot stat attachment path"):
        resolve_inputs(PathTarget(path=good), {"bad": loop_a})
    with (
        pytest.raises(InputError, match="cannot stat path"),
        freeze_workspace(PathTarget(path=loop_a), staging_dir=stage_dir),
    ):
        pass
    assert not stage_dir.exists()


def _fake_ficlone(dst_fd: int, src_fd: int) -> None:
    os.lseek(src_fd, 0, os.SEEK_SET)
    data = os.read(src_fd, 1_048_576)
    os.lseek(dst_fd, 0, os.SEEK_SET)
    while data:
        data = data[os.write(dst_fd, data) :]
    os.lseek(src_fd, 0, os.SEEK_SET)


def test_in_process_copy_preserves_metadata_and_matches_digest_tree(
    tmp_path: Path,
) -> None:
    src = tmp_path / "mixed"
    (src / "sub" / "deep").mkdir(parents=True)
    (src / "empty_dir").mkdir()
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    exe = src / "sub" / "run.sh"
    exe.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(exe, 0o755)
    ts = (1_700_000_000_123_456_000, 1_700_000_001_987_654_000)
    os.utime(exe, ns=ts)
    ro = src / "sub" / "readonly.txt"
    ro.write_text("locked\n", encoding="utf-8")
    os.chmod(ro, 0o444)
    big = src / "sub" / "deep" / "blob.bin"
    big.write_bytes((bytes(range(256)) * 1100) + b"tail")
    (src / "empty.txt").write_bytes(b"")
    os.symlink("run.sh", src / "sub" / "link.sh")

    dst = tmp_path / "copied"
    files, digest, _ = tree_mod._copy_plain_tree(
        src, dst, max_bytes=10_000_000, allow_git_skip=True
    )
    assert digest == _digest_tree(dst) and ".git/HEAD" not in files
    assert not (dst / ".git").exists()
    exe_st = os.lstat(dst / "sub" / "run.sh")
    assert stat.S_IMODE(exe_st.st_mode) == 0o755 and exe_st.st_mtime_ns == ts[1]
    assert stat.S_IMODE(os.lstat(dst / "sub" / "readonly.txt").st_mode) == 0o444
    assert (dst / "sub" / "deep" / "blob.bin").read_bytes() == big.read_bytes()

    with pytest.raises(InputError, match=r"nested \.git"):
        tree_mod._copy_plain_tree(
            src, tmp_path / "forbid_git", max_bytes=10_000_000, allow_git_skip=False
        )
    single_dst = tmp_path / "single_dir"
    s_files, s_digest, _ = tree_mod._copy_plain_tree(
        exe, single_dst, max_bytes=10_000, allow_git_skip=True
    )
    assert s_files == ["run.sh"] and s_digest == _digest_tree(single_dst)

    att_file, att_dst = tmp_path / "att.bin", tmp_path / "att_copied.bin"
    att_file.write_bytes(b"\x00\xffhello\n")
    assert tree_mod._copy_file_reflink(att_file, att_dst) == _digest_tree(att_dst)
    with _freeze(
        tmp_path, src, {"bin": att_file, "note": "inline text", "tree": single_dst}
    ) as ws:
        assert _digest_tree(ws.mounts[CODE_MOUNT]) == digest
        for key in ("bin", "note", "tree"):
            assert ws.attachment_digests[key] == _digest_tree(
                ws.mounts[ws.attachments[key]]
            )
        assert (
            stat.S_IMODE(os.lstat(ws.mounts[CODE_MOUNT] / "sub" / "run.sh").st_mode)
            == 0o555
        )


def test_ficlone_used_cached_on_unsupported_and_transient_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    for name, body in (
        ("a.txt", b"alpha\n"),
        ("b.txt", b"beta\n"),
        ("c.txt", b"gamma\n"),
        ("empty.txt", b""),
    ):
        (src / name).write_bytes(body)

    clone_calls = 0

    def count_clone(dst_fd: int, src_fd: int) -> None:
        nonlocal clone_calls
        clone_calls += 1
        _fake_ficlone(dst_fd, src_fd)

    monkeypatch.setattr(reflink_mod, "_ficlone", count_clone)
    with _freeze(tmp_path, src, stage="stg_ok") as ws:
        assert ws.reflink_used is True and clone_calls == 3
        assert (ws.mounts[CODE_MOUNT] / "b.txt").read_bytes() == b"beta\n"

    eop_calls = 0

    def unsupported_clone(_dst: int, _src: int) -> None:
        nonlocal eop_calls
        eop_calls += 1
        raise OSError(errno.EOPNOTSUPP, "no reflink")

    monkeypatch.setattr(reflink_mod, "_ficlone", unsupported_clone)
    with _freeze(tmp_path, src, stage="stg_eop") as ws:
        assert ws.reflink_used is False and eop_calls == 1
        assert (ws.mounts[CODE_MOUNT] / "c.txt").read_bytes() == b"gamma\n"

    partial_calls = 0

    def transient_clone(dst_fd: int, src_fd: int) -> None:
        nonlocal partial_calls
        partial_calls += 1
        if partial_calls == 1:
            os.write(dst_fd, b"CORRUPT")
            raise OSError(errno.EBUSY, "busy")
        _fake_ficlone(dst_fd, src_fd)

    monkeypatch.setattr(reflink_mod, "_ficlone", transient_clone)
    dst_partial = tmp_path / "dst_partial"
    _, dig, reflinked = tree_mod._copy_plain_tree(
        src, dst_partial, max_bytes=10_000, allow_git_skip=True
    )
    assert reflinked is True and partial_calls == 3
    assert (dst_partial / "a.txt").read_bytes() == b"alpha\n"
    assert dig == _digest_tree(dst_partial)


def test_max_bytes_fifo_rejection_and_size_change_digest_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "capped"
    src.mkdir()
    (src / "f1.bin").write_bytes(b"a" * 60)
    (src / "f2.bin").write_bytes(b"b" * 60)
    with pytest.raises(InputError, match="exceeds max_bytes"):
        tree_mod._copy_plain_tree(
            src, tmp_path / "cap_tree", max_bytes=100, allow_git_skip=True
        )
    with pytest.raises(InputError, match="exceeds max_bytes"):
        tree_mod._copy_plain_tree(
            src / "f1.bin", tmp_path / "cap_file", max_bytes=10, allow_git_skip=True
        )

    fifo_dir = tmp_path / "fifo_dir"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "pipe")
    with pytest.raises(InputError, match="special file refused"):
        tree_mod._copy_plain_tree(
            fifo_dir, tmp_path / "fifo_dst", max_bytes=1000, allow_git_skip=True
        )
    with pytest.raises(InputError, match="unsupported file kind"):
        tree_mod._copy_plain_tree(
            fifo_dir / "pipe",
            tmp_path / "fifo_top",
            max_bytes=1000,
            allow_git_skip=True,
        )

    race_src = tmp_path / "race"
    race_src.mkdir()
    target = race_src / "changing.txt"
    real_read, grew = tree_mod._read_into, False

    def growing_read(fd: int, buf: bytearray) -> int:
        nonlocal grew
        if not grew and os.fstat(fd).st_ino == target.stat().st_ino:
            grew = True
            with target.open("ab") as fh:
                fh.write(b"-actual-extra!!")
        return real_read(fd, buf)

    def no_clone(_d: int, _s: int) -> None:
        raise OSError(errno.EOPNOTSUPP, "no")

    monkeypatch.setattr(reflink_mod, "_ficlone", no_clone)
    monkeypatch.setattr(tree_mod, "_read_into", growing_read)
    target.write_bytes(b"12345")
    race_dst = tmp_path / "race_dst"
    _, race_digest, _ = tree_mod._copy_plain_tree(
        race_src, race_dst, max_bytes=1000, allow_git_skip=True
    )
    assert race_digest == _digest_tree(race_dst)
    grew = False
    target.write_bytes(b"12345")
    with pytest.raises(InputError, match="exceeds max_bytes"):
        tree_mod._copy_plain_tree(
            race_src, tmp_path / "race_cap", max_bytes=10, allow_git_skip=True
        )
    assert not (tmp_path / "race_cap" / "changing.txt").exists()


def test_copy_and_lock_readonly_mask_special_mode_bits(tmp_path: Path) -> None:
    src = tmp_path / "special_src"
    (src / "sub").mkdir(parents=True)
    src_file = src / "sub" / "tool.sh"
    src_file.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(src_file, 0o7755)
    assert stat.S_IMODE(os.lstat(src_file).st_mode) & 0o7000

    dst = tmp_path / "special_dst"
    tree_mod._copy_plain_tree(src, dst, max_bytes=10_000, allow_git_skip=True)
    assert stat.S_IMODE(os.lstat(dst / "sub" / "tool.sh").st_mode) == 0o755

    single_dst = tmp_path / "single" / "tool.sh"
    tree_mod._copy_file_reflink(src_file, single_dst)
    assert stat.S_IMODE(os.lstat(single_dst).st_mode) == 0o755

    lock_root = tmp_path / "lock_tree"
    lock_sub = lock_root / "sub"
    lock_sub.mkdir(parents=True)
    lock_file = lock_sub / "bin.sh"
    lock_file.write_text("#!/bin/sh\n", encoding="utf-8")
    for p in (lock_file, lock_sub, lock_root):
        os.chmod(p, 0o7755)
    try:
        tree_mod._lock_readonly(lock_root)
        for p in (lock_root, lock_sub, lock_file):
            assert stat.S_IMODE(os.lstat(p).st_mode) == 0o555
    finally:
        for p in (lock_root, lock_sub, lock_file):
            os.chmod(p, 0o700)
