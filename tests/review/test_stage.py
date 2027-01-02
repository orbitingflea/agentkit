"""Tests for flock-locked staging directories, stale stage reaping, and dir_fd cleanup."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import signal
import stat
import subprocess
import sys
import tempfile
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Any

import pytest
from workspace_support import freeze_workspace

from agentkit.review import CODE_MOUNT, ConfigError, GitTarget, PathTarget
from agentkit.review._workspace import stage as stage_mod

_P = "agentkit-review-run-"


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raises(exc: BaseException) -> Any:
    def _fn(*_a: Any, **_kw: Any) -> Any:
        raise exc

    return _fn


@contextlib.contextmanager
def _check_fds() -> Generator[None, None, None]:
    before = _open_fd_count()
    yield
    assert _open_fd_count() == before


@contextlib.contextmanager
def _open_dir(
    path: Path, flags: int = stage_mod._DIR_FLAGS
) -> Generator[int, None, None]:
    fd = os.open(path, flags)
    try:
        yield fd
    finally:
        os.close(fd)


def _assert_locked(path: Path) -> None:
    with _open_dir(path) as fd, pytest.raises(BlockingIOError):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _run_stage(
    target: PathTarget,
    staging: Path,
    *,
    sentinel: bool = False,
    check_fds: bool = False,
) -> None:
    ctx = _check_fds() if check_fds else contextlib.nullcontext()
    with ctx, freeze_workspace(target, {}, staging_dir=staging) as ws:
        assert ws.root.name.startswith(_P)
        if sentinel:
            assert (ws.root / stage_mod._SENTINEL).is_file()
    assert not ws.root.exists()


def _write_files(root: Path, files: Mapping[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _plain_target(
    tmp_path: Path, files: Mapping[str, str] = {"a.txt": "ok\n"}
) -> PathTarget:
    src = _write_files(tmp_path / "plain", files)
    cfg = tmp_path / "agentkit.review.toml"
    cfg.write_text("", encoding="utf-8")
    return PathTarget(src, cfg)


def _make_dir(parent: Path, name: str) -> Path:
    d = parent / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _make_stage(
    staging: Path,
    name: str,
    *,
    sentinel: str | None = "",
    files: Mapping[str, str] = {},
) -> Path:
    d = _write_files(staging / name, files)
    if sentinel is not None:
        (d / stage_mod._SENTINEL).write_text(sentinel, encoding="ascii")
    return d


def _patch_stat(st: os.stat_result, index: int, value: int) -> os.stat_result:
    vals = list(st)
    vals[index] = value
    return os.stat_result(vals)


def _call_rmdir(real_rmdir: Any, path: Any, dir_fd: int | None) -> None:
    real_rmdir(path) if dir_fd is None else real_rmdir(path, dir_fd=dir_fd)


@contextlib.contextmanager
def _spawn_stage_child(
    code: str, *args: object
) -> Generator[tuple[subprocess.Popen[str], Path], None, None]:
    proc = subprocess.Popen(
        [sys.executable, "-c", code, *(str(a) for a in args)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line, proc.stderr.read() if proc.stderr else ""
        yield proc, Path(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def test_reaps_abandoned_stage_after_sigkill_preserving_active_and_other_dirs(
    tmp_path: Path,
) -> None:
    target = _plain_target(tmp_path, {"nested/doc.md": "hello\n"})
    staging = _make_dir(tmp_path, "staging")
    other = _make_stage(staging, "other", files={"keep.txt": "other\n"})
    child_code = (
        "import sys; from pathlib import Path\n"
        "from agentkit.review import PathTarget\n"
        "from agentkit.review._workspace import freeze_workspace, resolve_inputs\n"
        "src, cfg, stg = map(Path, sys.argv[1:4])\n"
        "target = resolve_inputs(PathTarget(src, cfg), {})\n"
        "with freeze_workspace(target, staging_dir=stg) as ws:\n"
        "    print(ws.root, flush=True); sys.stdin.read()\n"
    )
    with _spawn_stage_child(child_code, target.path, target.project_file, staging) as (
        proc,
        abandoned,
    ):
        assert abandoned.is_dir()
        with freeze_workspace(target, {}, staging_dir=staging) as active_ws:
            assert abandoned.is_dir() and active_ws.root != abandoned
            assert _text(abandoned / "code" / "nested" / "doc.md") == "hello\n"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=5)

    assert abandoned.is_dir()
    with freeze_workspace(target, {}, staging_dir=staging) as next_ws:
        assert not abandoned.exists()
        assert _text(other / "keep.txt") == "other\n" and next_ws.root.is_dir()
    assert not next_ws.root.exists()


def test_managed_stage_concurrency_symlinks_hardlinks_and_stubborn_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, staging = _plain_target(tmp_path), _make_dir(tmp_path, "staging")
    out_dir = _write_files(tmp_path / "out_d", {"secret.txt": "keep\n"})
    out_f, out_hl = tmp_path / "out_f.txt", tmp_path / "out_hl.txt"
    for p, content in ((out_f, "ro\n"), (out_hl, "hl\n")):
        p.write_text(content, encoding="utf-8")
        os.chmod(p, 0o400)

    sym_top, file_top = staging / f"{_P}sym", staging / f"{_P}file"
    os.symlink(out_dir, sym_top)
    file_top.write_text("not-a-dir\n", encoding="utf-8")

    foreign = _make_stage(staging, f"{_P}foreign", files={"keep.txt": "other\n"})
    foreign_ino = foreign.stat().st_ino
    stubborn = _make_stage(staging, f"{_P}stubborn", files={"stuck.txt": "x\n"})
    stale = _make_stage(staging, f"{_P}old", files={"code/sub/ro.txt": "ro\n"})
    ro_sub = stale / "code" / "sub"
    os.chmod(ro_sub / "ro.txt", 0o400)
    os.symlink(out_dir, ro_sub / "link_dir")
    os.symlink(out_f, ro_sub / "link_file")
    os.symlink(tmp_path / "missing_target", ro_sub / "dangling")
    os.link(out_hl, ro_sub / "hard_file")
    for d in (ro_sub, stale / "code", stale):
        os.chmod(d, 0o500)
    stale2 = _make_stage(staging, f"{_P}old2", files={"f.txt": "bye\n"})

    real_fstat, real_rmdir = os.fstat, os.rmdir

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        return _patch_stat(st, 4, os.geteuid() + 1) if st.st_ino == foreign_ino else st

    def fake_rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        if dir_fd is None and Path(path).name == stubborn.name:
            raise OSError("busy")
        _call_rmdir(real_rmdir, path, dir_fd)

    monkeypatch.setattr(stage_mod.os, "fstat", fake_fstat)
    monkeypatch.setattr(stage_mod.os, "rmdir", fake_rmdir)

    with _check_fds():
        try:
            with freeze_workspace(target, {}, staging_dir=staging) as outer_ws:
                assert outer_ws.root.name.startswith(_P)
                assert (outer_ws.root / stage_mod._SENTINEL).is_file()
                assert not stale.exists() and not stale2.exists()
                assert _text(foreign / "keep.txt") == "other\n"
                assert stubborn.is_dir() and sym_top.is_symlink() and file_top.is_file()
                assert _text(out_dir / "secret.txt") == "keep\n"
                assert stat.S_IMODE(out_f.stat().st_mode) == 0o400
                assert stat.S_IMODE(out_hl.stat().st_mode) == 0o400

                with freeze_workspace(target, {}, staging_dir=staging) as inner_ws:
                    assert inner_ws.root != outer_ws.root and outer_ws.root.is_dir()
                    assert _text(outer_ws.mounts[CODE_MOUNT] / "a.txt") == "ok\n"
                    _assert_locked(outer_ws.root)
                assert not inner_ws.root.exists() and outer_ws.root.is_dir()
            assert not outer_ws.root.exists()
        finally:
            os.chmod(out_f, 0o600)
            os.chmod(out_hl, 0o600)
            if stale.exists():
                os.chmod(stale, 0o700)


def test_empty_dir_fd_handles_deep_readonly_tree_cross_device_and_ascent_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, staging = _plain_target(tmp_path), _make_dir(tmp_path, "staging")

    # Tree deeper than Python's recursion limit (1150 levels), every level locked 0o500.
    deep_root = _make_stage(staging, f"{_P}deep")
    depth = 1150
    cur_fd = os.open(deep_root, stage_mod._DIR_FLAGS)

    def _touch(name: str) -> None:
        os.close(
            os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400, dir_fd=cur_fd)
        )

    try:
        for i in range(depth):
            os.mkdir("d", 0o700, dir_fd=cur_fd)
            if i % 100 == 0:
                _touch("f")
            nxt = os.open("d", stage_mod._DIR_FLAGS, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt
        _touch("leaf")
        for _ in range(depth):
            os.fchmod(cur_fd, 0o500)
            parent = os.open("..", stage_mod._DIR_FLAGS, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = parent
        os.fchmod(cur_fd, 0o500)
    finally:
        os.close(cur_fd)

    with _check_fds(), freeze_workspace(target, {}, staging_dir=staging) as ws:
        assert not deep_root.exists() and ws.root.is_dir()
    assert not ws.root.exists()

    # Cross-device subdirs (direct + nested) skipped without fchmod/descent/sentinel unlink.
    xdev = _make_stage(
        staging,
        f"{_P}xdev",
        files={
            "mnt/keep.txt": "mount\n",
            "sub/nested_mnt/keep.txt": "nested\n",
            "sub/del.txt": "del\n",
            "sibling.txt": "del\n",
        },
    )
    mnt_inos = {
        (xdev / "mnt").stat().st_ino,
        (xdev / "sub" / "nested_mnt").stat().st_ino,
    }
    real_fstat, real_fchmod = os.fstat, os.fchmod
    fchmod_inos: list[int] = []

    def xdev_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        return _patch_stat(st, 2, st.st_dev + 1) if st.st_ino in mnt_inos else st

    def track_fchmod(fd: int, mode: int) -> None:
        fchmod_inos.append(real_fstat(fd).st_ino)
        real_fchmod(fd, mode)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "fstat", xdev_fstat)
        mp.setattr(stage_mod.os, "fchmod", track_fchmod)
        with _open_dir(xdev) as rfd:
            assert not stage_mod.remove_stage(xdev, rfd)
    assert (
        not (xdev / "sibling.txt").exists() and not (xdev / "sub" / "del.txt").exists()
    )
    assert _text(xdev / "mnt" / "keep.txt") == "mount\n"
    assert _text(xdev / "sub" / "nested_mnt" / "keep.txt") == "nested\n"
    assert (xdev / stage_mod._SENTINEL).is_file() and mnt_inos.isdisjoint(fchmod_inos)
    with stage_mod.open_stage(staging):
        assert not xdev.exists()

    # Late orphan file appearing before sentinel unlink keeps _SENTINEL intact.
    orphan = _make_stage(tmp_path, "orphan_root", files={"a.txt": "1\n"})
    real_listdir, listdir_calls = os.listdir, 0

    def inject_orphan(path: Any = ".") -> list[str]:
        nonlocal listdir_calls
        if isinstance(path, int):
            listdir_calls += 1
            if listdir_calls == 2:
                (orphan / "late.txt").write_text("late\n", encoding="utf-8")
        return real_listdir(path)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "listdir", inject_orphan)
        with _open_dir(orphan) as rfd:
            assert not stage_mod._empty_dir_fd(rfd, unlink_last=stage_mod._SENTINEL)
    assert (orphan / stage_mod._SENTINEL).is_file() and (orphan / "late.txt").is_file()
    with _open_dir(orphan) as rfd:
        assert stage_mod.remove_stage(orphan, rfd)
    assert not orphan.exists()

    # Ascent parent (st_dev, st_ino) mismatch aborts without calling rmdir.
    ascent = _make_dir(tmp_path, "ascent_root")
    child = _make_dir(ascent, "child")
    ascent_ino, seen_root, rmdir_calls, real_rmdir = (
        ascent.stat().st_ino,
        0,
        [],
        os.rmdir,
    )

    def mismatch_fstat(fd: int) -> os.stat_result:
        nonlocal seen_root
        st = real_fstat(fd)
        if st.st_ino == ascent_ino:
            seen_root += 1
            if seen_root >= 2:
                return _patch_stat(st, 1, st.st_ino + 999999)
        return st

    def record_rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        rmdir_calls.append(str(path))
        _call_rmdir(real_rmdir, path, dir_fd)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "fstat", mismatch_fstat)
        mp.setattr(stage_mod.os, "rmdir", record_rmdir)
        with _check_fds(), _open_dir(ascent) as rfd:
            with pytest.raises(OSError) as exc_info:
                stage_mod._empty_dir_fd(rfd)
            assert exc_info.value.errno == errno.EXDEV
    assert rmdir_calls == [] and child.is_dir()


def _assert_stage_refused(target: PathTarget, staging: Path, match: str) -> None:
    with (
        _check_fds(),
        pytest.raises(ConfigError, match=match),
        freeze_workspace(target, {}, staging_dir=staging),
    ):
        pass


def test_open_stage_refuses_without_lock_and_retries_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _plain_target(tmp_path)
    real_mkdtemp, real_rmdir = tempfile.mkdtemp, os.rmdir

    # 1. A filesystem without flock is refused and the candidate is removed.
    s_eop = _make_dir(tmp_path, "s_eop")
    with monkeypatch.context() as mp:
        mp.setattr(
            stage_mod.fcntl, "flock", _raises(OSError(errno.EOPNOTSUPP, "no flock"))
        )
        _assert_stage_refused(target, s_eop, "staging_dir .*no flock")
    assert list(s_eop.iterdir()) == []

    # 2. LOCK_EX held on staging_dir itself does not block a stage.
    s_busy = _make_dir(tmp_path, "s_busy")
    with _open_dir(s_busy) as dir_fd:
        fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_stage(target, s_busy, sentinel=True)

    # 3. Unscannable staging_dir skips reaping.
    s_scan, real_scandir = _make_dir(tmp_path, "s_scandir"), os.scandir

    def fail_scandir(path: Any = ".") -> Any:
        if isinstance(path, (str, os.PathLike)) and Path(path) == s_scan:
            raise PermissionError("no scan")
        return real_scandir(path)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "scandir", fail_scandir)
        _run_stage(target, s_scan, check_fds=True)

    # 4. os.fchmod failure removes cand WHILE STILL HOLDING LOCK_EX, then closes fd.
    s_fchmod, events, real_close, tracked_fd = (
        _make_dir(tmp_path, "s_fchmod"),
        [],
        os.close,
        -1,
    )

    def fail_fchmod(fd: int, mode: int) -> None:
        nonlocal tracked_fd
        tracked_fd = fd
        events.append("fchmod_fail")
        raise OSError(errno.EPERM, "fchmod denied")

    def track_rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        if dir_fd is None and Path(path).name.startswith(_P):
            _assert_locked(Path(path))
            events.append("rmdir_while_locked")
        _call_rmdir(real_rmdir, path, dir_fd)

    def track_close(fd: int) -> None:
        nonlocal tracked_fd
        if fd == tracked_fd:
            tracked_fd = -1
            events.append("close_lock")
        real_close(fd)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "fchmod", fail_fchmod)
        mp.setattr(stage_mod.os, "rmdir", track_rmdir)
        mp.setattr(stage_mod.os, "close", track_close)
        _assert_stage_refused(target, s_fchmod, "fchmod denied")
    assert events == ["fchmod_fail", "rmdir_while_locked", "close_lock"]
    assert list(s_fchmod.iterdir()) == []

    # 5. Contention on every attempt is refused after 5 tries.
    ex_attempts = 0

    def always_contended(fd: int, op: int) -> None:
        nonlocal ex_attempts
        ex_attempts += 1
        raise BlockingIOError("busy")

    s_exhaust = _make_dir(tmp_path, "s_exhaust")
    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.fcntl, "flock", always_contended)
        _assert_stage_refused(target, s_exhaust, "5 attempts")
    assert ex_attempts == 5
    assert list(s_exhaust.iterdir()) == []

    # 6. Transient races (ENOENT, ELOOP, UID mismatch, non-empty) retry and succeed.
    attempt, real_open, real_fstat = 0, os.open, os.fstat

    def flaky_mkdtemp(*args: Any, **kwargs: Any) -> str:
        nonlocal attempt
        attempt += 1
        d = real_mkdtemp(*args, **kwargs)
        if attempt == 4:
            (Path(d) / "intruder").write_text("x", encoding="utf-8")
        return d

    def flaky_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if isinstance(path, Path) and path.name.startswith(_P):
            if attempt == 1:
                raise FileNotFoundError("reaped")
            if attempt == 2:
                raise OSError(errno.ELOOP, "symlink")
        return real_open(path, flags, *args, **kwargs)

    def flaky_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        return _patch_stat(st, 4, os.geteuid() + 1) if attempt == 3 else st

    with monkeypatch.context() as mp:
        mp.setattr(tempfile, "mkdtemp", flaky_mkdtemp)
        mp.setattr(stage_mod.os, "open", flaky_open)
        mp.setattr(stage_mod.os, "fstat", flaky_fstat)
        _run_stage(target, _make_dir(tmp_path, "s_retry"), check_fds=True)
    assert attempt == 5

    # 7. lstat inode mismatch retries in creator and skips in reaper without unlinking.
    s_ino = _make_dir(tmp_path, "s_ino")
    stale_ino = _make_stage(s_ino, f"{_P}raced", files={"keep.txt": "raced\n"})
    real_lstat, cand_lstat_seen = os.lstat, 0

    def mismatched_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal cand_lstat_seen
        st = real_lstat(path, *args, **kwargs)
        p = Path(path)
        if p == stale_ino:
            return _patch_stat(st, 1, st.st_ino + 1)
        if p.parent == s_ino and p.name.startswith(_P):
            cand_lstat_seen += 1
            if cand_lstat_seen == 1:
                return _patch_stat(st, 1, st.st_ino + 1)
        return st

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "lstat", mismatched_lstat)
        _run_stage(target, s_ino, check_fds=True)
    assert cand_lstat_seen == 2 and _text(stale_ino / "keep.txt") == "raced\n"

    # 8. Errors from mkdtemp itself (e.g., ENOSPC) propagate directly.
    with monkeypatch.context() as mp:
        mp.setattr(tempfile, "mkdtemp", _raises(OSError(errno.ENOSPC, "disk full")))
        with (
            pytest.raises(OSError) as exc_info,
            freeze_workspace(target, {}, staging_dir=_make_dir(tmp_path, "s_enospc")),
        ):
            pass
    assert exc_info.value.errno == errno.ENOSPC


def test_managed_teardown_suppresses_oserror_and_propagates_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, staging = _plain_target(tmp_path), _make_dir(tmp_path, "staging")
    for teardown_exc, body_exc, expected_exc in (
        (OSError("teardown boom"), RuntimeError("caller-error"), RuntimeError),
        (KeyboardInterrupt(), None, KeyboardInterrupt),
    ):
        leaked: Path | None = None
        with (
            monkeypatch.context() as mp,
            _check_fds(),
            pytest.raises(expected_exc),
            freeze_workspace(target, {}, staging_dir=staging) as ws,
        ):
            mp.setattr(stage_mod, "_empty_dir_fd", _raises(teardown_exc))
            leaked = ws.root
            if body_exc is not None:
                raise body_exc
        assert leaked is not None and leaked.is_dir()
        with freeze_workspace(target, {}, staging_dir=staging) as ws:
            assert not leaked.exists() and ws.root.is_dir()
        assert not ws.root.exists()


def test_locked_stage_rejects_symlink_leaf_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _plain_target(tmp_path, {"a.txt": "hello\n"})
    staging, outside_dir = _make_dir(tmp_path, "staging"), _make_dir(tmp_path, "out")
    os.chmod(outside_dir, 0o500)
    real_mkdtemp, triggered = tempfile.mkdtemp, False

    def raced_mkdtemp(*args: Any, **kwargs: Any) -> str:
        nonlocal triggered
        raw = real_mkdtemp(*args, **kwargs)
        if not triggered and kwargs.get("prefix") == _P:
            triggered = True
            os.rmdir(raw)
            os.symlink(outside_dir, raw)
        return raw

    monkeypatch.setattr(tempfile, "mkdtemp", raced_mkdtemp)
    try:
        with freeze_workspace(target, {}, staging_dir=staging) as ws:
            assert ws.root.parent == Path(os.path.realpath(staging))
            assert ws.root.name.startswith(_P) and ws.root != outside_dir.resolve()
        assert (
            outside_dir.is_dir() and stat.S_IMODE(outside_dir.stat().st_mode) == 0o500
        )
    finally:
        os.chmod(outside_dir, 0o700)


def test_reap_preserves_unsentinel_dirs_and_active_input_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    staging = _make_dir(tmp_path, "staging")
    user_dir = _make_stage(
        staging, f"{_P}user", sentinel=None, files={"keep.txt": "user\n"}
    )
    os.chmod(user_dir, 0o500)
    sym_dir = _make_stage(
        staging, f"{_P}sym", sentinel=None, files={"keep.txt": "sym\n"}
    )
    outside = tmp_path / "out_sent.txt"
    outside.write_text("x\n", encoding="utf-8")
    os.symlink(outside, sym_dir / stage_mod._SENTINEL)
    dir_sent = _make_stage(
        staging, f"{_P}dir", sentinel=None, files={"keep.txt": "dir\n"}
    )
    (dir_sent / stage_mod._SENTINEL).mkdir()
    active_in = _make_stage(
        staging, f"{_P}in", sentinel="123\n", files={"sub/doc.md": "important\n"}
    )
    active_att = (
        _make_stage(staging, f"{_P}att", sentinel="123\n", files={"note.txt": "att\n"})
        / "note.txt"
    )
    stale = _make_stage(staging, f"{_P}stale", files={"old.txt": "stale\n"})
    cfg = tmp_path / "agentkit.review.toml"
    cfg.write_text("", encoding="utf-8")

    try:
        pt = PathTarget(active_in / "sub", cfg)
        with freeze_workspace(pt, {"note": active_att}, staging_dir=staging) as ws:
            assert _text(ws.mounts[CODE_MOUNT] / "doc.md") == "important\n"
            assert _text(ws.mounts[ws.attachments["note"]]) == "att\n"
            assert not stale.exists() and _text(user_dir / "keep.txt") == "user\n"
            assert stat.S_IMODE(user_dir.stat().st_mode) == 0o500
            assert _text(sym_dir / "keep.txt") == "sym\n"
            assert _text(dir_sent / "keep.txt") == "dir\n"
            assert (active_in / "sub" / "doc.md").is_file() and active_att.is_file()

        git_stg = _make_dir(tmp_path, "git_staging")
        active_repo = type(git_repo).init(git_stg / f"{_P}repo")
        active_repo.commit("init", files={"app.py": "x = 1\n"})
        (active_repo.path / stage_mod._SENTINEL).write_text("123\n", encoding="ascii")
        with freeze_workspace(
            GitTarget(repo=active_repo.path, base="main", head="main"),
            {},
            staging_dir=git_stg,
        ) as git_ws:
            assert _text(git_ws.mounts[CODE_MOUNT] / "app.py") == "x = 1\n"
            assert (active_repo.path / "app.py").is_file()

        real_rmdir, interrupted = os.rmdir, False

        def fail_subdir_rmdir(path: Any, *, dir_fd: int | None = None) -> None:
            nonlocal interrupted
            if dir_fd is not None and not interrupted:
                interrupted = True
                raise KeyboardInterrupt()
            _call_rmdir(real_rmdir, path, dir_fd)

        partial: Path | None = None
        with (
            monkeypatch.context() as mp,
            pytest.raises(KeyboardInterrupt),
            freeze_workspace(pt, {}, staging_dir=staging) as pws,
        ):
            partial = pws.root
            mp.setattr(stage_mod.os, "rmdir", fail_subdir_rmdir)
        assert partial is not None and partial.is_dir()
        assert (partial / stage_mod._SENTINEL).is_file()
        with freeze_workspace(pt, {}, staging_dir=staging):
            assert not partial.exists()
    finally:
        if user_dir.exists():
            os.chmod(user_dir, 0o700)


@contextlib.contextmanager
def _umask(mask: int) -> Generator[None, None, None]:
    old = os.umask(mask)
    try:
        yield
    finally:
        os.umask(old)


def test_open_stage_removes_unreadable_dirs_and_refuses_unreadable_stage(
    tmp_path: Path,
) -> None:
    staging = _make_dir(tmp_path, "staging")
    with _check_fds(), stage_mod.open_stage(staging) as stage:
        nested = _write_files(stage / "sub" / "nested", {"file.txt": "hi\n"})
        os.chmod(nested, 0o155)
        os.chmod(stage / "sub", 0o155)
    assert list(staging.iterdir()) == []

    if os.geteuid() != 0:
        with (
            _check_fds(),
            _umask(0o400),
            pytest.raises(ConfigError, match="cannot lock a stage"),
            stage_mod.open_stage(staging),
        ):
            pass
        assert list(staging.iterdir()) == []


def test_stage_busy_keeps_stage_locked_until_exit(tmp_path: Path) -> None:
    staging = _make_dir(tmp_path, "staging")
    child_code = (
        "import sys; from pathlib import Path\n"
        "from agentkit.review._workspace.stage import StageBusy, open_stage\n"
        "ref = None\n"
        "try:\n"
        "    with open_stage(Path(sys.argv[1])) as s:\n"
        "        ref = s; (s / 'note.txt').write_text('busy\\n', encoding='utf-8')\n"
        "        raise StageBusy('draining')\n"
        "except KeyboardInterrupt as exc:\n"
        "    assert isinstance(exc, StageBusy)\n"
        "print(ref, flush=True); sys.stdin.read()\n"
    )
    with _spawn_stage_child(child_code, staging) as (proc, busy_stage):
        assert proc.stdin is not None
        assert _text(busy_stage / "note.txt") == "busy\n"
        assert (busy_stage / stage_mod._SENTINEL).is_file()
        _assert_locked(busy_stage)
        with stage_mod.open_stage(staging) as other:
            assert other != busy_stage and busy_stage.is_dir()
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0

    with stage_mod.open_stage(staging):
        assert not busy_stage.exists()


def test_open_stage_rewinds_reused_dir_fd_before_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reusing a dir fd after an earlier listdir must rewind before cleanup (Btrfs)."""
    staging = _make_dir(tmp_path, "staging")
    real_listdir = os.listdir
    real_lseek = os.lseek
    real_close = os.close
    cached_by_fd: dict[int, list[str]] = {}

    def stale_listdir(path: Any = ".") -> list[str]:
        if isinstance(path, int):
            if path in cached_by_fd:
                return list(cached_by_fd[path])
            entries = real_listdir(path)
            cached_by_fd[path] = list(entries)
            return entries
        return real_listdir(path)

    def tracking_lseek(fd: int, pos: int, whence: int) -> int:
        res = real_lseek(fd, pos, whence)
        if pos == 0 and whence == os.SEEK_SET:
            cached_by_fd.pop(fd, None)
        return res

    def tracking_close(fd: int) -> None:
        cached_by_fd.pop(fd, None)
        real_close(fd)

    with monkeypatch.context() as mp:
        mp.setattr(stage_mod.os, "listdir", stale_listdir)
        mp.setattr(stage_mod.os, "lseek", tracking_lseek)
        mp.setattr(stage_mod.os, "close", tracking_close)
        with stage_mod.open_stage(staging) as stage:
            code = stage / "code"
            code.mkdir()
            (code / "a.txt").write_text("hello\n", encoding="utf-8")
            os.chmod(code / "a.txt", 0o444)
            os.chmod(code, 0o555)
        assert not stage.exists()
        assert list(staging.iterdir()) == []


def test_reaps_abandoned_pr_repo_and_push_gate_stages(tmp_path: Path) -> None:
    staging = _make_dir(tmp_path, "staging")
    pr_stale = _make_stage(
        staging,
        "agentkit-review-pr-repo-stale",
        files={"pr-repo.git/objects/pack/p.pack": "pack\n"},
    )
    pg_stale = _make_stage(
        staging,
        "agentkit-review-push-gate-stale",
        files={"published.git/HEAD": "ref: refs/heads/main\n"},
    )
    pr_unsentinel = _make_stage(
        staging,
        "agentkit-review-pr-repo-unmanaged",
        sentinel=None,
        files={"keep.txt": "keep\n"},
    )
    pg_unsentinel = _make_stage(
        staging,
        "agentkit-review-push-gate-unmanaged",
        sentinel=None,
        files={"keep.txt": "keep\n"},
    )
    os.chmod(pr_stale / "pr-repo.git" / "objects" / "pack" / "p.pack", 0o444)
    os.chmod(pr_stale / "pr-repo.git" / "objects" / "pack", 0o500)

    with _check_fds(), stage_mod.open_stage(staging):
        assert not pr_stale.exists()
        assert not pg_stale.exists()
        assert _text(pr_unsentinel / "keep.txt") == "keep\n"
        assert _text(pg_unsentinel / "keep.txt") == "keep\n"

    child_code = (
        "import sys; from pathlib import Path\n"
        "from agentkit.review._workspace.stage import open_stage\n"
        "stg, pfx = Path(sys.argv[1]), sys.argv[2]\n"
        "with open_stage(stg, prefix=pfx) as s:\n"
        "    (s / 'data.bin').write_text('x\\n', encoding='utf-8')\n"
        "    print(s, flush=True); sys.stdin.read()\n"
    )
    for prefix in (stage_mod.PR_REPO_STAGE_PREFIX, stage_mod.PUSH_GATE_STAGE_PREFIX):
        with _spawn_stage_child(child_code, staging, prefix) as (proc, abandoned):
            assert abandoned.name.startswith(prefix)
            with stage_mod.open_stage(staging) as active:
                assert active != abandoned and abandoned.is_dir()
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=5)
        assert abandoned.is_dir()
        with stage_mod.open_stage(staging):
            assert not abandoned.exists()

    protected_stage = _make_stage(
        staging,
        "agentkit-review-pr-repo-protected",
        files={"keep.txt": "keep\n"},
    )
    with (
        stage_mod.open_stage(
            staging,
            prefix=stage_mod.PUSH_GATE_STAGE_PREFIX,
            protected_dirs=stage_mod._ancestor_dir_ids([protected_stage / "keep.txt"]),
        ),
        stage_mod.open_stage(staging),
    ):
        assert _text(protected_stage / "keep.txt") == "keep\n"
    with stage_mod.open_stage(staging):
        assert not protected_stage.exists()

    with (
        pytest.raises(ValueError, match="unsupported stage prefix"),
        stage_mod.open_stage(staging, prefix="unrelated-"),
    ):
        pass


def test_review_preserves_host_owned_paths_in_sentinel_stages(
    tmp_path: Path, host_config_writer: Any
) -> None:
    from agentkit.review import review

    staging = _make_dir(tmp_path, "staging")
    stale = _make_stage(staging, f"{_P}stale", files={"old.txt": "old\n"})
    runs_db = _make_stage(staging, f"{_P}runsdb") / "runs.sqlite"
    runs_marker = runs_db.parent / "keep.txt"
    runs_marker.write_text("keep\n", encoding="utf-8")
    calls_db = _make_stage(staging, f"{_P}callsdb") / "calls.sqlite"
    calls_marker = calls_db.parent / "keep.txt"
    calls_marker.write_text("keep\n", encoding="utf-8")
    runner_py = _make_stage(staging, f"{_P}runner") / "custom_runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run(req):\n"
        "    return SeatResult(reply='{\"issues\": []}')\n",
        encoding="utf-8",
    )
    auth_file = _make_stage(staging, f"{_P}auth") / "creds.json"
    auth_file.write_text(
        '{"token": "secret-token-value-1234567890"}\n', encoding="utf-8"
    )

    host = host_config_writer(
        "stage_host.toml",
        limits={"staging_dir": staging},
        runs_database=runs_db,
        calls_database=calls_db,
        runners={"custom": (runner_py, "run")},
        profiles={"a": ("custom", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
        extra_toml=f'[harnesses.claude]\nauth_files = ["{auth_file.as_posix()}"]\n',
    )
    target = _plain_target(tmp_path)
    assert target.project_file is not None
    target.project_file.write_text("[code_review]\n", encoding="utf-8")

    res = review(target, host_config=host)
    assert res.status == "ok"
    assert res.archive_error is None
    assert not stale.exists()
    assert runs_db.is_file()
    assert runs_marker.is_file()
    assert calls_db.is_file()
    assert calls_marker.is_file()
    assert runner_py.is_file()
    assert auth_file.is_file()


def test_privacy_check_and_recheck_preserve_host_owned_paths(
    tmp_path: Path, host_config_writer: Any
) -> None:
    from agentkit.review import privacy_check, privacy_recheck

    staging = _make_dir(tmp_path, "staging")
    stale = _make_stage(staging, f"{_P}stale", files={"old.txt": "old\n"})
    runs_db = _make_stage(staging, f"{_P}runsdb") / "runs.sqlite"
    runs_marker = runs_db.parent / "keep.txt"
    runs_marker.write_text("keep\n", encoding="utf-8")
    calls_db = _make_stage(staging, f"{_P}callsdb") / "calls.sqlite"
    calls_marker = calls_db.parent / "keep.txt"
    calls_marker.write_text("keep\n", encoding="utf-8")
    runner_py = _make_stage(staging, f"{_P}runner") / "privacy_runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run(req):\n"
        '    choice = "clean" if req.seat.model == "m-strong" else "leak"\n'
        '    return SeatResult(reply=f\'{{"choice": "{choice}", "reason": "ok"}}\')\n',
        encoding="utf-8",
    )
    auth_file = _make_stage(staging, f"{_P}auth") / "creds.json"
    auth_file.write_text(
        '{"token": "secret-token-value-1234567890"}\n', encoding="utf-8"
    )
    real_rule = tmp_path / "real_rule.md"
    real_rule.write_text("No leaks.\n", encoding="utf-8")
    rule_link = _make_stage(staging, f"{_P}rulelink") / "rule.md"
    os.symlink(real_rule, rule_link)

    host = host_config_writer(
        "privacy_stage_host.toml",
        limits={"staging_dir": staging},
        runs_database=runs_db,
        calls_database=calls_db,
        runners={"custom": (runner_py, "run")},
        profiles={"fast": ("custom", "m-fast"), "strong": ("custom", "m-strong")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            f'[harnesses.claude]\nauth_files = ["{auth_file.as_posix()}"]\n'
            "[privacy_check]\n"
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
            f'rules = ["{rule_link.as_posix()}"]\n'
        ),
    )
    src_dir = _make_dir(tmp_path, "src_input")
    (src_dir / "a.txt").write_text("hello\n", encoding="utf-8")

    first = privacy_check(PathTarget(path=src_dir), host_config=host)
    assert first.status == "ok"
    assert first.choice == "leak"
    assert first.verdict_id is not None
    assert not stale.exists()
    assert runs_db.is_file()
    assert runs_marker.is_file()
    assert calls_db.is_file()
    assert calls_marker.is_file()
    assert runner_py.is_file()
    assert auth_file.is_file()
    assert rule_link.is_symlink()

    stale2 = _make_stage(staging, f"{_P}stale2", files={"old2.txt": "old2\n"})
    second = privacy_recheck(verdict_id=first.verdict_id, host_config=host)
    assert second.status == "ok"
    assert second.choice == "clean"
    assert not stale2.exists()
    assert runs_db.is_file()
    assert calls_db.is_file()
    assert runner_py.is_file()
    assert auth_file.is_file()
    assert rule_link.is_symlink()


def test_symlink_dotdot_config_paths_avoid_false_boundary_refusal(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    from agentkit.review import GitTarget, SeatResult, review

    base_sha = git_repo.commit("base", files={"a.py": "x = 1\n"})
    head_sha = git_repo.commit("head", files={"a.py": "x = 2\n"})

    staging = _make_dir(tmp_path, "staging")
    outside = _make_dir(tmp_path, "outside")
    outside_sub = _make_dir(outside, "sub")

    real_host = host_config_writer(
        "outside/host.toml",
        limits={"staging_dir": staging},
        runs_database=False,
        calls_database=False,
        profiles={"a": ("claude", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    real_proj = outside / "project.toml"
    real_proj.write_text("[code_review]\n", encoding="utf-8")

    in_input_link = git_repo.path / "to_outside_sub"
    os.symlink(outside_sub, in_input_link)
    host_via_dotdot = in_input_link / ".." / real_host.name
    proj_via_dotdot = in_input_link / ".." / real_proj.name

    res = review(
        GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        host_config=host_via_dotdot,
        config_file=proj_via_dotdot,
        runner_override={"claude": lambda _req: SeatResult(reply='{"issues": []}')},
    )
    assert res.status == "ok"

    holder = _make_stage(staging, f"{_P}dotdot")
    holder_link = holder / "to_outside_sub"
    os.symlink(outside_sub, holder_link)
    res2 = review(
        GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        host_config=holder_link / ".." / real_host.name,
        config_file=real_proj,
        runner_override={"claude": lambda _req: SeatResult(reply='{"issues": []}')},
    )
    assert res2.status == "ok"
    assert holder_link.is_symlink()
