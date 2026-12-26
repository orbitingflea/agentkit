from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest
from archive_helpers import (
    ATTACH_RAW,
    ATTACH_REL,
    PACK_CLAUDE,
    PACK_NAME,
    PACK_NATIVE,
    T3_CHILD,
    T3_THREAD,
    pack_combine,
    pack_companion,
    pack_packed,
    setup_pack_archive,
    t3_fixture,
    t3_write,
)

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._view_archive import (
    resolve_archived_for_path,
    resolve_archived_for_session_id,
)
from agentkit.agent._view_archive_config import (
    ARCHIVE_CACHE_DIR_ENV,
    ARCHIVE_CACHE_MAX_BYTES_ENV,
    ArchiveConfig,
    resolve_archive_config,
    validate_archive_inputs,
)
from agentkit.agent._view_archive_pack import Frame, _read_object


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup_pack_archive(tmp_path, monkeypatch)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ARCHIVE_CACHE_DIR_ENV, "~/cache")
    return tmp_path / "cache" / "pack1"


def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default = resolve_archive_config()
    assert default.cache_dir is None
    assert default.cache_max_bytes == 2 << 30
    settings = tmp_path / ".agentkit/config.json"
    settings.write_text(
        json.dumps({"transcriptArchive": {"cacheDir": "~/a", "cacheMaxBytes": 42}})
    )
    configured = resolve_archive_config()
    assert configured.cache_dir == tmp_path / "a"
    assert configured.cache_max_bytes == 42
    monkeypatch.setenv(ARCHIVE_CACHE_DIR_ENV, "~/b")
    monkeypatch.setenv(ARCHIVE_CACHE_MAX_BYTES_ENV, "1234")
    override = resolve_archive_config()
    assert override.cache_dir == tmp_path / "b"
    assert override.cache_max_bytes == 1234
    monkeypatch.setenv(ARCHIVE_CACHE_DIR_ENV, "")
    assert resolve_archive_config().cache_dir is None
    monkeypatch.delenv(ARCHIVE_CACHE_DIR_ENV)
    monkeypatch.delenv(ARCHIVE_CACHE_MAX_BYTES_ENV)
    for invalid in ("", "relative", True, "/x\0"):
        settings.write_text(json.dumps({"transcriptArchive": {"cacheDir": invalid}}))
        with pytest.raises(agentkit.agent.ConfigError):
            resolve_archive_config()
    for invalid in (True, 0, -1, "1", 1.5):
        settings.write_text(
            json.dumps({"transcriptArchive": {"cacheMaxBytes": invalid}})
        )
        with pytest.raises(agentkit.agent.ConfigError):
            resolve_archive_config()
    settings.unlink()
    for value in ("0", "-1", "1.1", "1MiB"):
        monkeypatch.setenv(ARCHIVE_CACHE_MAX_BYTES_ENV, value)
        with pytest.raises(agentkit.agent.ConfigError):
            resolve_archive_config()
        with pytest.raises(agentkit.agent.ConfigError):
            validate_archive_inputs()


def test_reuse_by_id_and_path(tmp_path: Path, cache: Path) -> None:
    origin = tmp_path / PACK_NAME
    pack_packed(tmp_path, origin)
    assert (
        agentkit.agent.read_session_view(thread_id=PACK_NATIVE).events[0].text == "ask"
    )
    files = list((tmp_path / "packs").iterdir())
    assert len(files) == 2
    for remote in files:
        local = cache / remote.name
        assert local.read_bytes() == remote.read_bytes()
        assert local.stat().st_mode & 0o077 == 0
        remote.unlink()
    assert agentkit.agent.read_session_view(path=origin).events[1].text == "reply"
    assert (
        agentkit.agent.read_session_view(thread_id=PACK_NATIVE).events[0].text == "ask"
    )

    cfg = resolve_archive_config()
    hit = resolve_archived_for_path(origin, cfg)
    assert hit and hit.read and hit.read() == PACK_CLAUDE.encode()
    (tmp_path / "index").unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        resolve_archived_for_path(origin, cfg)


def test_t3_by_alias(tmp_path: Path, cache: Path) -> None:
    remote = tmp_path / "packs"
    t3_write(remote, t3_fixture())
    (remote / "index.tsv").rename(tmp_path / "index")
    assert (
        agentkit.agent.read_session_view(thread_id=T3_THREAD).events[0].text == "问\n?"
    )
    remote.rename(tmp_path / "offline")
    assert (
        agentkit.agent.read_session_view(thread_id=T3_CHILD).events[0].text == "问\n?"
    )


def test_attachment(
    tmp_path: Path, cache: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    batch = pack_packed(tmp_path, tmp_path / PACK_NAME)
    pack_combine(tmp_path, batch, pack_companion(tmp_path))
    args = ["view", PACK_NATIVE, "--attachment", ATTACH_REL]
    assert main(args) == 0
    assert capsysbinary.readouterr().out == ATTACH_RAW
    (tmp_path / "packs").rename(tmp_path / "offline")
    assert main(args) == 0
    assert capsysbinary.readouterr().out == ATTACH_RAW


def _read_session(config: ArchiveConfig) -> list[str]:
    assert config.pack_dir
    remote = config.pack_dir.stat()
    opened = []
    original = os.open

    def capture(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        directory = kwargs.get("dir_fd")
        if directory is not None and os.path.samestat(remote, os.fstat(directory)):
            opened.append(path)
        return original(path, flags, *args, **kwargs)

    with patch("os.open", capture):
        hit = resolve_archived_for_session_id(PACK_NATIVE, config)
        assert hit and hit.read and hit.read() == PACK_CLAUDE.encode()
    return opened


def test_processes_fill_each_object_once(tmp_path: Path, cache: Path) -> None:
    pack_packed(tmp_path, tmp_path / PACK_NAME)
    cfg = resolve_archive_config()
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        reads = list(pool.map(_read_session, [cfg] * 12))
    assert sorted(name for run in reads for name in run) == sorted(
        path.name for path in (tmp_path / "packs").iterdir()
    )


@pytest.mark.parametrize(
    "damage",
    [
        "batch",
        "prefix",
        "length",
        "symlink",
        "fifo",
        "directory",
        "empty",
        "oversize",
        "rename",
        "fsync",
    ],
)
def test_failed_fill(
    tmp_path: Path, cache: Path, damage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = tmp_path / PACK_NAME
    batch = pack_packed(tmp_path, origin)
    gz = next(batch.parent.glob("*.gz"))
    target = batch if damage in ("batch", "rename", "fsync") else gz
    if damage in ("batch", "prefix"):
        target.write_bytes(b"!" + target.read_bytes()[1:])
    elif damage == "length":
        target.write_bytes(target.read_bytes() + b"!")
    elif damage == "symlink":
        target.symlink_to(target.rename(tmp_path / "elsewhere"))
    elif damage == "fifo":
        target.unlink()
        os.mkfifo(target)
    elif damage == "directory":
        target.unlink()
        target.mkdir()
    elif damage in ("empty", "oversize"):
        with target.open("wb") as stream:
            stream.truncate(0 if damage == "empty" else 100_000_000)
    else:

        def fail(*args: Any, **kwargs: Any) -> None:
            raise OSError

        monkeypatch.setattr(os, "replace" if damage == "rename" else "fsync", fail)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(path=origin)
    expected = set() if target == batch else {batch.name}
    assert {item.name for item in cache.iterdir()} == expected


def test_sync_before_publication(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = sha256(b"abc").hexdigest() + ".batch"
    (tmp_path / "packs" / name).write_bytes(b"abc")
    synced = []
    fsync = os.fsync

    def record(fd: int) -> None:
        fsync(fd)
        synced.append((os.fstat(fd).st_ino, (cache / name).exists()))

    monkeypatch.setattr(os, "fsync", record)
    assert _read_object(resolve_archive_config(), name) == b"abc"
    assert synced == [
        ((cache / name).stat().st_ino, False),
        (cache.stat().st_ino, True),
    ]


@pytest.mark.parametrize(
    "damage", ["batch", "frame", "size", "link", "fifo", "hardlink"]
)
def test_corrupt_hit(tmp_path: Path, cache: Path, damage: str) -> None:
    origin = tmp_path / PACK_NAME
    batch = pack_packed(tmp_path, origin)
    name, offset, _, _ = json.loads(batch.read_text())[1][0]
    agentkit.agent.read_session_view(path=origin)
    local = cache / name
    if damage == "batch":
        (cache / batch.name).write_bytes(b"bad")
    elif damage == "frame":
        with local.open("r+b") as stream:
            stream.seek(offset)
            stream.write(b"!")
    elif damage == "size":
        local.write_bytes(b"x")
    else:
        local.unlink()
        if damage == "fifo":
            os.mkfifo(local)
        elif damage == "link":
            local.symlink_to(batch.parent / name)
        else:
            local.hardlink_to(batch.parent / name)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(path=origin)


@pytest.mark.parametrize("location", ["same", "child", "parent", "symlink", "subdir"])
def test_invalid_directory(tmp_path: Path, location: str) -> None:
    pack_packed(tmp_path, tmp_path / PACK_NAME)
    remote = tmp_path / "packs"
    local = tmp_path / "cache"
    if location == "symlink":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        local.symlink_to(elsewhere)
    elif location == "subdir":
        local.mkdir()
        (local / "pack1").symlink_to(remote)
    else:
        locations = {"same": remote, "child": remote / "cache", "parent": tmp_path}
        local = locations[location]
    config = replace(resolve_archive_config(), cache_dir=local)
    with pytest.raises(agentkit.agent.SessionViewError):
        resolve_archived_for_session_id(PACK_NATIVE, config)
    assert len(list(remote.iterdir())) == 2


@pytest.mark.parametrize("root", ["pack_dir", "archive_dir"])
@pytest.mark.parametrize("parent", [False, True])
def test_alias_cannot_evict_archive(
    tmp_path: Path,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    root: str,
    parent: bool,
) -> None:
    config = replace(resolve_archive_config(), cache_max_bytes=1)
    remote = getattr(config, root)
    remote.mkdir(exist_ok=True)
    remote.chmod(0o700)
    name = sha256(b"abc").hexdigest() + ".batch"
    (remote / name).write_bytes(b"abc")
    original = os.open

    def alias(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == (cache.parent if parent else "pack1"):
            return original(remote, flags)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", alias)
    with pytest.raises(ValueError):
        _read_object(config, name)
    assert (remote / name).read_bytes() == b"abc"
    assert not (remote / "pack1").exists()


def test_repeated_hits_skip_directory_scans(tmp_path: Path, cache: Path) -> None:
    config = resolve_archive_config()
    names = []
    for n in range(12):
        data = bytes([n])
        name = sha256(data).hexdigest() + ".batch"
        names.append(name)
        (tmp_path / "packs" / name).write_bytes(data)
        assert _read_object(config, name) == data
    reduced = replace(config, cache_max_bytes=2)
    with patch("os.scandir", wraps=os.scandir) as scans, patch("fcntl.flock") as lock:
        for n, name in enumerate(names):
            assert _read_object(config, name) == bytes([n])
        assert _read_object(reduced, names[-1]) == data
        scans.assert_not_called()
        lock.assert_not_called()
    assert len(list(cache.iterdir())) == len(names)
    (cache / names[0]).unlink()
    assert _read_object(reduced, names[0]) == bytes([0])
    assert len(list(cache.iterdir())) == 2


def test_slow_fill_does_not_block_other_objects(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = resolve_archive_config()
    names = []
    for data in (b"warm", b"slow", b"cold"):
        name = sha256(data).hexdigest() + ".batch"
        (tmp_path / "packs" / name).write_bytes(data)
        names.append(name)
    warm, slow, cold = names
    assert _read_object(config, warm) == b"warm"
    source = (tmp_path / "packs" / slow).stat()
    started, release = Event(), Event()
    read = os.read

    def pause(fd: int, count: int) -> bytes:
        if os.path.samestat(source, os.fstat(fd)):
            started.set()
            assert release.wait(15)
        return read(fd, count)

    monkeypatch.setattr(os, "read", pause)
    with ThreadPoolExecutor(2) as pool:
        waiting = pool.submit(_read_object, config, slow)
        try:
            assert started.wait(5)
            assert pool.submit(_read_object, config, warm).result(5) == b"warm"
            assert pool.submit(_read_object, config, cold).result(5) == b"cold"
        finally:
            release.set()
        assert waiting.result() == b"slow"


def test_capacity_and_recency(tmp_path: Path, cache: Path) -> None:
    config = replace(resolve_archive_config(), cache_max_bytes=6)
    names = []
    for data in (b"aaa", b"bbb", b"ccc", b"dddd"):
        name = sha256(data).hexdigest() + ".batch"
        (tmp_path / "packs" / name).write_bytes(data)
        names.append(name)
    first, second, third, oversized = names
    assert _read_object(config, first) == b"aaa"
    assert _read_object(config, second) == b"bbb"
    os.utime(cache / first, (1, 1))
    os.utime(cache / second, (2, 2))
    unrelated = cache / "unrelated.gz"
    unrelated.write_bytes(b"preserve")
    assert _read_object(config, first) == b"aaa"
    assert _read_object(config, third) == b"ccc"
    assert set(cache.iterdir()) == {cache / first, cache / third, unrelated}
    os.utime(cache / first, (1, 1))
    os.utime(cache / third, (2, 2))
    reduced = replace(config, cache_max_bytes=3)
    assert _read_object(reduced, third) == b"ccc"
    assert set(cache.iterdir()) == {cache / first, cache / third, unrelated}
    assert _read_object(reduced, oversized) == b"dddd"
    assert set(cache.iterdir()) == {cache / first, cache / third, unrelated}
    assert _read_object(replace(config, cache_max_bytes=2), first) == b"aaa"
    assert set(cache.iterdir()) == {cache / first, cache / third, unrelated}


def test_oversized_objects_skip_cache(tmp_path: Path, cache: Path) -> None:
    config = replace(resolve_archive_config(), cache_max_bytes=3)
    data = b"abcdef"
    name = sha256(data).hexdigest()
    folder = tmp_path / "packs"
    batch, payload = name + ".batch", name + ".gz"
    for key in (batch, payload):
        (folder / key).write_bytes(data)

    with patch("os.replace") as publish, patch("os.fsync") as sync:
        assert _read_object(config, batch) == data
        frame = Frame(payload, 1, 2, len(data))
        with patch("os.read", side_effect=AssertionError):
            assert _read_object(config, payload, frame) == b"bc"
        (folder / batch).write_bytes(b"xxxxxx")
        with pytest.raises(ValueError):
            _read_object(config, batch)
        publish.assert_not_called()
        sync.assert_not_called()
    assert not cache.exists() or not list(cache.iterdir())


def test_hit_evicted_after_open(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = resolve_archive_config()
    name = sha256(b"abc").hexdigest() + ".batch"
    (tmp_path / "packs" / name).write_bytes(b"abc")
    assert _read_object(config, name) == b"abc"
    original = os.open

    def evict(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = original(path, flags, *args, **kwargs)
        if path == name:
            (cache / name).unlink()
        return fd

    monkeypatch.setattr(os, "open", evict)
    assert _read_object(config, name) == b"abc"
    assert not (cache / name).exists()


def test_eviction_during_read(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(resolve_archive_config(), cache_max_bytes=3)
    name = sha256(b"abc").hexdigest() + ".gz"
    other = sha256(b"xyz").hexdigest() + ".batch"
    (tmp_path / "packs" / name).write_bytes(b"abc")
    (tmp_path / "packs" / other).write_bytes(b"xyz")
    pread = os.pread

    def evict(fd: int, length: int, offset: int) -> bytes:
        assert _read_object(config, other) == b"xyz"
        assert not (cache / name).exists()
        return pread(fd, length, offset)

    monkeypatch.setattr(os, "pread", evict)
    assert _read_object(config, name, Frame(name, 1, 2, 3)) == b"bc"


def test_stream_once_and_read_ranges_locally(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = resolve_archive_config()
    data = b"left" + bytes(2 << 20) + b"right"
    name = sha256(data).hexdigest() + ".gz"
    source = tmp_path / "packs" / name
    source.write_bytes(data)
    remote = source.stat()
    read, pread = os.read, os.pread
    position = 0
    ranges = []

    def track(fd: int, count: int) -> bytes:
        nonlocal position
        if not os.path.samestat(remote, os.fstat(fd)):
            return read(fd, count)
        assert os.lseek(fd, 0, os.SEEK_CUR) == position
        chunk = read(fd, count)
        position += len(chunk)
        return chunk

    def local(fd: int, count: int, offset: int) -> bytes:
        assert os.path.samestat((cache / name).stat(), os.fstat(fd))
        ranges.append((count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "read", track)
    monkeypatch.setattr(os, "pread", local)
    left = Frame(name, 0, 4, len(data))
    right = Frame(name, len(data) - 5, 5, len(data))
    assert _read_object(config, name, right) == b"right"
    assert _read_object(config, name, left) == b"left"
    assert position == len(data)
    assert ranges == [(5, len(data) - 5), (4, 0)]


def test_fresh_cache_checks_unrequested_bytes(tmp_path: Path, cache: Path) -> None:
    origin = tmp_path / PACK_NAME
    batch = pack_packed(tmp_path, origin)
    first = resolve_archive_config()
    hit = resolve_archived_for_path(origin, first)
    assert hit and hit.read and hit.read() == PACK_CLAUDE.encode()
    gz = next(batch.parent.glob("*.gz"))
    gz.write_bytes(b"!" + gz.read_bytes()[1:])
    assert hit.read() == PACK_CLAUDE.encode()
    fresh = replace(first, cache_dir=tmp_path / "fresh")
    cold = resolve_archived_for_path(origin, fresh)
    assert cold and cold.read
    with pytest.raises(agentkit.agent.SessionViewError):
        cold.read()
