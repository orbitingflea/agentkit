"""Tests for batched `git cat-file --batch` snapshot reads in `_sync_git`."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.memory import (
    AgentKitMemoryError,
    Pool,
    append_item,
    init_v3_pool,
    sync_synced_pool,
)
from agentkit.memory._git_commit import _sanitized_git_env
from agentkit.memory._sync_git import _parse_cat_file_batch, read_git_v3_snapshot


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@localhost")


def _blob_oid(repo: Path, rel_path: str) -> str:
    return _git(repo, "rev-parse", f"HEAD:{rel_path}")


@pytest.mark.parametrize("packed", [False, True])
def test_read_git_v3_snapshot_batches_deduped_oids_and_preserves_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packed: bool
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    v3 = repo / "v3"
    (v3 / "items").mkdir(parents=True)
    expected = {
        "v3/empty.bin": b"",
        "v3/binary.bin": b"\x00\xff\r\n\n\x00no-trailing-nl",
        "v3/items/dup_a.md": b"shared payload\n",
        "v3/items/dup_b.md": b"shared payload\n",
        "v3/items/with space.md": b"spaced body",
    }
    for rel, content in expected.items():
        target = v3 / rel.removeprefix("v3/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (repo / "outside.txt").write_text("ignored", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed")
    if packed:
        _git(repo, "repack", "-adq")

    import agentkit.memory._sync_git as sg_mod

    orig_run = sg_mod.subprocess.run
    cat_calls: list[bytes] = []

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, list) and "cat-file" in cmd:
            cat_calls.append(kwargs["input"])
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(sg_mod.subprocess, "run", _spy_run)
    snap = read_git_v3_snapshot(str(repo), "HEAD", _sanitized_git_env())

    assert snap == expected
    assert len(cat_calls) == 1
    requested_oids = cat_calls[0].decode("utf-8").splitlines()
    assert len(requested_oids) == 4
    assert len(set(requested_oids)) == 4


def test_read_git_v3_snapshot_empty_tree_skips_cat_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "README.md").write_text("no v3 yet\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")

    import agentkit.memory._sync_git as sg_mod

    orig_run = sg_mod.subprocess.run

    def _forbid_cat_file(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, list) and "cat-file" in cmd:
            raise AssertionError("cat-file should not run for empty v3 tree")
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(sg_mod.subprocess, "run", _forbid_cat_file)
    assert read_git_v3_snapshot(str(repo), "HEAD", _sanitized_git_env()) == {}


def test_read_git_v3_snapshot_fails_loud_on_missing_loose_blob(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    v3 = repo / "v3"
    v3.mkdir()
    (v3 / "a.txt").write_bytes(b"alpha")
    (v3 / "b.txt").write_bytes(b"beta")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed")

    oid = _blob_oid(repo, "v3/a.txt")
    obj_path = repo / ".git" / "objects" / oid[:2] / oid[2:]
    obj_path.chmod(0o644)
    obj_path.unlink()

    with pytest.raises(AgentKitMemoryError, match="cat-file failed"):
        read_git_v3_snapshot(str(repo), "HEAD", _sanitized_git_env())


def test_read_git_v3_snapshot_fails_loud_on_corrupt_loose_blob(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    v3 = repo / "v3"
    v3.mkdir()
    (v3 / "a.txt").write_bytes(b"alpha content")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed")

    oid = _blob_oid(repo, "v3/a.txt")
    obj_path = repo / ".git" / "objects" / oid[:2] / oid[2:]
    obj_path.chmod(0o644)
    obj_path.write_bytes(b"corrupt-not-zlib")

    with pytest.raises(AgentKitMemoryError, match="cat-file failed"):
        read_git_v3_snapshot(str(repo), "HEAD", _sanitized_git_env())


def test_read_git_v3_snapshot_fails_loud_on_corrupt_packfile(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    v3 = repo / "v3"
    v3.mkdir()
    (v3 / "a.txt").write_bytes(b"packed alpha content " * 50)
    (v3 / "b.txt").write_bytes(b"packed beta content " * 50)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed")
    _git(repo, "repack", "-adq")

    pack = next((repo / ".git" / "objects" / "pack").glob("*.pack"))
    raw = bytearray(pack.read_bytes())
    mid = len(raw) // 2
    for idx in range(mid, min(len(raw), mid + 16)):
        raw[idx] ^= 0xFF
    pack.chmod(0o644)
    pack.write_bytes(bytes(raw))

    with pytest.raises(AgentKitMemoryError, match="cat-file failed"):
        read_git_v3_snapshot(str(repo), "HEAD", _sanitized_git_env())


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"aaaa missing\n",
        b"bbbb blob 3\nabc\n",
        b"aaaa tree 3\nabc\n",
        b"aaaa blob nope\nabc\n",
        b"aaaa blob -1\n",
        b"aaaa blob 5\nabc",
        b"aaaa blob 3\nabcX",
        b"aaaa blob 3\nabc\nextra",
    ],
)
def test_parse_cat_file_batch_rejects_malformed_output(payload: bytes) -> None:
    with pytest.raises(AgentKitMemoryError, match="cat-file failed"):
        _parse_cat_file_batch(payload, [("aaaa", "v3/a.md")], b"")


def test_3way_sync_merge_uses_one_cat_file_per_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = tmp_path / "bare.git"
    bare.mkdir()
    _git(bare, "init", "-q", "--bare", "-b", "main")

    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    state_a = tmp_path / "sa"
    state_b = tmp_path / "sb"
    _git(tmp_path, "clone", "-q", str(bare), str(repo_a))
    _git(repo_a, "config", "user.name", "A")
    _git(repo_a, "config", "user.email", "a@localhost")
    init_v3_pool(repo_a, Pool.SYNCED)
    for idx in range(10):
        append_item(
            repo_a,
            Pool.SYNCED,
            state_dir=state_a,
            host_tag="a1",
            keywords=f"k{idx}",
            summary=f"Base item {idx}",
            sources=(f"repo:f{idx}.py#L1#sha:0123456789ab",),
            body=f"Base body {idx}.",
            auto_commit=True,
        )
    _git(repo_a, "push", "-q", "-u", "origin", "main")

    _git(tmp_path, "clone", "-q", str(bare), str(repo_b))
    _git(repo_b, "config", "user.name", "B")
    _git(repo_b, "config", "user.email", "b@localhost")

    append_item(
        repo_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="rem",
        summary="Remote item",
        sources=("repo:r.py#L1#sha:0123456789ab",),
        body="Remote body.",
        auto_commit=True,
    )
    _git(repo_a, "push", "-q")

    append_item(
        repo_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="loc",
        summary="Local item",
        sources=("repo:l.py#L1#sha:abcdef012345",),
        body="Local body.",
        auto_commit=True,
    )

    import agentkit.memory._sync_git as sg_mod

    orig_run = sg_mod.subprocess.run
    cat_count = 0

    def _count_cat(*args: Any, **kwargs: Any) -> Any:
        nonlocal cat_count
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, list) and "cat-file" in cmd:
            cat_count += 1
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(sg_mod.subprocess, "run", _count_cat)
    res = sync_synced_pool(repo_b, state_dir=state_b, auto_push=False)
    assert res.status == "merged"
    assert cat_count == 3
    assert len(list((repo_b / "v3" / "items").glob("*.md"))) == 12
