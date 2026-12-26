"""Regression tests for fast-forward WAL atomicity and merged conflict revisions."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from agentkit.memory import (
    ConflictRecord,
    Pool,
    _journal,
    append_item,
    format_channel,
    format_conflicts_json,
    format_item,
    lint_store,
    merge_v3_snapshots,
    parse_conflicts_json,
    sync_synced_pool,
)
from agentkit.memory._journal import committed_tx_path
from tests.memory._support import append_a1, git, init_pair


def _fail_on_item_write(monkeypatch: pytest.MonkeyPatch, target_rel: str) -> None:
    real_write = _journal.atomic_write_bytes

    def _wrapped(path: Path, data: bytes, **kwargs: Any) -> None:
        if path.as_posix().endswith(target_rel):
            raise PermissionError(f"simulated write failure on {path}")
        real_write(path, data, **kwargs)

    monkeypatch.setattr(_journal, "atomic_write_bytes", _wrapped)


def test_fast_forward_sync_uses_wal_and_keeps_head_unchanged_on_apply_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_a, state_b = tmp_path / "state-a", tmp_path / "state-b"

    card_id, _ = append_a1(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        keywords="kw",
        summary="Remote card",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Remote body.",
        auto_commit=False,
    )
    global_ch = host_a / "v3" / "channels" / "global.md"
    global_ch.write_text(
        global_ch.read_text(encoding="utf-8").rstrip() + f"\n{card_id}\n",
        encoding="utf-8",
    )
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", "file remote card")
    git(host_a, "push", "-q")

    head_before = git(host_b, "rev-parse", "HEAD")
    index_before = git(host_b, "ls-files", "--stage", "v3")
    item_rel = f"v3/items/{card_id}.md"
    with monkeypatch.context() as mp:
        _fail_on_item_write(mp, item_rel)
        res = sync_synced_pool(host_b, state_dir=state_b)
        assert res.status == "error"
        assert git(host_b, "rev-parse", "HEAD") == head_before
        assert git(host_b, "ls-files", "--stage", "v3") == index_before
        assert git(host_b, "diff", "--cached") == ""
        assert committed_tx_path(state_b, Pool.SYNCED).is_file()
        with pytest.raises(PermissionError):
            lint_store(host_b, None, state_dir=state_b)

    report = lint_store(host_b, None, state_dir=state_b)
    assert report.ok
    assert report.items_checked == 1
    assert not committed_tx_path(state_b, Pool.SYNCED).exists()
    assert (host_b / item_rel).is_file()

    _, pub = append_item(
        host_b,
        Pool.SYNCED,
        host_tag="b2",
        state_dir=state_b,
        keywords="local",
        summary="Another card",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Another body.",
        auto_commit=False,
    )
    assert pub.status == "applied"
    after = lint_store(host_b, None, state_dir=state_b)
    assert after.ok
    assert after.items_checked == 2


@pytest.mark.parametrize("remote_action", ["edit", "delete"])
def test_recovered_fast_forward_advances_head_without_false_conflict_or_resurrection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote_action: str
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_a, state_b = tmp_path / "state-a", tmp_path / "state-b"

    card_id, _ = append_a1(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        keywords="kw",
        summary="Remote v1",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Remote body v1.",
        auto_commit=False,
    )
    global_ch = host_a / "v3" / "channels" / "global.md"
    base_global = global_ch.read_text(encoding="utf-8")
    global_ch.write_text(base_global.rstrip() + f"\n{card_id}\n", encoding="utf-8")
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", "remote v1")
    git(host_a, "push", "-q")

    item_rel = f"v3/items/{card_id}.md"
    with monkeypatch.context() as mp:
        _fail_on_item_write(mp, item_rel)
        assert sync_synced_pool(host_b, state_dir=state_b).status == "error"

    assert lint_store(host_b, None, state_dir=state_b).ok

    if remote_action == "edit":
        (host_a / item_rel).write_text(
            format_item(
                card_id,
                "kw",
                "Remote v2",
                ("repo:t.md#L1#sha:111111111111",),
                "Remote body v2.",
                recorded_at="2026-12-15T12:00:00Z",
            ),
            encoding="utf-8",
        )
    else:
        (host_a / item_rel).unlink()
        global_ch.write_text(base_global, encoding="utf-8")
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", f"remote {remote_action}")
    git(host_a, "push", "-q")
    remote_c2 = git(host_a, "rev-parse", "HEAD")

    res = sync_synced_pool(host_b, state_dir=state_b)
    assert res.status == "fast_forwarded"
    assert res.forked_items == ()
    assert git(host_b, "rev-parse", "HEAD") == remote_c2
    assert git(host_b, "status", "--porcelain") == ""
    assert (
        parse_conflicts_json(
            (host_b / "v3" / "conflicts.json").read_text(encoding="utf-8"),
            pool=Pool.SYNCED,
        )
        == ()
    )
    if remote_action == "edit":
        assert "Remote body v2." in (host_b / item_rel).read_text(encoding="utf-8")
    else:
        assert not (host_b / item_rel).exists()
    assert lint_store(host_b, None, state_dir=state_b).ok


def test_fast_forward_sync_preserves_ignored_untracked_files_under_v3_items(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_b = tmp_path / "state-b"

    (host_b / ".git" / "info" / "exclude").write_text(
        "v3/items/*.bak\n", encoding="utf-8"
    )
    backup = host_b / "v3" / "items" / "local.bak"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text("keep me\n", encoding="utf-8")

    (host_a / "README.txt").write_text("outside update\n", encoding="utf-8")
    git(host_a, "add", "README.txt")
    git(host_a, "commit", "-qm", "outside change")
    git(host_a, "push", "-q")

    res = sync_synced_pool(host_b, state_dir=state_b)
    assert res.status == "fast_forwarded"
    assert backup.read_text(encoding="utf-8") == "keep me\n"
    assert (host_b / "README.txt").read_text(encoding="utf-8") == "outside update\n"


def test_fast_forward_sync_blocks_dirty_non_v3_before_wal_and_advances_head_when_clean(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_a, state_b = tmp_path / "state-a", tmp_path / "state-b"

    (host_a / "README.txt").write_text("base\n", encoding="utf-8")
    git(host_a, "add", "README.txt")
    git(host_a, "commit", "-qm", "base readme")
    git(host_a, "push", "-q")
    assert sync_synced_pool(host_b, state_dir=state_b).status == "fast_forwarded"

    card_id, _ = append_a1(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        keywords="kw",
        summary="Updated card",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Updated body.",
        auto_commit=False,
    )
    (host_a / "README.txt").write_text("remote\n", encoding="utf-8")
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", "remote update")
    git(host_a, "push", "-q")
    remote_sha = git(host_a, "rev-parse", "HEAD")

    head_before = git(host_b, "rev-parse", "HEAD")
    (host_b / "README.txt").write_text("dirty local\n", encoding="utf-8")
    res_dirty = sync_synced_pool(host_b, state_dir=state_b)
    assert res_dirty.status == "error"
    assert git(host_b, "rev-parse", "HEAD") == head_before
    assert not committed_tx_path(state_b, Pool.SYNCED).exists()
    assert not (host_b / "v3" / "items" / f"{card_id}.md").exists()

    git(host_b, "checkout", "--", "README.txt")
    res_ok = sync_synced_pool(host_b, state_dir=state_b)
    assert res_ok.status == "fast_forwarded"
    assert git(host_b, "rev-parse", "HEAD") == remote_sha
    assert git(host_b, "status", "--porcelain") == ""
    assert not committed_tx_path(state_b, Pool.SYNCED).exists()
    assert (host_b / "README.txt").read_text(encoding="utf-8") == "remote\n"
    assert (host_b / "v3" / "items" / f"{card_id}.md").is_file()
    assert lint_store(host_b, None, state_dir=state_b).ok


def test_merge_v3_snapshots_recomputes_carried_conflict_revs_from_merged_bytes() -> (
    None
):
    id_a = "s-00001a10001"
    id_b = "s-00001a10002"
    base_a = format_item(
        id_a,
        "k",
        "Base A",
        ("repo:a.py#L1#sha:0123456789ab",),
        "Base A body.",
        recorded_at="2026-12-15T00:00:00Z",
    ).encode("utf-8")
    base_b = format_item(
        id_b,
        "k",
        "Base B",
        ("repo:b.py#L1#sha:0123456789ab",),
        "Base B body.",
        recorded_at="2026-12-15T00:00:00Z",
    ).encode("utf-8")
    theirs_a = format_item(
        id_a,
        "k",
        "Remote A",
        ("repo:a.py#L1#sha:0123456789ab",),
        "Remote edited A body.",
        recorded_at="2026-12-15T01:00:00Z",
    ).encode("utf-8")
    ch_global = format_channel(
        "global", "Global", "always", "2026-12-15", [id_a, id_b]
    ).encode("utf-8")
    base = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{id_a}.md": base_a,
        f"v3/items/{id_b}.md": base_b,
        "v3/channels/global.md": ch_global,
    }
    ours = {
        **base,
        "v3/conflicts.json": format_conflicts_json(
            [
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_b,
                    rev_a=hashlib.sha256(base_a).hexdigest(),
                    rev_b=hashlib.sha256(base_b).hexdigest(),
                    noted_at="2026-12-15T01:05:00Z",
                    recheck_after="2026-12-20T00:00:00Z",
                )
            ]
        ).encode("utf-8"),
    }
    theirs = {**base, f"v3/items/{id_a}.md": theirs_a}

    res = merge_v3_snapshots(base, ours, theirs, mint_id=lambda _used: "")
    conflicts = parse_conflicts_json(
        res.merged_files["v3/conflicts.json"].decode("utf-8"), pool=Pool.SYNCED
    )
    assert len(conflicts) == 1
    rec = conflicts[0]
    assert (rec.id_a, rec.id_b) == (id_a, id_b)
    assert rec.rev_a == hashlib.sha256(theirs_a).hexdigest()
    assert rec.rev_b == hashlib.sha256(base_b).hexdigest()
    assert rec.noted_at == "2026-12-15T01:05:00Z"
    assert rec.recheck_after == "2026-12-20T00:00:00Z"
