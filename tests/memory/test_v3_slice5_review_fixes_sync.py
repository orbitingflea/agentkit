"""Tests for deterministic 3-way lossless-coexistence sync merge and journal apply."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import MappingProxyType

from agentkit.memory import (
    CompactorConfig,
    ConflictRecord,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    Pool,
    RedirectEntry,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    merge_v3_snapshots,
    parse_conflicts_json,
    parse_redirects_text,
    sync_synced_pool,
)


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def _make_config(tmp_path: Path, synced: Path, *, tag: str = "a1") -> HostConfig:
    seat = SeatProfile(name="s", runner="fake", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id=f"host-{tag}", tag=tag),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / f"state-{tag}",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=False, profile=seat),
        custom_runners=MappingProxyType({}),
    )


def _init_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    bare = tmp_path / "remote.git"
    bare.mkdir(parents=True)
    _git(bare, "init", "--bare", "-q", "-b", "v3")
    host_a = tmp_path / "host-a"
    host_b = tmp_path / "host-b"
    subprocess.run(["git", "clone", "-q", str(bare), str(host_a)], check=True)
    _git(host_a, "config", "user.name", "Host A")
    _git(host_a, "config", "user.email", "a@test")
    init_v3_pool(host_a, Pool.SYNCED, checked_date="2026-12-15")
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-qm", "init v3")
    _git(host_a, "push", "-q", "-u", "origin", "v3")
    subprocess.run(["git", "clone", "-q", str(bare), str(host_b)], check=True)
    _git(host_b, "config", "user.name", "Host B")
    _git(host_b, "config", "user.email", "b@test")
    return bare, host_a, host_b


def test_divergent_card_edit_forks_local_losslessly_with_conflict_and_two_parents(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = _init_pair(tmp_path)
    cfg_a = _make_config(tmp_path, host_a, tag="a1")
    cfg_b = _make_config(tmp_path, host_b, tag="b2")

    card_id, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=cfg_a.paths.state_dir,
        host_tag="a1",
        keywords="deploy, port",
        summary="Base summary",
        sources=("repo:cfg.toml#L1#sha:0123456789ab",),
        body="Base port is 8000.",
        auto_commit=True,
        auto_push=True,
    )
    res_ff = sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b)
    assert res_ff.status == "fast_forwarded"

    # Both hosts diverge on the same card ID without LLM merge.
    (host_a / "v3" / "items" / f"{card_id}.md").write_text(
        format_item(
            card_id,
            "deploy, port",
            "Remote summary",
            ("repo:cfg.toml#L1#sha:0123456789ab",),
            "Remote sets port 8080.",
            recorded_at="2026-12-15T10:00:00Z",
        ),
        encoding="utf-8",
    )
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-qm", "remote edit")
    _git(host_a, "push", "-q")

    (host_b / "v3" / "items" / f"{card_id}.md").write_text(
        format_item(
            card_id,
            "deploy, port",
            "Local summary",
            ("repo:cfg.toml#L1#sha:0123456789ab",),
            "Local sets port 9090.",
            recorded_at="2026-12-15T10:05:00Z",
        ),
        encoding="utf-8",
    )

    # Uncommitted local edit on host_b is committed and losslessly merged.
    res = sync_synced_pool(
        host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b, auto_push=True
    )
    assert res.status == "merged"
    assert res.pushed is True
    assert len(res.forked_items) == 1
    orig_id, fork_id = res.forked_items[0]
    assert orig_id == card_id
    assert fork_id != card_id

    # Remote stays at original ID; local version preserved at fresh L0 ID.
    assert "Remote sets port 8080." in (
        host_b / "v3" / "items" / f"{card_id}.md"
    ).read_text(encoding="utf-8")
    assert "Local sets port 9090." in (
        host_b / "v3" / "items" / f"{fork_id}.md"
    ).read_text(encoding="utf-8")

    # Canonical conflict links the pair and store passes lint cleanly.
    conflicts = parse_conflicts_json(
        (host_b / "v3" / "conflicts.json").read_text(encoding="utf-8"),
        pool=Pool.SYNCED,
    )
    assert len(conflicts) == 1
    assert {conflicts[0].id_a, conflicts[0].id_b} == {card_id, fork_id}
    assert lint_store(host_b, None, state_dir=cfg_b.paths.state_dir).ok

    # Two-parent merge commit preserving both local and remote history.
    parents = _git(host_b, "rev-list", "--parents", "-n1", "HEAD").split()
    assert len(parents) == 3


def test_merge_v3_snapshots_edit_vs_delete_preserves_live_card() -> None:
    cid = "s-00001a10001"
    base_item = format_item(
        cid,
        "k",
        "Base",
        ("repo:a.py#L1#sha:0123456789ab",),
        "Base body.",
        recorded_at="2026-12-15T00:00:00Z",
    ).encode("utf-8")
    edited_item = format_item(
        cid,
        "k",
        "Edited",
        ("repo:a.py#L1#sha:0123456789ab",),
        "Edited body.",
        recorded_at="2026-12-15T01:00:00Z",
    ).encode("utf-8")
    ch = format_channel("global", "Global", "always", "2026-12-15", [cid]).encode(
        "utf-8"
    )
    base = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{cid}.md": base_item,
        "v3/channels/global.md": ch,
    }
    ours = {**base, f"v3/items/{cid}.md": edited_item}
    theirs = {
        "v3/store.toml": b"version = 3\n",
        "v3/channels/global.md": format_channel(
            "global", "Global", "always", "2026-12-15", []
        ).encode("utf-8"),
    }
    res = merge_v3_snapshots(base, ours, theirs, mint_id=lambda _used: "s-00001a10002")
    assert res.merged_files[f"v3/items/{cid}.md"] == edited_item
    assert res.forked_items == ()


def _item_bytes(
    cid: str, body: str, *, recorded_at: str = "2026-12-15T00:00:00Z"
) -> bytes:
    return format_item(
        cid,
        "k",
        f"Summary {cid}",
        ("repo:a.py#L1#sha:0123456789ab",),
        body,
        recorded_at=recorded_at,
    ).encode("utf-8")


def test_merge_boundary_cut_handles_opposite_redirects_conflicts_and_redirected_edits() -> (
    None
):
    id_a = "s-00001a10001"
    id_b = "s-00001a10002"
    id_c = "s-00001a10003"
    base_a = _item_bytes(id_a, "Base A.")
    base_b = _item_bytes(id_b, "Base B.")
    base_c = _item_bytes(id_c, "Base C.")
    ch_global = format_channel(
        "global", "Global", "always", "2026-12-15", [id_a, id_b]
    ).encode("utf-8")
    base = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{id_a}.md": base_a,
        f"v3/items/{id_b}.md": base_b,
        f"v3/items/{id_c}.md": base_c,
        "v3/channels/global.md": ch_global,
    }

    # I01 + I10: opposite redirects A->B (ours, editing B) vs B->A (theirs, editing A)
    ours_b_merged = _item_bytes(id_b, "Merged A into B on ours.")
    theirs_a_merged = _item_bytes(id_a, "Merged B into A on theirs.")
    ours = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{id_b}.md": ours_b_merged,
        f"v3/items/{id_c}.md": base_c,
        "v3/channels/global.md": format_channel(
            "global", "Global", "always", "2026-12-15", [id_b]
        ).encode("utf-8"),
        "v3/redirects.tsv": format_redirects(
            [RedirectEntry(id_a, (id_b,), "2026-12-15")]
        ).encode("utf-8"),
    }
    theirs = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{id_a}.md": theirs_a_merged,
        f"v3/items/{id_c}.md": base_c,
        "v3/channels/global.md": format_channel(
            "global", "Global", "always", "2026-12-15", [id_a]
        ).encode("utf-8"),
        "v3/redirects.tsv": format_redirects(
            [RedirectEntry(id_b, (id_a,), "2026-12-15")]
        ).encode("utf-8"),
    }
    res_opp = merge_v3_snapshots(
        base, ours, theirs, mint_id=lambda _used: "s-00001b20009"
    )
    assert res_opp.merged_files[f"v3/items/{id_a}.md"] == theirs_a_merged
    assert f"v3/items/{id_b}.md" not in res_opp.merged_files
    assert res_opp.forked_items == ((id_b, "s-00001b20009"),)
    assert "Merged A into B on ours." in res_opp.merged_files[
        "v3/items/s-00001b20009.md"
    ].decode("utf-8")
    redirs = parse_redirects_text(
        res_opp.merged_files["v3/redirects.tsv"].decode("utf-8"), pool=Pool.SYNCED
    )
    assert [(r.old_id, r.new_ids) for r in redirs] == [(id_b, (id_a,))]
    conflicts = parse_conflicts_json(
        res_opp.merged_files["v3/conflicts.json"].decode("utf-8"), pool=Pool.SYNCED
    )
    assert len(conflicts) == 1
    assert {conflicts[0].id_a, conflicts[0].id_b} == {id_a, "s-00001b20009"}

    # I03 + I04: theirs records conflict (A, C) while ours deletes unchanged C and edits A
    rev_a = hashlib.sha256(base_a).hexdigest()
    rev_c = hashlib.sha256(base_c).hexdigest()
    theirs_conf = {
        **base,
        "v3/conflicts.json": format_conflicts_json(
            [
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_c,
                    rev_a=rev_a,
                    rev_b=rev_c,
                    noted_at="2026-12-15T01:00:00Z",
                )
            ]
        ).encode("utf-8"),
    }
    ours_del_c_edit_a = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{id_a}.md": _item_bytes(id_a, "Local edited A."),
        f"v3/items/{id_b}.md": base_b,
        "v3/channels/global.md": ch_global,
        "v3/conflicts.json": format_conflicts_json(
            [
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_b,
                    rev_a=hashlib.sha256(
                        _item_bytes(id_a, "Local edited A.")
                    ).hexdigest(),
                    rev_b=hashlib.sha256(base_b).hexdigest(),
                    noted_at="2026-12-15T01:05:00Z",
                )
            ]
        ).encode("utf-8"),
    }
    res_conf = merge_v3_snapshots(
        base,
        ours_del_c_edit_a,
        theirs_conf,
        mint_id=lambda _used: "s-00001b20010",
    )
    assert res_conf.merged_files[f"v3/items/{id_c}.md"] == base_c
    assert res_conf.merged_files[f"v3/items/{id_a}.md"] == base_a
    assert res_conf.forked_items == ((id_a, "s-00001b20010"),)
    conf_pairs = {
        (r.id_a, r.id_b): (r.rev_a, r.rev_b, r.noted_at)
        for r in parse_conflicts_json(
            res_conf.merged_files["v3/conflicts.json"].decode("utf-8"), pool=Pool.SYNCED
        )
    }
    assert conf_pairs[(id_a, id_c)] == (rev_a, rev_c, "2026-12-15T01:00:00Z")
    assert (id_a, id_b) not in conf_pairs
    moved = conf_pairs[(id_b, "s-00001b20010")]
    assert moved[0] == hashlib.sha256(base_b).hexdigest()
    assert moved[2] == "2026-12-15T01:05:00Z"

    # A local link between untouched cards keeps its whole record.
    kept = ConflictRecord(
        id_a=id_a,
        id_b=id_b,
        rev_a="1" * 64,
        rev_b="2" * 64,
        noted_at="2026-12-15T01:05:00Z",
        recheck_after="2026-12-20T00:00:00Z",
    )
    kept_json = format_conflicts_json([kept]).encode("utf-8")
    ours_link = {**base, "v3/conflicts.json": kept_json}
    res_kept = merge_v3_snapshots(base, ours_link, base, mint_id=lambda _used: "")
    assert res_kept.merged_files["v3/conflicts.json"] == kept_json
    assert (id_a, "s-00001b20010") in conf_pairs

    # The remote merged the two linked cards and split the result: no conflict is left.
    id_d = "s-00001a10004"
    split = {
        f"v3/items/{id_c}.md": base_c,
        f"v3/items/{id_d}.md": _item_bytes(id_d, "Split D."),
        "v3/redirects.tsv": format_redirects(
            [
                RedirectEntry(id_a, (id_b,), "2026-12-15"),
                RedirectEntry(id_b, (id_c, id_d), "2026-12-15"),
            ]
        ).encode("utf-8"),
    }
    res_split = merge_v3_snapshots(base, ours_link, split, mint_id=lambda _used: "")
    assert res_split.merged_files == split


def test_sync_git_validates_ff_merge_respects_gitignore_and_preserves_outside_v3(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = _init_pair(tmp_path)
    cfg_a = _make_config(tmp_path, host_a, tag="a1")
    cfg_b = _make_config(tmp_path, host_b, tag="b2")

    # I06 + I08: gitignored file under v3 is excluded and outside-v3 files have no staged reversion
    (host_a / ".gitignore").write_text("v3/*.secret\n", encoding="utf-8")
    (host_a / "README.txt").write_text("base readme\n", encoding="utf-8")
    _git(host_a, "add", ".gitignore", "README.txt")
    _git(host_a, "commit", "-qm", "add readme and gitignore")
    _git(host_a, "push", "-q")
    assert (
        sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir).status
        == "fast_forwarded"
    )

    (host_a / "README.txt").write_text("remote readme\n", encoding="utf-8")
    append_item(
        host_a,
        Pool.SYNCED,
        state_dir=cfg_a.paths.state_dir,
        host_tag="a1",
        keywords="a",
        summary="Item A",
        sources=("repo:a.py#L1#sha:0123456789ab",),
        body="Remote item.",
        auto_commit=True,
    )
    _git(host_a, "add", "README.txt")
    _git(host_a, "commit", "-qm", "remote readme edit")
    _git(host_a, "push", "-q")

    append_item(
        host_b,
        Pool.SYNCED,
        state_dir=cfg_b.paths.state_dir,
        host_tag="b2",
        keywords="b",
        summary="Item B",
        sources=("repo:b.py#L1#sha:abcdef012345",),
        body="Local item.",
        auto_commit=True,
    )
    (host_b / "v3" / "private.secret").write_text("secret\n", encoding="utf-8")
    res_m = sync_synced_pool(
        host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b, auto_push=True
    )
    assert res_m.status == "merged" and res_m.pushed is True
    assert (host_b / "README.txt").read_text(encoding="utf-8") == "remote readme\n"
    assert _git(host_b, "show", "HEAD:README.txt") == "remote readme"
    tracked_v3 = _git(host_b, "ls-tree", "-r", "--name-only", "HEAD", "v3").splitlines()
    assert "v3/private.secret" not in tracked_v3
    assert _git(host_b, "status", "--porcelain") == ""

    # I07: fast-forward sync rejects a remote commit that deletes store.toml
    assert (
        sync_synced_pool(host_a, state_dir=cfg_a.paths.state_dir).status
        == "fast_forwarded"
    )
    (host_a / "v3" / "store.toml").unlink()
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-qm", "corrupt remote")
    _git(host_a, "push", "-q")
    res_bad = sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b)
    assert res_bad.status == "error"
    assert "store.toml" in res_bad.error_message
    assert (host_b / "v3" / "store.toml").is_file()
    assert lint_store(host_b, None, state_dir=cfg_b.paths.state_dir).ok

    # I11: divergent merge rejects a snapshot missing required channels/global.md
    _, empty_a, empty_b = _init_pair(tmp_path / "i11")
    cfg_eb = _make_config(tmp_path / "i11", empty_b, tag="b2")
    (empty_a / "v3" / "channels" / "global.md").unlink()
    _git(empty_a, "add", "-A")
    _git(empty_a, "commit", "-qm", "remove global channel")
    _git(empty_a, "push", "-q")
    append_item(
        empty_b,
        Pool.SYNCED,
        state_dir=cfg_eb.paths.state_dir,
        host_tag="b2",
        keywords="k",
        summary="Local card",
        sources=("repo:c.py#L1#sha:0123456789ab",),
        body="Local unfiled card.",
        auto_commit=True,
    )
    res_noglobal = sync_synced_pool(
        empty_b, state_dir=cfg_eb.paths.state_dir, config=cfg_eb
    )
    assert res_noglobal.status == "error"
    assert "global.md" in res_noglobal.error_message
    assert (empty_b / "v3" / "channels" / "global.md").is_file()
    assert lint_store(empty_b, None, state_dir=cfg_eb.paths.state_dir).ok


def test_i09_divergent_merge_protects_dirty_non_v3_without_partial_v3_apply(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = _init_pair(tmp_path)
    cfg_a = _make_config(tmp_path, host_a, tag="a1")
    cfg_b = _make_config(tmp_path, host_b, tag="b2")

    (host_a / "README.txt").write_text("base\n", encoding="utf-8")
    _git(host_a, "add", "README.txt")
    _git(host_a, "commit", "-qm", "base readme")
    shared_id, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=cfg_a.paths.state_dir,
        host_tag="a1",
        keywords="shared",
        summary="Base",
        sources=("repo:s.md#L1#sha:0123456789ab",),
        body="Base body.",
        auto_commit=True,
        auto_push=True,
    )
    assert (
        sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir).status
        == "fast_forwarded"
    )

    (host_a / "README.txt").write_text("remote\n", encoding="utf-8")
    (host_a / "v3" / "items" / f"{shared_id}.md").write_text(
        format_item(
            shared_id,
            "shared",
            "Remote",
            ("repo:s.md#L1#sha:0123456789ab",),
            "Remote body.",
            recorded_at="2026-12-15T10:00:00Z",
        ),
        encoding="utf-8",
    )
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-qm", "remote diverge")
    _git(host_a, "push", "-q")

    (host_b / "v3" / "items" / f"{shared_id}.md").write_text(
        format_item(
            shared_id,
            "shared",
            "Local",
            ("repo:s.md#L1#sha:0123456789ab",),
            "Local body.",
            recorded_at="2026-12-15T10:05:00Z",
        ),
        encoding="utf-8",
    )
    _git(host_b, "add", "-A")
    _git(host_b, "commit", "-qm", "local diverge")
    head_before = _git(host_b, "rev-parse", "HEAD")
    (host_b / "README.txt").write_text("dirty local\n", encoding="utf-8")

    res_dirty = sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b)
    assert res_dirty.status == "error"
    assert _git(host_b, "rev-parse", "HEAD") == head_before
    assert "Local body." in (host_b / "v3" / "items" / f"{shared_id}.md").read_text(
        encoding="utf-8"
    )

    _git(host_b, "checkout", "--", "README.txt")
    res_ok = sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir, config=cfg_b)
    assert res_ok.status == "merged" and len(res_ok.forked_items) == 1
    assert (host_b / "README.txt").read_text(encoding="utf-8") == "remote\n"
    conflicts = json.loads((host_b / "v3" / "conflicts.json").read_text("utf-8"))
    assert len(conflicts) == 1
