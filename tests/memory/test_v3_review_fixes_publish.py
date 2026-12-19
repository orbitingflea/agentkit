"""Regression tests for Slice 2 publish, conflict gate, redirect, and git review fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    GateError,
    Pool,
    PublishRequest,
    RedirectEntry,
    ValidationError,
    append_item,
    format_channel,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    load_item,
    mint_repo_source,
    publish,
    resolve_source,
    show_source,
)
from agentkit.memory._source import append_receipt

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S9 = "s-03k9ma10009"
L1 = "l-03k9ma10001"
TS = "2026-12-13T20:15:00Z"


def _make_src(repo: Path, rel: str, text: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return mint_repo_source(rel, 1, len(text.splitlines()), text)


def test_i01_delta_lint_allows_untouched_legacy_and_broken_refs_but_blocks_new(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src = _make_src(tmp_path / "code", "a.txt", "verified line\n")

    # Seed an untouched migrated legacy item in synced + broken cross-pool ref in local.
    (synced / "v3" / "items" / f"{S1}.md").write_text(
        format_item(
            S1,
            "legacy",
            "Migrated rule.",
            ["legacy:old-src#1"],
            "Untouched legacy item.",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    (local / "v3" / "items" / f"{L1}.md").write_text(
        format_item(
            L1,
            "local-broken",
            "Old relative link.",
            [src],
            "Pre-existing relative link [doc](./other.md).",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )

    # Full-pool lint remains strict and catches the broken local ref.
    assert not lint_store(synced, local, state_dir=state).ok

    # Anchored append to synced succeeds despite untouched migrated legacy item (I01).
    s_new, res_s = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="new",
        summary="New anchored item.",
        sources=[src],
        body="Anchored body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    assert res_s.status == "applied"

    # New write with legacy source is still rejected when allow_legacy_sources=False.
    with pytest.raises(GateError, match="legacy source forbidden"):
        append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords="bad",
            summary="Legacy write.",
            sources=["legacy:forbidden#1"],
            body="Bad legacy.",
            as_of="2026-12-13",
            auto_commit=False,
        )

    # Unrelated append to local succeeds despite untouched broken cross-pool H3 ref.
    _, res_l = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="ok",
        summary="Clean local item.",
        sources=[src],
        body=f"Valid ref to {s_new}.",
        as_of="2026-12-13",
        synced_root=synced,
        auto_commit=False,
    )
    assert res_l.status == "applied"

    # Deleting an item still referenced by an untouched channel file is blocked by H4.
    s_citer, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="citer",
        summary="Cites s_new.",
        sources=[src],
        body=f"Depends on {s_new}.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    assert s_citer != s_new
    global_ch = synced / "v3" / "channels" / "global.md"
    global_ch.write_text(
        format_channel(
            "global",
            "Global rules.",
            "always",
            "2026-12-13",
            sorted((s_new, s_citer)),
            pool=Pool.SYNCED,
        ),
        encoding="utf-8",
    )
    with pytest.raises(GateError, match=f"H4 dangling channel member pointer: {s_new}"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path=f"v3/items/{s_new}.md", content=None),),
                auto_commit=False,
            )
        )
    # Deleting s_new while updating its channel membership succeeds even when s_citer cites it in prose.
    res_del = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{s_new}.md", content=None),
                FileOp(
                    rel_path="v3/channels/global.md",
                    content=format_channel(
                        "global",
                        "Global rules.",
                        "always",
                        "2026-12-13",
                        [s_citer],
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    assert res_del.status == "applied"


def test_i03_i23_i52_cross_pool_orphaned_redirected_and_snapshot_tamper(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    receipt_log = tmp_path / "receipts.jsonl"
    code = tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src_s1 = _make_src(code, "s1.txt", "Synced original evidence\n")
    src_s2 = _make_src(code, "s2.txt", "Synced replacement evidence\n")
    src_l1 = _make_src(code, "l1.txt", "Local override evidence\n")

    id_s1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s1",
        summary="Synced 1.",
        sources=[src_s1],
        body="Synced 1 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_l1, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l1",
        summary="Local 1.",
        sources=[src_l1],
        body="Local 1 body.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
        auto_commit=False,
    )

    # I23: append_receipt rejects a verified source not belonging to item.sources.
    item_l1 = load_item(local / "v3" / "items" / f"{id_l1}.md", pool=Pool.LOCAL)
    unrelated_res = resolve_source(src_s1, repo_root=code)
    assert unrelated_res.verified
    with pytest.raises(ValidationError, match="does not belong to item sources"):
        append_receipt(
            receipt_log,
            item_id=item_l1.id,
            item_rev=item_l1.revision.sha256,
            allowed_sources=item_l1.sources,
            resolved=unrelated_res,
        )

    # I52: Tampering with partner_snapshot while keeping rev_a/rev_b unchanged is blocked!
    orig_conflicts = json.loads(
        (local / "v3" / "conflicts.json").read_text(encoding="utf-8")
    )
    tampered = json.loads(json.dumps(orig_conflicts))
    tampered[0]["partner_snapshot"]["summary"] = "Rewritten summary without receipts."
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=state,
                synced_root=synced,
                ops=(
                    FileOp(
                        rel_path="v3/conflicts.json",
                        content=(json.dumps(tampered, indent=2) + "\n").encode("utf-8"),
                    ),
                ),
                auto_commit=False,
            )
        )

    # I03 (redirected): redirect id_s1 -> id_s2; receipt for id_s2 + id_l1 unblocks resolution!
    id_s2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s2",
        summary="Synced 2.",
        sources=[src_s2],
        body="Synced 2 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{id_s1}.md", content=None),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [
                            RedirectEntry(
                                old_id=id_s1, new_ids=(id_s2,), date="2026-12-13"
                            )
                        ]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    show_source(
        synced, local, id_l1, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    show_source(
        synced, local, id_s2, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    res_redir = publish(
        PublishRequest(
            pool=Pool.LOCAL,
            pool_root=local,
            state_dir=state,
            synced_root=synced,
            receipt_log=receipt_log,
            ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
            auto_commit=False,
        )
    )
    assert res_redir.status == "applied"

    # I03 (orphaned): delete synced partner without redirect; show_source verifies partner_snapshot!
    receipt_log2 = tmp_path / "receipts2.jsonl"
    id_l2, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l2",
        summary="Local 2.",
        sources=[src_l1],
        body="Local 2 body.",
        as_of="2026-12-13",
        revises=[id_s2],
        synced_root=synced,
        auto_commit=False,
    )
    (synced / "v3" / "items" / f"{id_s2}.md").unlink()
    show_source(
        synced, local, id_l2, repo_root=code, receipt_log=receipt_log2, state_dir=state
    )
    snap_res = show_source(
        synced, local, id_s2, repo_root=code, receipt_log=receipt_log2, state_dir=state
    )
    assert snap_res and snap_res[0].verified
    res_orphan = publish(
        PublishRequest(
            pool=Pool.LOCAL,
            pool_root=local,
            state_dir=state,
            synced_root=synced,
            receipt_log=receipt_log2,
            ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
            auto_commit=False,
        )
    )
    assert res_orphan.status == "applied"


def test_i12_i13_i19_i45_publish_validation_guards(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src = _make_src(tmp_path / "code", "x.txt", "fact\n")

    # I12: synced_read_deps without synced_root raises ValidationError.
    with pytest.raises(ValidationError, match="synced_root is required"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=state,
                ops=(),
                synced_read_deps={f"v3/items/{S1}.md": None},
                synced_root=None,
                auto_commit=False,
            )
        )

    # I45: Non-normalized paths like v3/./items/... are rejected.
    raw_item = format_item(
        S1, "k", "Summary.", [src], "Body.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    with pytest.raises(ValidationError, match="normalized relative path"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path=f"v3/./items/{S1}.md", content=raw_item),),
                auto_commit=False,
            )
        )

    # I19: Adding a new redirect targeting a nonexistent item fails GateError.
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(FileOp(rel_path=f"v3/items/{S1}.md", content=raw_item),),
            auto_commit=False,
        )
    )
    with pytest.raises(GateError, match="targets missing item"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(
                    FileOp(rel_path=f"v3/items/{S1}.md", content=None),
                    FileOp(
                        rel_path="v3/redirects.tsv",
                        content=format_redirects(
                            [RedirectEntry(old_id=S1, new_ids=(S9,), date="2026-12-13")]
                        ).encode("utf-8"),
                    ),
                ),
                auto_commit=False,
            )
        )

    # Valid redirect S1 -> S2 succeeds, then I13 blocks deleting/rewriting it!
    raw_s2 = format_item(
        S2, "k2", "S2.", [src], "Body 2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{S1}.md", content=None),
                FileOp(rel_path=f"v3/items/{S2}.md", content=raw_s2),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-13")]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    with pytest.raises(GateError, match="append-only"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path="v3/redirects.tsv", content=b""),),
                auto_commit=False,
            )
        )
    # Historical redirect target S2 can still be retired later without violating I19.
    res_retire = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(FileOp(rel_path=f"v3/items/{S2}.md", content=None),),
            auto_commit=False,
        )
    )
    assert res_retire.status == "applied"
