"""Regression tests for Slice 2 publish, conflict gate, redirect, and git review fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    GateError,
    Pool,
    RedirectEntry,
    ValidationError,
    format_channel,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    load_item,
    resolve_source,
    show_source,
)
from agentkit.memory._source import append_receipt
from tests.memory._support import append_nocommit, make_src, put

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S9 = "s-03k9ma10009"
L1 = "l-03k9ma10001"
TS = "2026-12-13T20:15:00Z"


def test_i01_delta_lint_allows_untouched_legacy_and_broken_refs_but_blocks_new(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src = make_src(tmp_path / "code", "a.txt", "verified line\n")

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
    s_new, res_s = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="new",
        summary="New anchored item.",
        sources=[src],
        body="Anchored body.",
        as_of="2026-12-13",
    )
    assert res_s.status == "applied"

    # New write with legacy source is still rejected when allow_legacy_sources=False.
    with pytest.raises(GateError, match="legacy source forbidden"):
        append_nocommit(
            synced,
            Pool.SYNCED,
            state_dir=state,
            keywords="bad",
            summary="Legacy write.",
            sources=["legacy:forbidden#1"],
            body="Bad legacy.",
            as_of="2026-12-13",
        )

    # Unrelated append to local succeeds despite untouched broken cross-pool H3 ref.
    _, res_l = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="ok",
        summary="Clean local item.",
        sources=[src],
        body=f"Valid ref to {s_new}.",
        as_of="2026-12-13",
        synced_root=synced,
    )
    assert res_l.status == "applied"

    # Deleting an item still referenced by an untouched channel file is blocked by H4.
    s_citer, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="citer",
        summary="Cites s_new.",
        sources=[src],
        body=f"Depends on {s_new}.",
        as_of="2026-12-13",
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
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s_new}.md", content=None),
        )
    # Deleting s_new while updating its channel membership succeeds even when s_citer cites it in prose.
    res_del = put(
        Pool.SYNCED,
        synced,
        state,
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
    src_s1 = make_src(code, "s1.txt", "Synced original evidence\n")
    src_s2 = make_src(code, "s2.txt", "Synced replacement evidence\n")
    src_l1 = make_src(code, "l1.txt", "Local override evidence\n")

    id_s1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s1",
        summary="Synced 1.",
        sources=[src_s1],
        body="Synced 1 body.",
        as_of="2026-12-13",
    )
    id_l1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l1",
        summary="Local 1.",
        sources=[src_l1],
        body="Local 1 body.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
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
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp(
                rel_path="v3/conflicts.json",
                content=(json.dumps(tampered, indent=2) + "\n").encode("utf-8"),
            ),
            synced_root=synced,
        )

    # I03 (redirected): redirect id_s1 -> id_s2; receipt for id_s2 + id_l1 unblocks resolution!
    id_s2, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s2",
        summary="Synced 2.",
        sources=[src_s2],
        body="Synced 2 body.",
        as_of="2026-12-13",
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{id_s1}.md", content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=format_redirects(
                [RedirectEntry(old_id=id_s1, new_ids=(id_s2,), date="2026-12-13")]
            ).encode("utf-8"),
        ),
    )
    show_source(
        synced, local, id_l1, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    show_source(
        synced, local, id_s2, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    res_redir = put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
        synced_root=synced,
        receipt_log=receipt_log,
    )
    assert res_redir.status == "applied"

    # I03 (orphaned): delete synced partner without redirect; show_source verifies partner_snapshot!
    receipt_log2 = tmp_path / "receipts2.jsonl"
    id_l2, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l2",
        summary="Local 2.",
        sources=[src_l1],
        body="Local 2 body.",
        as_of="2026-12-13",
        revises=[id_s2],
        synced_root=synced,
    )
    (synced / "v3" / "items" / f"{id_s2}.md").unlink()
    show_source(
        synced, local, id_l2, repo_root=code, receipt_log=receipt_log2, state_dir=state
    )
    snap_res = show_source(
        synced, local, id_s2, repo_root=code, receipt_log=receipt_log2, state_dir=state
    )
    assert snap_res and snap_res[0].verified
    res_orphan = put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
        synced_root=synced,
        receipt_log=receipt_log2,
    )
    assert res_orphan.status == "applied"


def test_i12_i13_i19_i45_publish_validation_guards(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src = make_src(tmp_path / "code", "x.txt", "fact\n")

    # I12: synced_read_deps without synced_root raises ValidationError.
    with pytest.raises(ValidationError, match="synced_root is required"):
        put(
            Pool.LOCAL,
            local,
            state,
            synced_read_deps={f"v3/items/{S1}.md": None},
            synced_root=None,
        )

    # I45: Non-normalized paths like v3/./items/... are rejected.
    raw_item = format_item(
        S1, "k", "Summary.", [src], "Body.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    with pytest.raises(ValidationError, match="normalized relative path"):
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/./items/{S1}.md", content=raw_item),
        )

    # I19: Adding a new redirect targeting a nonexistent item fails GateError.
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{S1}.md", content=raw_item),
    )
    with pytest.raises(GateError, match="targets missing item"):
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{S1}.md", content=None),
            FileOp(
                rel_path="v3/redirects.tsv",
                content=format_redirects(
                    [RedirectEntry(old_id=S1, new_ids=(S9,), date="2026-12-13")]
                ).encode("utf-8"),
            ),
        )

    # Valid redirect S1 -> S2 succeeds, then I13 blocks deleting/rewriting it!
    raw_s2 = format_item(
        S2, "k2", "S2.", [src], "Body 2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{S1}.md", content=None),
        FileOp(rel_path=f"v3/items/{S2}.md", content=raw_s2),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=format_redirects(
                [RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-13")]
            ).encode("utf-8"),
        ),
    )
    with pytest.raises(GateError, match="append-only"):
        put(
            Pool.SYNCED, synced, state, FileOp(rel_path="v3/redirects.tsv", content=b"")
        )
    # Historical redirect target S2 can still be retired later without violating I19.
    res_retire = put(
        Pool.SYNCED, synced, state, FileOp(rel_path=f"v3/items/{S2}.md", content=None)
    )
    assert res_retire.status == "applied"


def test_select_blocking_lint_issues_skips_before_lint_when_after_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.memory import _publish_gates

    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    src = make_src(tmp_path / "code", "clean.txt", "verified line\n")

    seen_snapshots: list[dict[str, bytes]] = []
    real_lint = _publish_gates.lint_virtual_pool

    def _spy_lint(
        pool, files, *, allow_legacy_sources=True, legacy_forbidden_rels=None
    ):
        seen_snapshots.append(dict(files))
        return real_lint(
            pool,
            files,
            allow_legacy_sources=allow_legacy_sources,
            legacy_forbidden_rels=legacy_forbidden_rels,
        )

    monkeypatch.setattr(_publish_gates, "lint_virtual_pool", _spy_lint)

    # Clean pool append: after-pool lint is empty, so before-pool lint is skipped.
    s_new, res = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="clean",
        summary="Clean item.",
        sources=[src],
        body="Clean body.",
        as_of="2026-12-13",
    )
    assert res.status == "applied"
    assert len(seen_snapshots) == 1
    assert f"v3/items/{s_new}.md" in seen_snapshots[0]

    # Repairing a pre-existing issue so after-pool is clean also skips before-pool lint.
    broken_path = synced / "v3" / "items" / f"{S1}.md"
    broken_path.write_text(
        format_item(
            S1,
            "broken",
            "Broken link.",
            [src],
            "Old [link](./other.md).",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    seen_snapshots.clear()
    fixed_bytes = format_item(
        S1,
        "fixed",
        "Fixed link.",
        [src],
        "No relative link.",
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")
    res_fix = put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{S1}.md", content=fixed_bytes),
    )
    assert res_fix.status == "applied"
    assert len(seen_snapshots) == 1
    assert seen_snapshots[0][f"v3/items/{S1}.md"] == fixed_bytes

    # Pre-existing untouched issue forces fallback to before-pool lint (2 calls) and excuses it.
    broken_path.write_text(
        format_item(
            S1,
            "broken",
            "Broken link.",
            [src],
            "Old [link](./other.md).",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    seen_snapshots.clear()
    s_other, res_dirty = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="other",
        summary="Another clean item.",
        sources=[src],
        body="Clean body.",
        as_of="2026-12-13",
    )
    assert res_dirty.status == "applied"
    assert len(seen_snapshots) == 2
    assert f"v3/items/{s_other}.md" in seen_snapshots[0]
    assert f"v3/items/{s_other}.md" not in seen_snapshots[1]

    # Synced H5 issue on an untouched file still blocks after falling back to before-pool lint.
    broken_path.write_text(
        format_item(
            S1,
            "leak",
            "Home path leak.",
            [src],
            "Path /home/alice/secret.txt.",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    seen_snapshots.clear()
    with pytest.raises(GateError, match="H5 forbidden machine-local home path"):
        append_nocommit(
            synced,
            Pool.SYNCED,
            state_dir=state,
            keywords="blocked",
            summary="Blocked by synced H5.",
            sources=[src],
            body="Clean body.",
            as_of="2026-12-13",
        )
    assert len(seen_snapshots) == 2


def test_select_blocking_lint_issues_untouched_legacy_hits_single_pass_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.memory import _publish_gates
    from agentkit.memory._lint import lint_virtual_pool, snapshot_pool_v3_files

    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    src = make_src(tmp_path / "code", "anchor.txt", "verified line\n")

    legacy_rel = f"v3/items/{S1}.md"
    (synced / legacy_rel).write_text(
        format_item(
            S1,
            "legacy",
            "Migrated item.",
            ["legacy:old-src#1"],
            "Untouched legacy item.",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )

    seen_calls: list[tuple[dict[str, bytes], bool, frozenset[str] | None]] = []
    real_lint = _publish_gates.lint_virtual_pool

    def _spy_lint(
        pool, files, *, allow_legacy_sources=True, legacy_forbidden_rels=None
    ):
        seen_calls.append(
            (
                dict(files),
                allow_legacy_sources,
                (
                    None
                    if legacy_forbidden_rels is None
                    else frozenset(legacy_forbidden_rels)
                ),
            )
        )
        return real_lint(
            pool,
            files,
            allow_legacy_sources=allow_legacy_sources,
            legacy_forbidden_rels=legacy_forbidden_rels,
        )

    monkeypatch.setattr(_publish_gates, "lint_virtual_pool", _spy_lint)

    # (a) Untouched legacy item does NOT trigger a second whole-pool lint pass.
    s_new, res = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="clean",
        summary="Clean anchored item.",
        sources=[src],
        body="Anchored body.",
        as_of="2026-12-13",
    )
    assert res.status == "applied"
    assert len(seen_calls) == 1
    assert seen_calls[0][1] is False
    assert seen_calls[0][2] == frozenset({f"v3/items/{s_new}.md"})

    # (b) Newly introduced legacy item is still blocked.
    seen_calls.clear()
    with pytest.raises(GateError, match="legacy source forbidden"):
        append_nocommit(
            synced,
            Pool.SYNCED,
            state_dir=state,
            keywords="bad-new",
            summary="New legacy write.",
            sources=["legacy:forbidden#1"],
            body="Bad legacy.",
            as_of="2026-12-13",
        )
    assert len(seen_calls) == 2

    # (b') Touching an existing legacy item while keeping its legacy source is still blocked.
    seen_calls.clear()
    edited_legacy = format_item(
        S1,
        "legacy",
        "Edited migrated item.",
        ["legacy:old-src#1"],
        "Edited body still keeping legacy source.",
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")
    with pytest.raises(GateError, match="legacy source forbidden"):
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=legacy_rel, content=edited_legacy),
            allow_legacy_sources=False,
        )
    assert len(seen_calls) == 2
    assert seen_calls[0][2] == frozenset({legacy_rel})

    # (c) Pre-existing non-legacy lint issues alongside untouched legacy items still subtract accurately.
    broken_rel = f"v3/items/{S2}.md"
    (synced / broken_rel).write_text(
        format_item(
            S2,
            "broken",
            "Broken link.",
            [src],
            "Old [link](./other.md).",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    seen_calls.clear()
    _, res_with_broken = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="clean2",
        summary="Clean item alongside broken + legacy.",
        sources=[src],
        body="Anchored body 2.",
        as_of="2026-12-13",
    )
    assert res_with_broken.status == "applied"
    assert len(seen_calls) == 2

    # Direct select_blocking_lint_issues still catches a newly modified legacy item even if omitted from touched_rels,
    # and preserves synced H5 blocking alongside untouched legacy items.
    snap, _ = snapshot_pool_v3_files(synced, Pool.SYNCED)
    after_unlisted = dict(snap)
    unlisted_rel = f"v3/items/{S9}.md"
    after_unlisted[unlisted_rel] = format_item(
        S9,
        "unlisted",
        "Unlisted legacy item.",
        ["legacy:sneaky#1"],
        "Body.",
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")
    unlisted_blocking = _publish_gates.select_blocking_lint_issues(
        pool=Pool.SYNCED,
        before_files=snap,
        after_files=after_unlisted,
        touched_rels=(),
        allow_legacy_sources=False,
    )
    assert [i.file for i in unlisted_blocking] == [f"synced/{unlisted_rel}"]
    assert "legacy source forbidden" in unlisted_blocking[0].message

    # Standalone lint_virtual_pool(allow_legacy_sources=False) still flags all legacy items by default.
    _, full_issues = lint_virtual_pool(Pool.SYNCED, snap, allow_legacy_sources=False)
    assert any(
        issue.file == f"synced/{legacy_rel}"
        and "legacy source forbidden" in issue.message
        for issue in full_issues
    )
    _, scoped_issues = lint_virtual_pool(
        Pool.SYNCED,
        snap,
        allow_legacy_sources=False,
        legacy_forbidden_rels=frozenset({f"v3/items/{s_new}.md"}),
    )
    assert not any(
        issue.file == f"synced/{legacy_rel}"
        and "legacy source forbidden" in issue.message
        for issue in scoped_issues
    )
