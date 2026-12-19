"""Regression tests for Slice 2 follow-up issues #230-#242 (excluding Slice 5 #243)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictError,
    FileOp,
    GateError,
    Pool,
    PublishRequest,
    RedirectEntry,
    ValidationError,
    append_item,
    drain_all,
    format_channel,
    format_item,
    format_redirects,
    init_v3_pool,
    load_item,
    mint_repo_source,
    publish,
    show_source,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._ops import _plan_routing_repairs_with_deps
from agentkit.memory._source import load_receipts

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S9 = "s-03k9ma10009"
L1 = "l-03k9ma10001"
TS = "2026-12-13T20:15:00Z"


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout


def _make_src(repo: Path, rel: str, text: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return mint_repo_source(rel, 1, len(text.splitlines()), text)


def test_230_234_publish_bare_dirs_and_init_bad_version(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)

    # #230: Reject bare v3/items and v3/channels targets in publish.
    for bad in ("v3/items", "v3/channels"):
        with pytest.raises(ValidationError, match="cannot target directory"):
            publish(
                PublishRequest(
                    pool=Pool.SYNCED,
                    pool_root=synced,
                    state_dir=state,
                    ops=(FileOp(rel_path=bad, content=b"x"),),
                    auto_commit=False,
                )
            )

    # #234: Fail init on existing pool with invalid/unsupported store version.
    (synced / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="unsupported store version"):
        init_v3_pool(synced, Pool.SYNCED)
    assert cli_main(["init", "--synced", str(synced)]) == 2


def test_231_239_show_source_missing_only_fallback_and_multi_rev_snapshots(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    code = tmp_path / "code"
    receipt_log = tmp_path / "receipts.jsonl"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src_v1 = _make_src(code, "v1.txt", "Evidence v1\n")
    src_v2 = _make_src(code, "v2.txt", "Evidence v2\n")
    src_l = _make_src(code, "l.txt", "Local evidence\n")

    id_s, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s",
        summary="V1.",
        sources=[src_v1],
        body="Body v1.",
        as_of="2026-12-10",
        auto_commit=False,
    )
    rev1 = load_item(
        synced / "v3" / "items" / f"{id_s}.md", pool=Pool.SYNCED
    ).revision.sha256
    append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l1",
        summary="L1.",
        sources=[src_l],
        body="L1 body.",
        as_of="2026-12-11",
        revises=[id_s],
        synced_root=synced,
        auto_commit=False,
    )
    # Mutate id_s to v2 and create second local conflict capturing rev2 partner_snapshot.
    (synced / "v3" / "items" / f"{id_s}.md").write_text(
        format_item(
            id_s, "s", "V2.", [src_v2], "Body v2.", as_of="2026-12-12", recorded_at=TS
        ),
        encoding="utf-8",
    )
    rev2 = load_item(
        synced / "v3" / "items" / f"{id_s}.md", pool=Pool.SYNCED
    ).revision.sha256
    assert rev1 != rev2
    append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l2",
        summary="L2.",
        sources=[src_l],
        body="L2 body.",
        as_of="2026-12-12",
        revises=[id_s],
        synced_root=synced,
        auto_commit=False,
    )

    # #231: Corrupt live item MUST raise ValidationError, NOT silently fall back to snapshot!
    (synced / "v3" / "items" / f"{id_s}.md").write_text(
        "corrupt item\n", encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        show_source(
            synced,
            local,
            id_s,
            repo_root=code,
            receipt_log=receipt_log,
            state_dir=state,
        )

    # #239: When id_s is actually missing, show_source resolves BOTH rev1 & rev2 snapshots!
    (synced / "v3" / "items" / f"{id_s}.md").unlink()
    res = show_source(
        synced, local, id_s, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    assert len(res) == 2 and all(r.verified for r in res)
    revs_issued = {r.item_rev for r in load_receipts(receipt_log)}
    assert revs_issued == {rev1, rev2}


def test_232_240_241_242_redirects_h5_blocking_and_split_conflict_gate(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    code = tmp_path / "code"
    receipt_log = tmp_path / "receipts.jsonl"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src1 = _make_src(code, "1.txt", "Fact 1\n")
    src2 = _make_src(code, "2.txt", "Fact 2\n")
    src3 = _make_src(code, "3.txt", "Fact 3\n")
    src_l = _make_src(code, "l.txt", "Local fact\n")

    # #240: Pre-existing H5 forbidden home path in synced remains blocking on unrelated publish!
    (synced / "v3" / "items" / f"{S9}.md").write_text(
        format_item(
            S9,
            "bad",
            "Bad.",
            [src1],
            "Leaks /home/alice/secret",
            as_of="2026-12-10",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    with pytest.raises(GateError, match="H5 forbidden"):
        append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords="clean",
            summary="Clean.",
            sources=[src1],
            body="Clean body.",
            as_of="2026-12-13",
            auto_commit=False,
        )
    (synced / "v3" / "items" / f"{S9}.md").unlink()

    # #241: Corrupt untouched redirects.tsv does not block unrelated publish, and can be replaced!
    (synced / "v3" / "redirects.tsv").write_bytes(b"\xff\xfe corrupt\n")
    id_s1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s1",
        summary="S1.",
        sources=[src1],
        body="S1 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(FileOp(rel_path="v3/redirects.tsv", content=b""),),
            auto_commit=False,
        )
    )

    # #232: Strict prefix append-only order rejects reordering existing redirects.tsv rows!
    id_s2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s2",
        summary="S2.",
        sources=[src2],
        body="S2 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_s3, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s3",
        summary="S3.",
        sources=[src3],
        body="S3 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    r1 = RedirectEntry(old_id=S1, new_ids=(id_s2,), date="2026-12-13")
    r2 = RedirectEntry(old_id=S2, new_ids=(id_s3,), date="2026-12-13")
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects([r1, r2]).encode("utf-8"),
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
                ops=(
                    FileOp(
                        rel_path="v3/redirects.tsv",
                        content=format_redirects([r2, r1]).encode("utf-8"),
                    ),
                ),
                auto_commit=False,
            )
        )

    # #242: Split redirect id_s1 -> (id_s2, id_s3) requires receipts for BOTH targets & attributes target IDs!
    id_l1, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l1",
        summary="L1.",
        sources=[src_l],
        body="L1 body.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
        auto_commit=False,
    )
    r_split = RedirectEntry(old_id=id_s1, new_ids=(id_s2, id_s3), date="2026-12-13")
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{id_s1}.md", content=None),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects([r1, r2, r_split]).encode("utf-8"),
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
    # Missing receipt for id_s3 MUST block!
    with pytest.raises(GateError, match=id_s3):
        publish(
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
    # Adding receipt for id_s3 succeeds and attributes trailers to (id_l1, id_s2) and (id_l1, id_s3)!
    show_source(
        synced, local, id_s3, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    res_ok = publish(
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
    assert res_ok.status == "applied"


def test_233_235_238_repair_deps_reverted_resolution_trailer_and_drain_warnings(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    code = tmp_path / "code"
    receipt_log = tmp_path / "receipts.jsonl"
    synced.mkdir()
    _git(synced, "init", "-q")
    _git(synced, "config", "user.name", "Tester")
    _git(synced, "config", "user.email", "tester@example.com")
    init_v3_pool(synced, Pool.SYNCED)
    _git(synced, "add", "v3")
    _git(synced, "commit", "-qm", "init")

    src1 = _make_src(code, "a.txt", "Alpha\n")
    src2 = _make_src(code, "b.txt", "Beta\n")

    # #233: repair_routing records missing-item CAS dep (`v3/items/S9.md: None`).
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global.", "always", "2026-12-13", [S9]),
        encoding="utf-8",
    )
    updates, deps = _plan_routing_repairs_with_deps(synced, Pool.SYNCED)
    assert deps.get(f"v3/items/{S9}.md") is None
    # Concurrently creating S9.md causes CAS ConflictError instead of silently stripping it!
    (synced / "v3" / "items" / f"{S9}.md").write_text(
        format_item(
            S9, "k", "S9.", [src1], "Body.", as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConflictError, match=S9):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=tuple(FileOp(rel_path=r, content=d) for r, d in updates),
                read_deps=deps,
                auto_commit=False,
            )
        )
    (synced / "v3" / "items" / f"{S9}.md").unlink()
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global.", "always", "2026-12-13", []),
        encoding="utf-8",
    )

    # #235: Re-resolving a conflict after a git revert does NOT drop the pending resolution trailer!
    id1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="One.",
        sources=[src1],
        body="One.",
        as_of="2026-12-13",
    )
    id2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Two.",
        sources=[src2],
        body="Two.",
        as_of="2026-12-13",
        revises=[id1],
    )
    for iid in (id1, id2):
        show_source(
            synced, None, iid, repo_root=code, receipt_log=receipt_log, state_dir=state
        )
    res1 = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            receipt_log=receipt_log,
            ops=(
                FileOp(rel_path=f"v3/items/{id1}.md", content=None),
                FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            ),
        )
    )
    assert res1.git is not None and res1.git.committed
    # Revert the resolution commit in git, then re-resolve the conflict.
    _git(synced, "revert", "--no-edit", "HEAD")
    res2 = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            receipt_log=receipt_log,
            ops=(
                FileOp(rel_path=f"v3/items/{id1}.md", content=None),
                FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            ),
        )
    )
    assert res2.git is not None and res2.git.committed

    # #238: drain_all reports warnings when skipping git snapshot commit on invalid store/lint!
    (synced / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    host_toml = tmp_path / "bad_store_host.toml"
    host_toml.write_text(
        f'[host]\nid = "h1"\ntag = "a1"\n'
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "haiku"\n'
        '[extractor]\nprofile = "ext"\n',
        encoding="utf-8",
    )
    summary = drain_all(state, host_config=host_toml, spawn=False, now=100.0)
    assert summary.get("warnings")
    assert any("skipped git snapshot commit" in w for w in summary["warnings"])
