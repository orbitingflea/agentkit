"""Tests for compactor conflict refresh and migration across updates, merges, and splits."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentkit.memory import (
    FileOp,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SourcesConfig,
    format_item,
    init_v3_pool,
    load_routing,
)
from agentkit.memory._conflicts import parse_conflicts_json
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._store import item_rel_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import (
    SMALL_DRAWERS,
    append_nocommit,
    compact,
    host_config,
    make_src,
    put,
)


def _setup_pools(
    tmp_path: Path, *, with_local: bool = False
) -> tuple[Path, Path | None, Path, HostConfig]:
    synced = tmp_path / "synced"
    local = tmp_path / "local" if with_local else None
    code = tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-01")
    if local is not None:
        init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-01")
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        local=local,
        sources=SourcesConfig(repo_root=code),
        compactor={**SMALL_DRAWERS, "buffer_high": 1, "min_gap_minutes": 0.0},
    )
    return synced, local, code, cfg


def _add_card(
    pool_root: Path,
    pool: Pool,
    state: Path,
    code: Path,
    name: str,
    *,
    revises: tuple[str, ...] = (),
    synced_root: Path | None = None,
) -> str:
    src = make_src(code, f"{name}.txt", f"Source for {name}\n")
    item_id, _ = append_nocommit(
        pool_root,
        pool,
        state_dir=state,
        keywords="k",
        summary=f"Card {name}",
        sources=(src,),
        body=f"Body for {name}.",
        revises=revises,
        synced_root=synced_root,
    )
    return item_id


def _verify(mcp: CompactorMcpClient, ids: list[str]) -> str:
    res = mcp.call("verify_source", {"ids": ids})
    assert not res.is_error, res.text
    return res.text


def _apply(mcp: CompactorMcpClient, ops: list[dict[str, Any]]) -> None:
    res = mcp.call("apply_operations", {"operations": ops})
    assert not res.is_error, res.text


def _flush(
    synced: Path,
    local: Path | None,
    code: Path,
    cfg: HostConfig,
    runner: Callable[[OrganizerRequest], OrganizerResult],
    *,
    pool: Pool = Pool.SYNCED,
) -> None:
    out = compact(
        synced,
        local,
        pool=pool,
        config=cfg,
        mode="flush",
        runner_override={"fake": runner},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"


def _raw_conflicts(pool_root: Path, pool: Pool):
    raw = (pool_root / "v3" / "conflicts.json").read_text(encoding="utf-8")
    return parse_conflicts_json(raw, pool=pool)


def test_record_conflict_refreshes_partner_changed_and_enforces_h7(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_1 = _add_card(synced, Pool.SYNCED, state, code, "s1")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_1,), synced_root=synced
    )
    src_s2 = make_src(code, "s2.txt", "Synced policy v2\n")
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=item_rel_path(s_1),
            content=format_item(
                s_1,
                "policy",
                "Synced v2",
                (src_s2,),
                "Synced v2 body.",
                as_of="2026-12-26",
            ).encode(),
        ),
    )

    rt_before = load_routing(synced, local, state_dir=state)
    assert rt_before.conflicts[0].status == "partner_changed"
    old_noted_at = rt_before.conflicts[0].noted_at

    prompts: list[str] = []
    blocked_errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        with CompactorMcpClient(req.mcp_server) as mcp:
            blocked = mcp.call(
                "apply_operations",
                {"operations": [{"op": "record_conflict", "id_a": l_1, "id_b": s_1}]},
            )
            assert blocked.is_error
            blocked_errors.append(blocked.text)

            _verify(mcp, [l_1, s_1])
            _apply(
                mcp,
                [
                    {"op": "file", "id": l_1, "channels": ["global"]},
                    {"op": "record_conflict", "id_a": l_1, "id_b": s_1},
                ],
            )
        return OrganizerResult(reply="Refreshed cross-pool conflict.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert "H7 conflict gate blocked" in blocked_errors[0]
    conflict_line = next(
        ln for ln in prompts[0].splitlines() if l_1 in ln and s_1 in ln
    )
    assert "update local and dismiss" in conflict_line
    assert "keep_b" not in conflict_line

    rt_after = load_routing(synced, local, state_dir=state)
    assert len(rt_after.conflicts) == 1
    rec = rt_after.conflicts[0]
    assert rec.status == "open"
    assert rec.needs_recheck is False
    assert rec.noted_at == old_noted_at
    assert rec.partner_snapshot is not None
    assert rec.partner_snapshot.summary == "Synced v2"
    assert rec.rev_b == sha256_bytes((synced / item_rel_path(s_1)).read_bytes())


def test_update_item_refreshes_conflict_revisions_in_place(tmp_path: Path) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b])
            _apply(
                mcp,
                [
                    {
                        "op": "update_item",
                        "id": id_a,
                        "summary": "Card a clarified",
                        "body": "Clarified body for a.",
                    },
                    {"op": "file", "id": id_a, "channels": ["global"]},
                    {"op": "file", "id": id_b, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Updated card in open conflict.")

    _flush(synced, None, code, cfg, runner)
    recs = _raw_conflicts(synced, Pool.SYNCED)
    assert len(recs) == 1
    assert recs[0].rev_a == sha256_bytes((synced / item_rel_path(id_a)).read_bytes())
    assert recs[0].rev_b == sha256_bytes((synced / item_rel_path(id_b)).read_bytes())


def test_merge_migrates_third_party_conflict_and_collapses_mutual_conflict(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c", revises=(id_a,))
    id_d = _add_card(synced, Pool.SYNCED, state, code, "d")

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b, id_c, id_d])
            _apply(
                mcp,
                [
                    {
                        "op": "merge",
                        "source_ids": [id_a, id_b],
                        "target_id": id_d,
                        "summary": "Merged A+B into D",
                        "body": "Combined A, B, and D.",
                    },
                    {"op": "file", "id": id_c, "channels": ["global"]},
                    {"op": "file", "id": id_d, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Merged A and B into D.")

    _flush(synced, None, code, cfg, runner)
    recs = _raw_conflicts(synced, Pool.SYNCED)
    assert [(r.id_a, r.id_b) for r in recs] == [(id_c, id_d)]
    assert recs[0].rev_a == sha256_bytes((synced / item_rel_path(id_c)).read_bytes())
    assert recs[0].rev_b == sha256_bytes((synced / item_rel_path(id_d)).read_bytes())


def test_split_migrates_conflicts_and_delete_still_fails_lint(tmp_path: Path) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))
    delete_errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b])
            bad = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "delete_item", "id": id_a, "reason": "obsolete"}
                    ]
                },
            )
            assert bad.is_error
            delete_errors.append(bad.text)

            _apply(
                mcp,
                [
                    {
                        "op": "split_item",
                        "source_id": id_a,
                        "new_items": [
                            {
                                "keywords": "k1",
                                "summary": "Split part 1",
                                "body": "First split body.",
                                "channels": ["global"],
                            },
                            {
                                "keywords": "k2",
                                "summary": "Split part 2",
                                "body": "Second split body.",
                                "channels": ["global"],
                            },
                        ],
                    },
                    {"op": "file", "id": id_b, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Split card with open conflict.")

    _flush(synced, None, code, cfg, runner)
    assert "missing" in delete_errors[0] or "lint" in delete_errors[0].lower()

    rt = load_routing(synced, None, state_dir=state)
    redir = rt.redirects[id_a]
    assert len(redir.new_ids) == 2
    assert {(r.id_a, r.id_b) for r in rt.conflicts} == {
        (id_b, redir.new_ids[0]),
        (id_b, redir.new_ids[1]),
    }


def test_merge_local_card_migrates_cross_pool_and_prefers_live_snapshot(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_1 = _add_card(synced, Pool.SYNCED, state, code, "s1")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_1,), synced_root=synced
    )
    src_s2 = make_src(code, "s2.txt", "Synced updated v2\n")
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=item_rel_path(s_1),
            content=format_item(
                s_1,
                "k",
                "Synced v2",
                (src_s2,),
                "Synced v2 body.",
                as_of="2026-12-26",
            ).encode(),
        ),
    )
    l_2 = _add_card(
        local, Pool.LOCAL, state, code, "l2", revises=(s_1,), synced_root=synced
    )

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [l_1, l_2, s_1])
            _apply(
                mcp,
                [
                    {
                        "op": "merge",
                        "source_ids": [l_2],
                        "target_id": l_1,
                        "summary": "Merged local",
                        "body": "Merged local body.",
                    },
                    {"op": "file", "id": l_1, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Merged local cards.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    rt = load_routing(synced, local, state_dir=state)
    assert [(r.id_a, r.id_b, r.status) for r in rt.conflicts] == [(l_1, s_1, "open")]
    assert rt.conflicts[0].rev_a == sha256_bytes(
        (local / item_rel_path(l_1)).read_bytes()
    )
    assert rt.conflicts[0].rev_b == sha256_bytes(
        (synced / item_rel_path(s_1)).read_bytes()
    )
    assert rt.conflicts[0].partner_snapshot is not None
    assert rt.conflicts[0].partner_snapshot.summary == "Synced v2"


def test_merge_then_resolve_target_keep_or_remerge_and_count_resolutions(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c")
    id_d = _add_card(synced, Pool.SYNCED, state, code, "d")
    id_e = _add_card(synced, Pool.SYNCED, state, code, "e", revises=(id_d,))
    id_f = _add_card(synced, Pool.SYNCED, state, code, "f")
    id_g = _add_card(synced, Pool.SYNCED, state, code, "g")
    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b, id_c, id_d, id_e, id_f, id_g])
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "merge",
                            "source_ids": [id_a],
                            "target_id": id_c,
                            "summary": "Merged A into C",
                            "body": "Merged A into C body.",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_c,
                            "id_b": id_b,
                            "action": "keep_a",
                        },
                        {
                            "op": "merge",
                            "source_ids": [id_d],
                            "target_id": id_f,
                            "summary": "Merged D into F",
                            "body": "Merged D into F body.",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_f,
                            "id_b": id_e,
                            "action": "dismiss",
                        },
                        {
                            "op": "merge",
                            "source_ids": [id_f],
                            "target_id": id_g,
                            "summary": "Merged F into G",
                            "body": "Merged F into G body.",
                        },
                        {"op": "file", "id": id_c, "channels": ["global"]},
                        {"op": "file", "id": id_e, "channels": ["global"]},
                        {"op": "file", "id": id_g, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
            replies.append(json.loads(res.text))
        return OrganizerResult(reply="Merged and resolved target conflicts.")

    _flush(synced, None, code, cfg, runner)
    assert _raw_conflicts(synced, Pool.SYNCED) == ()
    assert not (synced / item_rel_path(id_b)).exists()
    assert replies[0]["conflicts_resolved"] == 2


def test_round3_conflict_edge_cases_h7_origin_counts_and_reverted_update(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b")
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c", revises=(id_a,))
    id_d = _add_card(synced, Pool.SYNCED, state, code, "d", revises=(id_a, id_b))
    id_e = _add_card(synced, Pool.SYNCED, state, code, "e", revises=(id_a,))
    id_f = _add_card(synced, Pool.SYNCED, state, code, "f", revises=(id_b,))
    blocked_h7: list[str] = []
    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            bad = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "record_conflict", "id_a": id_a, "id_b": id_b},
                        {
                            "op": "merge",
                            "source_ids": [id_a],
                            "target_id": id_b,
                            "summary": "Unverified merge",
                            "body": "Should be blocked by H7.",
                        },
                    ]
                },
            )
            assert bad.is_error
            blocked_h7.append(bad.text)

            _verify(mcp, [id_a, id_b, id_c, id_d, id_e, id_f])
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "record_conflict", "id_a": id_b, "id_b": id_c},
                        {
                            "op": "merge",
                            "source_ids": [id_a],
                            "target_id": id_b,
                            "summary": "Merged A into B",
                            "body": "Merged A into B body.",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_a,
                            "id_b": id_c,
                            "action": "dismiss",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_a,
                            "id_b": id_e,
                            "action": "keep_a",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_b,
                            "id_b": id_d,
                            "action": "dismiss",
                        },
                        {
                            "op": "update_item",
                            "id": id_f,
                            "summary": "Temp edit",
                            "body": "Temporary body.",
                        },
                        {
                            "op": "update_item",
                            "id": id_f,
                            "summary": "Card f",
                            "body": "Body for f.",
                        },
                        {"op": "file", "id": id_b, "channels": ["global"]},
                        {"op": "file", "id": id_c, "channels": ["global"]},
                        {"op": "file", "id": id_d, "channels": ["global"]},
                        {"op": "file", "id": id_f, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
            replies.append(json.loads(res.text))
        return OrganizerResult(reply="Verified round-3 conflict edge cases.")

    _flush(synced, None, code, cfg, runner)
    assert "H7 conflict gate blocked" in blocked_h7[0]
    assert not (synced / item_rel_path(id_e)).exists()
    assert replies[0]["conflicts_resolved"] == 4
    recs = _raw_conflicts(synced, Pool.SYNCED)
    assert {(r.id_a, r.id_b) for r in recs} == {(id_b, id_c), (id_b, id_f)}
    rec_f = next(r for r in recs if r.id_b == id_f)
    assert rec_f.rev_b == sha256_bytes((synced / item_rel_path(id_f)).read_bytes())
