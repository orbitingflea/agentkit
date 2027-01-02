"""Tests for compactor conflict refresh, migration across merges/splits, and redirected synced partners."""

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
    assert "synced partner updated" in prompts[0]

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


def test_merge_local_card_migrates_cross_pool_conflict(tmp_path: Path) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_1 = _add_card(synced, Pool.SYNCED, state, code, "s1")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_1,), synced_root=synced
    )
    l_2 = _add_card(local, Pool.LOCAL, state, code, "l2")

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [l_1, s_1])
            _apply(
                mcp,
                [
                    {
                        "op": "merge",
                        "source_ids": [l_1],
                        "target_id": l_2,
                        "summary": "Merged local",
                        "body": "Merged local body.",
                    },
                    {"op": "file", "id": l_2, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Merged local card.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    recs = _raw_conflicts(local, Pool.LOCAL)
    assert [(r.id_a, r.id_b) for r in recs] == [(l_2, s_1)]
    assert recs[0].rev_a == sha256_bytes((local / item_rel_path(l_2)).read_bytes())
    assert recs[0].partner_snapshot is not None
    assert recs[0].partner_snapshot.id == s_1


def test_merge_then_resolve_conflict_in_same_batch_does_not_recreate_conflict(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c")

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b])
            _apply(
                mcp,
                [
                    {
                        "op": "merge",
                        "source_ids": [id_a],
                        "target_id": id_c,
                        "summary": "Merged A into C",
                        "body": "Merged A into C body.",
                    },
                    {
                        "op": "resolve_conflict",
                        "id_a": id_a,
                        "id_b": id_b,
                        "action": "dismiss",
                    },
                    {"op": "file", "id": id_b, "channels": ["global"]},
                    {"op": "file", "id": id_c, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Merged and dismissed conflict.")

    _flush(synced, None, code, cfg, runner)
    assert _raw_conflicts(synced, Pool.SYNCED) == ()


def test_local_read_item_and_verify_source_follow_redirected_synced_partner(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_old = _add_card(synced, Pool.SYNCED, state, code, "s_old")
    s_new = _add_card(synced, Pool.SYNCED, state, code, "s_new")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_old,), synced_root=synced
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_old), content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=f"{s_old}\t{s_new}\t2026-12-20\n".encode(),
        ),
    )

    read_payloads: list[dict[str, Any]] = []
    verify_texts: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            read_res = mcp.call("read_item", {"id": s_old})
            assert not read_res.is_error, read_res.text
            read_payloads.append(json.loads(read_res.text))

            verify_texts.append(_verify(mcp, [l_1, s_old]))
            _apply(
                mcp,
                [
                    {"op": "file", "id": l_1, "channels": ["global"]},
                    {
                        "op": "resolve_conflict",
                        "id_a": l_1,
                        "id_b": s_old,
                        "action": "dismiss",
                    },
                    {"op": "record_conflict", "id_a": l_1, "id_b": s_new},
                ],
            )
        return OrganizerResult(reply="Retargeted conflict through synced redirect.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert read_payloads[0]["redirected_to"] == [s_new]
    assert read_payloads[0]["partner_snapshot"]["id"] == s_old
    assert f"[redirected to {s_new}]" in verify_texts[0]
    assert f"- {s_new} (" in verify_texts[0]

    rt = load_routing(synced, local, state_dir=state)
    assert [(c.id_a, c.id_b, c.status) for c in rt.conflicts] == [(l_1, s_new, "open")]


def test_local_verify_source_follows_all_live_split_redirect(tmp_path: Path) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_old = _add_card(synced, Pool.SYNCED, state, code, "s_old")
    s_n1 = _add_card(synced, Pool.SYNCED, state, code, "s_n1")
    s_n2 = _add_card(synced, Pool.SYNCED, state, code, "s_n2")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_old,), synced_root=synced
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_old), content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=f"{s_old}\t{s_n1},{s_n2}\t2026-12-20\n".encode(),
        ),
    )

    verify_texts: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            verify_texts.append(_verify(mcp, [l_1, s_old, s_n1]))
            _apply(
                mcp,
                [
                    {"op": "file", "id": l_1, "channels": ["global"]},
                    {
                        "op": "resolve_conflict",
                        "id_a": l_1,
                        "id_b": s_old,
                        "action": "dismiss",
                    },
                    {"op": "record_conflict", "id_a": l_1, "id_b": s_n1},
                    {"op": "record_conflict", "id_a": l_1, "id_b": s_n2},
                ],
            )
        return OrganizerResult(reply="Retargeted split synced conflict.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert f"[redirected to {s_n1}, {s_n2}]" in verify_texts[0]
    assert verify_texts[0].count(f"- {s_n1} (") == 1
    assert verify_texts[0].count(f"- {s_n2} (") == 1
    rt = load_routing(synced, local, state_dir=state)
    assert {(c.id_a, c.id_b) for c in rt.conflicts} == {(l_1, s_n1), (l_1, s_n2)}


def test_local_read_item_redirected_synced_without_conflict_and_partial_split_fallback(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_old = _add_card(synced, Pool.SYNCED, state, code, "s_old")
    s_n1 = _add_card(synced, Pool.SYNCED, state, code, "s_n1")
    s_n2 = _add_card(synced, Pool.SYNCED, state, code, "s_n2")
    s_other_old = _add_card(synced, Pool.SYNCED, state, code, "s_oo")
    s_other_new = _add_card(synced, Pool.SYNCED, state, code, "s_on")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_old,), synced_root=synced
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_old), content=None),
        FileOp(rel_path=item_rel_path(s_other_old), content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=(
                f"{s_old}\t{s_n1},{s_n2}\t2026-12-20\n"
                f"{s_other_old}\t{s_other_new}\t2026-12-20\n"
            ).encode(),
        ),
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_n2), content=None),
    )

    non_conflict_read: list[dict[str, Any]] = []
    partial_verify: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            other_res = mcp.call("read_item", {"id": s_other_old})
            assert not other_res.is_error, other_res.text
            non_conflict_read.append(json.loads(other_res.text))

            partial_verify.append(_verify(mcp, [l_1, s_old]))
            _apply(
                mcp,
                [
                    {"op": "file", "id": l_1, "channels": ["global"]},
                    {
                        "op": "resolve_conflict",
                        "id_a": l_1,
                        "id_b": s_old,
                        "action": "dismiss",
                    },
                ],
            )
        return OrganizerResult(reply="Verified partial split fallback.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert non_conflict_read[0] == {
        "id": s_other_old,
        "pool": "synced",
        "state": "redirected",
        "read_only": True,
        "redirected_to": [s_other_new],
    }
    assert "[redirected to" not in partial_verify[0]
    assert f"- {s_old} (" in partial_verify[0]
