"""Tests for local compactor read_item and verify_source on redirected synced partners."""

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
    init_v3_pool,
    load_routing,
)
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


def _setup_pools(tmp_path: Path) -> tuple[Path, Path, Path, HostConfig]:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    code = tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-01")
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


def _flush_local(
    synced: Path,
    local: Path,
    code: Path,
    cfg: HostConfig,
    runner: Callable[[OrganizerRequest], OrganizerResult],
) -> None:
    out = compact(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        mode="flush",
        runner_override={"fake": runner},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"


def test_local_read_item_and_verify_source_follow_redirected_synced_partner(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path)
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

    _flush_local(synced, local, code, cfg, runner)
    assert read_payloads[0]["redirected_to"] == [s_new]
    assert read_payloads[0]["partner_snapshot"]["id"] == s_old
    assert f"[redirected to {s_new}]" in verify_texts[0]
    assert f"- {s_new} (" in verify_texts[0]

    rt = load_routing(synced, local, state_dir=state)
    assert [(c.id_a, c.id_b, c.status) for c in rt.conflicts] == [(l_1, s_new, "open")]


def test_local_verify_source_follows_all_live_split_redirect(tmp_path: Path) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path)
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

    _flush_local(synced, local, code, cfg, runner)
    assert f"[redirected to {s_n1}, {s_n2}]" in verify_texts[0]
    assert verify_texts[0].count(f"- {s_n1} (") == 1
    assert verify_texts[0].count(f"- {s_n2} (") == 1
    rt = load_routing(synced, local, state_dir=state)
    assert {(c.id_a, c.id_b) for c in rt.conflicts} == {(l_1, s_n1), (l_1, s_n2)}


def test_local_read_item_redirected_synced_without_conflict_and_partial_split_fallback(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path)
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

    _flush_local(synced, local, code, cfg, runner)
    assert non_conflict_read[0] == {
        "id": s_other_old,
        "pool": "synced",
        "state": "redirected",
        "read_only": True,
        "redirected_to": [s_other_new],
    }
    assert "[redirected to" not in partial_verify[0]
    assert f"- {s_old} (" in partial_verify[0]


def test_local_merge_then_dismiss_migrated_redirected_synced_conflict(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    s_old = _add_card(synced, Pool.SYNCED, state, code, "s_old")
    s_new = _add_card(synced, Pool.SYNCED, state, code, "s_new")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_old,), synced_root=synced
    )
    l_2 = _add_card(local, Pool.LOCAL, state, code, "l2")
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

    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [l_1, s_old])
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "merge",
                            "source_ids": [l_1],
                            "target_id": l_2,
                            "summary": "Merged local",
                            "body": "Merged local body.",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": l_2,
                            "id_b": s_old,
                            "action": "dismiss",
                        },
                        {"op": "file", "id": l_2, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
            replies.append(json.loads(res.text))
        return OrganizerResult(reply="Merged local and dismissed redirected conflict.")

    _flush_local(synced, local, code, cfg, runner)
    assert replies[0]["conflicts_resolved"] == 1
    assert load_routing(synced, local, state_dir=state).conflicts == ()
