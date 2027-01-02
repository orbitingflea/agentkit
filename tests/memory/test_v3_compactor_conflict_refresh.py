"""Tests for conflict refresh on record/update and redirected synced conflict partners."""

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
    c_path = local / "v3" / "conflicts.json"
    recs = json.loads(c_path.read_text(encoding="utf-8"))
    recs[0]["noted_at"] = "2026-12-10T00:00:00Z"
    recs[0]["recheck_after"] = "2027-01-10T00:00:00Z"
    put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path="v3/conflicts.json", content=json.dumps(recs).encode()),
    )
    src_v2 = make_src(code, "s1_v2.txt", "Updated synced fact\n")
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=item_rel_path(s_1),
            content=format_item(
                s_1,
                "k",
                "Card s1 v2",
                (src_v2,),
                "Synced body v2.",
                as_of="2026-12-25",
            ).encode(),
        ),
    )

    prompts: list[str] = []
    h7_errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        with CompactorMcpClient(req.mcp_server) as mcp:
            bad = mcp.call(
                "apply_operations",
                {"operations": [{"op": "record_conflict", "id_a": l_1, "id_b": s_1}]},
            )
            assert bad.is_error
            h7_errors.append(bad.text)
            _verify(mcp, [l_1, s_1])
            _apply(
                mcp,
                [
                    {"op": "record_conflict", "id_a": l_1, "id_b": s_1},
                    {"op": "file", "id": l_1, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Refreshed partner_changed conflict.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert "H7 conflict gate blocked" in h7_errors[0]
    partner_line = next(
        line for line in prompts[0].splitlines() if "partner_changed" in line
    )
    assert "update local and dismiss" in partner_line
    assert "record_conflict" in partner_line
    assert "keep_b" not in partner_line

    rt = load_routing(synced, local, state_dir=state)
    assert len(rt.conflicts) == 1
    refreshed = rt.conflicts[0]
    assert refreshed.status == "open"
    assert refreshed.noted_at == "2026-12-10T00:00:00Z"
    assert refreshed.recheck_after == "2027-01-10T00:00:00Z"
    assert refreshed.rev_b == sha256_bytes((synced / item_rel_path(s_1)).read_bytes())
    assert refreshed.partner_snapshot is not None
    assert refreshed.partner_snapshot.summary == "Card s1 v2"


def test_update_item_refreshes_open_conflict_rev_and_tracks_reverted_edit(
    tmp_path: Path,
) -> None:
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
                    {
                        "op": "update_item",
                        "id": id_b,
                        "summary": "Temporary b",
                        "body": "Temporary body.",
                    },
                    {
                        "op": "update_item",
                        "id": id_b,
                        "summary": "Card b",
                        "body": "Body for b.",
                    },
                    {"op": "file", "id": id_a, "channels": ["global"]},
                    {"op": "file", "id": id_b, "channels": ["global"]},
                ],
            )
        return OrganizerResult(reply="Updated cards in open conflict.")

    _flush(synced, None, code, cfg, runner)
    recs = parse_conflicts_json(
        (synced / "v3" / "conflicts.json").read_text(encoding="utf-8"),
        pool=Pool.SYNCED,
    )
    assert len(recs) == 1
    assert recs[0].rev_a == sha256_bytes((synced / item_rel_path(id_a)).read_bytes())
    assert recs[0].rev_b == sha256_bytes((synced / item_rel_path(id_b)).read_bytes())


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
                    {
                        "op": "resolve_conflict",
                        "id_a": l_1,
                        "id_b": s_old,
                        "action": "dismiss",
                    },
                    {"op": "file", "id": l_1, "channels": ["global"]},
                ],
            )
        return OrganizerResult(
            reply="Verified redirected synced partner and dismissed."
        )

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert read_payloads[0]["partner_snapshot"]["summary"] == "Card s_old"
    assert read_payloads[0]["redirected_to"] == [s_new]
    assert f"redirected to {s_new}" in verify_texts[0]
    assert f"- {s_new} (" in verify_texts[0]
    assert load_routing(synced, local, state_dir=state).conflicts == ()


def test_local_non_conflict_redirect_partial_split_and_update_cas(
    tmp_path: Path,
) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_other_old = _add_card(synced, Pool.SYNCED, state, code, "other_old")
    s_other_new = _add_card(synced, Pool.SYNCED, state, code, "other_new")
    s_partial = _add_card(synced, Pool.SYNCED, state, code, "partial_old")
    s_live = _add_card(synced, Pool.SYNCED, state, code, "partial_live")
    s_dead = _add_card(synced, Pool.SYNCED, state, code, "partial_dead")
    s_cas_old = _add_card(synced, Pool.SYNCED, state, code, "cas_old")
    s_cas_new = _add_card(synced, Pool.SYNCED, state, code, "cas_new")
    l_1 = _add_card(
        local, Pool.LOCAL, state, code, "l1", revises=(s_partial,), synced_root=synced
    )
    l_2 = _add_card(
        local, Pool.LOCAL, state, code, "l2", revises=(s_cas_old,), synced_root=synced
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_other_old), content=None),
        FileOp(rel_path=item_rel_path(s_partial), content=None),
        FileOp(rel_path=item_rel_path(s_cas_old), content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=(
                f"{s_other_old}\t{s_other_new}\t2026-12-20\n"
                f"{s_partial}\t{s_live},{s_dead}\t2026-12-20\n"
                f"{s_cas_old}\t{s_cas_new}\t2026-12-20\n"
            ).encode(),
        ),
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=item_rel_path(s_dead), content=None),
    )

    non_conflict_read: list[dict[str, Any]] = []
    partial_verify: list[str] = []
    cas_errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            read_other = mcp.call("read_item", {"id": s_other_old})
            assert not read_other.is_error, read_other.text
            non_conflict_read.append(json.loads(read_other.text))
            partial_verify.append(_verify(mcp, [s_partial]))

            src_v2 = make_src(code, "cas_v2.txt", "Concurrent synced edit\n")
            put(
                Pool.SYNCED,
                synced,
                state,
                FileOp(
                    rel_path=item_rel_path(s_cas_new),
                    content=format_item(
                        s_cas_new,
                        "k",
                        "Card cas_new v2",
                        (src_v2,),
                        "Concurrent synced body.",
                        as_of="2026-12-25",
                    ).encode(),
                ),
            )
            _verify(mcp, [l_2, s_cas_old])
            bad = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": l_2,
                            "summary": "Local edited",
                            "body": "Local edited body.",
                        },
                        {"op": "file", "id": l_2, "channels": ["global"]},
                    ]
                },
            )
            assert bad.is_error
            cas_errors.append(bad.text)
            _apply(
                mcp,
                [
                    {"op": "file", "id": l_1, "channels": ["global"]},
                    {"op": "file", "id": l_2, "channels": ["global"]},
                ],
            )
        return OrganizerResult(
            reply="Checked non-conflict redirect, split fallback, CAS."
        )

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert non_conflict_read[0]["state"] == "redirected"
    assert non_conflict_read[0]["redirected_to"] == [s_other_new]
    assert "redirected to" not in partial_verify[0]
    assert f"- {s_partial} (" in partial_verify[0]
    assert "CAS" in cas_errors[0] or "mismatch" in cas_errors[0].lower()


def test_verify_source_caps_large_synced_redirect_expansion(tmp_path: Path) -> None:
    synced, local, code, cfg = _setup_pools(tmp_path, with_local=True)
    assert local is not None
    state = cfg.paths.state_dir
    s_old = _add_card(synced, Pool.SYNCED, state, code, "s_old")
    targets = [_add_card(synced, Pool.SYNCED, state, code, f"t{i}") for i in range(32)]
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
            content=f"{s_old}\t{','.join(targets)}\t2026-12-20\n".encode(),
        ),
    )
    outputs: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            outputs.append(_verify(mcp, [s_old]))
            _apply(mcp, [{"op": "file", "id": l_1, "channels": ["global"]}])
        return OrganizerResult(reply="Checked redirect expansion cap.")

    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)
    assert "expanded past 30 IDs" in outputs[0]
    assert targets[29] in outputs[0]
    assert f"verify directly: {targets[30]}, {targets[31]}" in outputs[0]
