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
    format_item,
    load_routing,
)
from agentkit.memory._store import item_rel_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import make_src, put
from tests.memory.test_v3_compactor_conflict_lifecycle import (
    _add_card,
    _apply,
    _flush,
    _verify,
)
from tests.memory.test_v3_compactor_conflict_lifecycle import (
    _setup_pools as _setup_base_pools,
)


def _setup_pools(tmp_path: Path) -> tuple[Path, Path, Path, HostConfig]:
    synced, local, code, cfg = _setup_base_pools(tmp_path, with_local=True)
    assert local is not None
    return synced, local, code, cfg


def _flush_local(
    synced: Path,
    local: Path,
    code: Path,
    cfg: HostConfig,
    runner: Callable[[OrganizerRequest], OrganizerResult],
) -> None:
    _flush(synced, local, code, cfg, runner, pool=Pool.LOCAL)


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


def test_local_update_tracks_redirected_synced_partner_cas(tmp_path: Path) -> None:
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
    errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            src_v2 = make_src(code, "s_new_v2.txt", "Concurrent synced edit\n")
            put(
                Pool.SYNCED,
                synced,
                state,
                FileOp(
                    rel_path=item_rel_path(s_new),
                    content=format_item(
                        s_new,
                        "k",
                        "Card s_new v2",
                        (src_v2,),
                        "Concurrent synced body.",
                        as_of="2026-12-25",
                    ).encode(),
                ),
            )
            _verify(mcp, [l_1, s_old])
            bad = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": l_1,
                            "summary": "Local edited",
                            "body": "Local edited body.",
                        },
                        {"op": "file", "id": l_1, "channels": ["global"]},
                    ]
                },
            )
            assert bad.is_error
            errors.append(bad.text)
            _apply(mcp, [{"op": "file", "id": l_1, "channels": ["global"]}])
        return OrganizerResult(reply="Filed local after synced CAS rejection.")

    _flush_local(synced, local, code, cfg, runner)
    assert "CAS" in errors[0] or "mismatch" in errors[0].lower()
