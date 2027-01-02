"""Edge-case tests for compactor conflict origins, refreshes, and redirects."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from agentkit.memory import OrganizerRequest, OrganizerResult, Pool
from agentkit.memory._ids import mint_item_id
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._store import item_rel_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import compact
from tests.memory.test_v3_compactor_conflict_lifecycle import (
    _add_card,
    _flush,
    _raw_conflicts,
    _setup_pools,
    _verify,
)


def test_same_batch_h7_origin_counts_and_reverted_update(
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
        return OrganizerResult(reply="Verified conflict edge cases.")

    _flush(synced, None, code, cfg, runner)
    assert "H7 conflict gate blocked" in blocked_h7[0]
    assert not (synced / item_rel_path(id_e)).exists()
    assert replies[0]["conflicts_resolved"] == 4
    recs = _raw_conflicts(synced, Pool.SYNCED)
    assert {(r.id_a, r.id_b) for r in recs} == {(id_b, id_c), (id_b, id_f)}
    rec_f = next(r for r in recs if r.id_b == id_f)
    assert rec_f.rev_b == sha256_bytes((synced / item_rel_path(id_f)).read_bytes())


def test_same_batch_split_record_and_resolve_conflict_blocked_by_h7(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_x = _add_card(synced, Pool.SYNCED, state, code, "x")
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    now_epoch = 1_796_083_200.0
    peek_state = tmp_path / "peek_state"
    shutil.copytree(state, peek_state)
    split_first_id = mint_item_id(
        Pool.SYNCED,
        host_tag=cfg.host.tag,
        state_dir=peek_state,
        now_epoch=now_epoch,
        existing_ids={id_x, id_a},
    )
    errors: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            bad = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "split_item",
                            "source_id": id_x,
                            "new_items": [
                                {
                                    "keywords": "x1",
                                    "summary": "Split X1",
                                    "body": "Part 1.",
                                    "channels": ["global"],
                                },
                                {
                                    "keywords": "x2",
                                    "summary": "Split X2",
                                    "body": "Part 2.",
                                    "channels": ["global"],
                                },
                            ],
                        },
                        {"op": "record_conflict", "id_a": split_first_id, "id_b": id_a},
                        {
                            "op": "resolve_conflict",
                            "id_a": split_first_id,
                            "id_b": id_a,
                            "action": "keep_a",
                        },
                    ]
                },
            )
            assert bad.is_error
            errors.append(bad.text)
            ok = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": id_x, "channels": ["global"]},
                        {"op": "file", "id": id_a, "channels": ["global"]},
                    ]
                },
            )
            assert not ok.is_error, ok.text
        return OrganizerResult(reply="Filed cards after H7 blocked split conflict.")

    out = compact(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        mode="flush",
        runner_override={"fake": runner},
        enforce_min_gap=False,
        repo_root=code,
        now_fn=lambda: now_epoch,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"
    assert "H7 resolved_pairs item" in errors[0]
    assert (synced / item_rel_path(id_a)).exists()


def test_refreshing_migrated_conflict_keeps_single_origin_and_count(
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
    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b, id_c, id_d, id_e, id_f])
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
                        {"op": "record_conflict", "id_a": id_c, "id_b": id_b},
                        {
                            "op": "resolve_conflict",
                            "id_a": id_a,
                            "id_b": id_b,
                            "action": "dismiss",
                        },
                        {
                            "op": "merge",
                            "source_ids": [id_d],
                            "target_id": id_f,
                            "summary": "Merged D into F",
                            "body": "Merged D into F body.",
                        },
                        {"op": "record_conflict", "id_a": id_f, "id_b": id_e},
                        {
                            "op": "resolve_conflict",
                            "id_a": id_f,
                            "id_b": id_e,
                            "action": "dismiss",
                        },
                        {"op": "file", "id": id_b, "channels": ["global"]},
                        {"op": "file", "id": id_c, "channels": ["global"]},
                        {"op": "file", "id": id_e, "channels": ["global"]},
                        {"op": "file", "id": id_f, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
            replies.append(json.loads(res.text))
        return OrganizerResult(reply="Refreshed and dismissed migrated conflicts.")

    _flush(synced, None, code, cfg, runner)
    assert _raw_conflicts(synced, Pool.SYNCED) == ()
    assert replies[0]["conflicts_resolved"] == 2


def test_resolve_conflict_rejects_redirected_loser_but_allows_self_collapse(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b", revises=(id_a,))
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c")
    errors: list[str] = []
    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_b, id_c])
            bad_merge = mcp.call(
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
                            "id_a": id_a,
                            "id_b": id_b,
                            "action": "keep_b",
                        },
                    ]
                },
            )
            assert bad_merge.is_error
            errors.append(bad_merge.text)

            bad_split = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "split_item",
                            "source_id": id_a,
                            "new_items": [
                                {
                                    "keywords": "a1",
                                    "summary": "Split A1",
                                    "body": "Part 1.",
                                    "channels": ["global"],
                                },
                                {
                                    "keywords": "a2",
                                    "summary": "Split A2",
                                    "body": "Part 2.",
                                    "channels": ["global"],
                                },
                            ],
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_a,
                            "id_b": id_b,
                            "action": "keep_b",
                        },
                    ]
                },
            )
            assert bad_split.is_error
            errors.append(bad_split.text)

            ok = mcp.call(
                "apply_operations",
                {
                    "operations": [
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
                            "id_b": id_b,
                            "action": "keep_b",
                        },
                        {"op": "file", "id": id_b, "channels": ["global"]},
                        {"op": "file", "id": id_c, "channels": ["global"]},
                    ]
                },
            )
            assert not ok.is_error, ok.text
            replies.append(json.loads(ok.text))
        return OrganizerResult(reply="Verified redirected-loser guards.")

    _flush(synced, None, code, cfg, runner)
    assert "was redirected" in errors[0]
    assert "was redirected" in errors[1]
    assert _raw_conflicts(synced, Pool.SYNCED) == ()
    assert replies[0]["conflicts_resolved"] == 1
    assert not (synced / item_rel_path(id_a)).exists()
    assert (synced / item_rel_path(id_b)).exists()
    assert (synced / item_rel_path(id_c)).exists()


def test_chained_merge_intermediate_dismiss_and_deleted_loser_keep_a(
    tmp_path: Path,
) -> None:
    synced, _, code, cfg = _setup_pools(tmp_path)
    state = cfg.paths.state_dir
    id_a = _add_card(synced, Pool.SYNCED, state, code, "a")
    id_x = _add_card(synced, Pool.SYNCED, state, code, "x", revises=(id_a,))
    id_b = _add_card(synced, Pool.SYNCED, state, code, "b")
    id_c = _add_card(synced, Pool.SYNCED, state, code, "c")
    id_d = _add_card(synced, Pool.SYNCED, state, code, "d")
    id_e = _add_card(synced, Pool.SYNCED, state, code, "e", revises=(id_d,))
    id_f = _add_card(synced, Pool.SYNCED, state, code, "f")
    replies: list[dict[str, Any]] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            _verify(mcp, [id_a, id_x, id_b, id_c, id_d, id_e, id_f])
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "merge",
                            "source_ids": [id_a],
                            "target_id": id_b,
                            "summary": "Merged A into B",
                            "body": "Merged A into B body.",
                        },
                        {
                            "op": "merge",
                            "source_ids": [id_b],
                            "target_id": id_c,
                            "summary": "Merged B into C",
                            "body": "Merged B into C body.",
                        },
                        {
                            "op": "resolve_conflict",
                            "id_a": id_b,
                            "id_b": id_x,
                            "action": "dismiss",
                        },
                        {
                            "op": "merge",
                            "source_ids": [id_d],
                            "target_id": id_f,
                            "summary": "Merged D into F",
                            "body": "Merged D into F body.",
                        },
                        {"op": "delete_item", "id": id_e, "reason": "obsolete"},
                        {
                            "op": "resolve_conflict",
                            "id_a": id_d,
                            "id_b": id_e,
                            "action": "keep_a",
                        },
                        {"op": "file", "id": id_c, "channels": ["global"]},
                        {"op": "file", "id": id_x, "channels": ["global"]},
                        {"op": "file", "id": id_f, "channels": ["global"]},
                    ]
                },
            )
            assert not res.is_error, res.text
            replies.append(json.loads(res.text))
        return OrganizerResult(
            reply="Dismissed chained merge conflict and kept merged winner over deleted loser."
        )

    _flush(synced, None, code, cfg, runner)
    assert _raw_conflicts(synced, Pool.SYNCED) == ()
    assert replies[0]["conflicts_resolved"] == 2
    assert (synced / item_rel_path(id_c)).exists()
    assert (synced / item_rel_path(id_x)).exists()
    assert (synced / item_rel_path(id_f)).exists()
    assert not (synced / item_rel_path(id_e)).exists()
