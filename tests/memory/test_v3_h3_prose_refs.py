"""Regression tests for cross-channel Compactor retirement with prose ID mentions."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    GateError,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    init_v3_pool,
    lint_store,
    read_item_detail,
    run_compactor,
)
from tests.memory._compactor_mcp_client import CompactorMcpClient

_SRC_A = "repo:a.md#L1#sha:0123456789aa"
_SRC_B = "repo:b.md#L1#sha:0123456789ab"
_SRC_C = "repo:c.md#L1#sha:0123456789ac"


def _make_cfg(tmp_path: Path, synced: Path, local: Path) -> HostConfig:
    seat = SeatProfile(name="fake-seat", runner="fake", model="m")
    return HostConfig(
        host=HostIdentity(id="h-test", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat),
        custom_runners=MappingProxyType({}),
    )


def test_compactor_cross_channel_merge_split_delete_allows_prose_citations(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-14")
    init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-14")
    cfg = _make_cfg(tmp_path, synced, local)

    def _add(pool: Pool, root: Path, kw: str, body: str, src: str) -> str:
        iid, _ = append_item(
            root,
            pool,
            state_dir=state,
            host_tag="a1",
            keywords=kw,
            summary=kw,
            sources=(src,),
            body=body,
            as_of="2026-12-14",
            auto_commit=False,
        )
        return iid

    s_keep = _add(Pool.SYNCED, synced, "keep", "Primary cache rule.", _SRC_A)
    s_merge = _add(Pool.SYNCED, synced, "merge", "Duplicate cache rule.", _SRC_B)
    s_split = _add(Pool.SYNCED, synced, "split", "Fact one and fact two.", _SRC_A)
    s_del = _add(Pool.SYNCED, synced, "del", "No longer useful detail.", _SRC_C)
    s_other = _add(
        Pool.SYNCED,
        synced,
        "other",
        f"See {s_merge}, {s_split}, and {s_del} for background.",
        _SRC_A,
    )
    l_other = _add(
        Pool.LOCAL,
        local,
        "local-citer",
        f"Local note citing {s_merge}, {s_split}, and {s_del}.",
        _SRC_A,
    )

    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha",
            "Alpha channel.",
            "matched",
            "2026-12-14",
            sorted((s_keep, s_merge, s_split, s_del)),
            pool=Pool.SYNCED,
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "beta.md").write_text(
        format_channel(
            "beta",
            "Beta channel.",
            "matched",
            "2026-12-14",
            [s_other],
            pool=Pool.SYNCED,
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global local rules.",
            "always",
            "2026-12-14",
            [l_other],
            pool=Pool.LOCAL,
        ),
        encoding="utf-8",
    )
    assert lint_store(synced, local).ok

    ops = {
        "operations": [
            {
                "op": "merge",
                "source_ids": [s_merge],
                "target_id": s_keep,
                "keywords": "keep, cache",
                "summary": "Merged cache rule.",
                "body": "Primary and duplicate cache rule combined.",
                "as_of": "2026-12-14",
                "sources": [_SRC_A, _SRC_B],
            },
            {
                "op": "split_item",
                "source_id": s_split,
                "new_items": [
                    {
                        "keywords": "fact1",
                        "summary": "Fact one.",
                        "body": "Fact one isolated.",
                        "as_of": "2026-12-14",
                        "sources": [_SRC_A],
                        "channels": ["alpha"],
                    },
                    {
                        "keywords": "fact2",
                        "summary": "Fact two.",
                        "body": "Fact two isolated.",
                        "as_of": "2026-12-14",
                        "sources": [_SRC_A],
                        "channels": ["alpha"],
                    },
                ],
            },
            {
                "op": "delete_item",
                "id": s_del,
                "reason": "no_longer_useful",
            },
        ],
        "notes": "Consolidated alpha channel.",
    }

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call("apply_operations", ops)
            assert not res.is_error, res.text
        return OrganizerResult(reply="Consolidated alpha channel.")

    out = run_compactor(
        synced,
        local,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=state,
        mode="patrol",
        channel="alpha",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
        auto_push=False,
    )
    assert out.status == "applied", out.error_message
    assert not (synced / "v3" / "items" / f"{s_merge}.md").exists()
    assert not (synced / "v3" / "items" / f"{s_split}.md").exists()
    assert not (synced / "v3" / "items" / f"{s_del}.md").exists()
    assert lint_store(synced, local).ok

    merged_detail = read_item_detail(synced, local, s_merge)
    assert merged_detail.state == "redirected"
    assert merged_detail.redirected_to == (s_keep,)

    # H5 still blocks synced prose referencing a local item ID on publish.
    with pytest.raises(
        GateError, match=f"H5 synced item cannot reference local item: {l_other}"
    ):
        _add(
            Pool.SYNCED,
            synced,
            "leak",
            f"Should fail H5 because it cites {l_other}.",
            _SRC_A,
        )
