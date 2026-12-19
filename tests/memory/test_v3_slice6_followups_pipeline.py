"""Regression tests for Slice 6 important post-merge findings (consolidate & report)."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from agentkit.memory import (
    CompactorConfig,
    CompactorOutcome,
    ExtractorConfig,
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
    format_channel,
    format_item,
    init_v3_pool,
    mint_item_id,
)
from agentkit.memory._locks import atomic_write_bytes, atomic_write_json
from agentkit.memory._yaml import utc_now_rfc3339
from tools.rebuild_v3 import ChannelTaxonomy, TaxonomyChannel
from tools.rebuild_v3 import consolidate as consolidate_mod
from tools.rebuild_v3.consolidate import run_channel_consolidation
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.report import generate_dry_run_report
from tools.rebuild_v3.v2_reader import load_all_v2_items


def _write_v2_card(pool_root: Path, item_id: str, body: str = "Old.") -> None:
    (pool_root / "items").mkdir(parents=True, exist_ok=True)
    (pool_root / "items" / f"{item_id}.md").write_text(
        f'---\nid: {item_id}\nkeywords: "k"\nsummary: "s"\nsources:\n  - "session:1#1"\n---\n\n{body}\n',
        encoding="utf-8",
    )


def _seed_v3(staging: Path, pool: Pool, state_dir: Path) -> str:
    init_v3_pool(staging, pool, checked_date="2026-12-14")
    nid = mint_item_id(pool, host_tag="a1", state_dir=state_dir)
    atomic_write_bytes(
        staging / "v3" / "items" / f"{nid}.md",
        format_item(
            nid,
            "k, v3",
            "Staged card",
            ["legacy:session:1#1"],
            "Staged body.",
            as_of="unknown",
            recorded_at=utc_now_rfc3339(),
        ).encode("utf-8"),
        mode=0o644,
    )
    atomic_write_bytes(
        staging / "v3" / "channels" / "global.md",
        format_channel(
            "global", "Global rules.", "always", "2026-12-14", [nid], pool=pool
        ).encode("utf-8"),
        mode=0o644,
    )
    return nid


def _make_cfg(synced: Path | None, local: Path | None, state_dir: Path) -> HostConfig:
    seat = SeatProfile(name="s", runner="mock", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=state_dir,
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=True, model_enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat),
        custom_runners=MappingProxyType({}),
    )


def test_337_consolidate_persists_deleted_ids_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    nid = _seed_v3(stage_s, Pool.SYNCED, tmp_path / "ss")
    cfg = _make_cfg(stage_s, None, work_dir / "state")

    def _partial_fail(*_args: Any, **_kwargs: Any) -> CompactorOutcome:
        return CompactorOutcome(
            status="runner_failed",
            pool=Pool.SYNCED,
            deleted_ids=(nid,),
            error_message="page 2 failed after page 1 deleted item",
        )

    monkeypatch.setattr(consolidate_mod, "run_compactor", _partial_fail)
    cres = run_channel_consolidation(
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
    )
    assert cres.ok is False
    ckpt_path = work_dir / "consolidate-checkpoint.json"
    assert ckpt_path.is_file()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert nid in ckpt["deleted_ids"]


def test_325_and_350_report_checks_all_split_outputs_and_decompose_completion(
    tmp_path: Path,
) -> None:
    v2_s = tmp_path / "v2-s"
    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    _write_v2_card(v2_s, "s-001", body="Two facts.")
    legacy_items = load_all_v2_items(v2_s, None, include_git_dates=False)
    tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Global rules.", scan="always"),
        ),
    )
    cfg = _make_cfg(stage_s, None, work_dir / "state")

    def _split_runner(_req: OrganizerRequest) -> OrganizerResult:
        return OrganizerResult(
            reply=json.dumps(
                {
                    "dispositions": [
                        {
                            "legacy_id": "s-001",
                            "action": "split",
                            "atoms": [
                                {
                                    "keywords": "a",
                                    "summary": "Part 1",
                                    "body": "First fact.",
                                    "channels": ["global"],
                                    "sources": ["session:1#1"],
                                },
                                {
                                    "keywords": "b",
                                    "summary": "Part 2",
                                    "body": "Second fact.",
                                    "channels": ["global"],
                                    "sources": ["session:1#1"],
                                },
                            ],
                        }
                    ]
                }
            )
        )

    run_checkpointed_decomposition(
        items=legacy_items,
        taxonomy=tax,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _split_runner},
        checked_date="2026-12-14",
    )

    ckpt_path = work_dir / "decompose-checkpoint.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    split_ids = ckpt["dispositions"]["s-001"]["new_ids"]
    assert len(split_ids) == 2

    ckpt_unrewritten = dict(ckpt, refs_rewritten=False)
    atomic_write_json(ckpt_path, ckpt_unrewritten)
    rep_unrewritten = generate_dry_run_report(
        legacy_items=legacy_items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep_unrewritten.ready_for_cutover is False

    ckpt_inflight = dict(
        ckpt, in_flight_batch={"items": {"synced": [split_ids[0]], "local": []}}
    )
    atomic_write_json(ckpt_path, ckpt_inflight)
    rep_inflight = generate_dry_run_report(
        legacy_items=legacy_items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep_inflight.ready_for_cutover is False

    atomic_write_json(ckpt_path, ckpt)
    (stage_s / "v3" / "items" / f"{split_ids[1]}.md").unlink()
    atomic_write_bytes(
        stage_s / "v3" / "channels" / "global.md",
        format_channel(
            "global",
            "Global rules.",
            "always",
            "2026-12-14",
            [split_ids[0]],
            pool=Pool.SYNCED,
        ).encode("utf-8"),
        mode=0o644,
    )
    rep_partial = generate_dry_run_report(
        legacy_items=legacy_items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep_partial.ready_for_cutover is False
    assert "s-001" in rep_partial.unresolved_dispositions
