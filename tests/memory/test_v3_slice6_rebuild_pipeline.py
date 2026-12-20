"""Tests for Slice 6 natural clustering, checkpointed decomposition, consolidation, and report."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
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
    ValidationError,
    WriteLintConfig,
    load_pool_items,
    load_routing,
)
from tests.memory._compactor_mcp_client import (
    CompactorMcpClient,
    noop_compactor_runner,
)
from tools.rebuild_v3 import ChannelTaxonomy, TaxonomyChannel
from tools.rebuild_v3.consolidate import run_channel_consolidation
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.report import (
    format_report_markdown,
    generate_dry_run_report,
    save_report,
)
from tools.rebuild_v3.taxonomy import (
    cluster_legacy_taxonomy,
    load_taxonomy,
    save_taxonomy,
    validate_taxonomy,
)
from tools.rebuild_v3.v2_reader import load_all_v2_items


def _make_config(tmp_path: Path) -> HostConfig:
    seat = SeatProfile(name="strong", runner="mock", model="mock-strong", effort="high")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(
                synced=tmp_path / "live-synced", local=tmp_path / "live-local"
            ),
            state_dir=tmp_path / "live-state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=True, model_enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat),
        custom_runners=MappingProxyType({}),
    )


def _write_v2(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str,
    summary: str,
    body: str,
    sources: list[str] | None = None,
) -> None:
    d = pool_root / "items"
    d.mkdir(parents=True, exist_ok=True)
    srcs = sources or [f"session:legacy-{item_id}#1"]
    src_yaml = "\n".join(f'  - "{s}"' for s in srcs)
    (d / f"{item_id}.md").write_text(
        f'---\nid: {item_id}\nkeywords: "{keywords}"\nsummary: "{summary}"\n'
        f"sources:\n{src_yaml}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_taxonomy_clustering_natural_rules_and_validation(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    synced = tmp_path / "v2-synced"
    _write_v2(
        synced,
        "s-001",
        keywords="git, rebase",
        summary="Use rebase",
        body="Rebase PRs.",
    )
    _write_v2(
        synced,
        "s-002",
        keywords="sqlite, wal",
        summary="Enable WAL",
        body="Use WAL mode.",
    )
    items = load_all_v2_items(synced, None, include_git_dates=False)

    prompts_seen: list[str] = []

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        prompts_seen.append(req.prompt)
        return OrganizerResult(
            reply=json.dumps(
                {
                    "channels": [
                        {
                            "slug": "global",
                            "label": "Cross-cutting standing rules.",
                            "scan": "always",
                            "rationale": "Applies across all tasks.",
                            "sample_legacy_ids": ["s-001"],
                        },
                        {
                            "slug": "sqlite",
                            "label": "SQLite storage and locking patterns.",
                            "scan": "matched",
                            "rationale": "Rarely needed outside DB work.",
                            "sample_legacy_ids": ["s-002"],
                        },
                    ]
                }
            )
        )

    out_path = tmp_path / "taxonomy.json"
    tax = cluster_legacy_taxonomy(
        items=items,
        config=cfg,
        runner_override={"mock": _runner},
        output_path=out_path,
        max_items_per_page=1,
    )
    assert len(prompts_seen) == 2
    assert "Do NOT target any preset channel count" in prompts_seen[0]
    assert "rarely needed together" in prompts_seen[0]
    assert [c.slug for c in tax.channels] == ["global", "sqlite"]
    reloaded = load_taxonomy(out_path)
    assert reloaded == tax

    bad_cold = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Rules", scan="always"),
            TaxonomyChannel(slug="cold", label="Archive", scan="matched"),
        ),
    )
    with pytest.raises(ValidationError, match="cold"):
        validate_taxonomy(bad_cold)

    no_global = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(TaxonomyChannel(slug="sqlite", label="DB", scan="matched"),),
    )
    with pytest.raises(ValidationError, match="global"):
        save_taxonomy(tmp_path / "bad.json", no_global)


def test_checkpointed_decomposition_resume_retry_refs_consolidate_and_report(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    v2_synced = tmp_path / "v2-synced"
    v2_local = tmp_path / "v2-local"
    _write_v2(
        v2_synced,
        "s-001",
        keywords="rule, style",
        summary="Bundled two rules",
        body="Rule one and rule two packed together into one long card." * 15,
    )
    _write_v2(
        v2_synced,
        "s-002",
        keywords="pr, merged",
        summary="PR #42 merged status log",
        body="Merged PR #42 on Tuesday with 3 commits.",
    )
    _write_v2(
        v2_synced,
        "s-003",
        keywords="sqlite, lock",
        summary="SQLite lock rule referencing s-002",
        body="Use busy_timeout; see dropped s-002 for history.",
    )
    _write_v2(
        v2_local,
        "l-001",
        keywords="nvme, cache",
        summary="Local cache directory",
        body="Store build cache on /var/tmp/cache; aligns with s-003.",
    )
    legacy_items = load_all_v2_items(v2_synced, v2_local, include_git_dates=False)

    tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Standing rules.", scan="always"),
            TaxonomyChannel(slug="sqlite", label="SQLite storage.", scan="matched"),
            TaxonomyChannel(
                slug="host-ops", label="Local host config.", scan="matched"
            ),
        ),
    )
    work_dir = tmp_path / "work"
    stage_synced = tmp_path / "stage-synced"
    stage_local = tmp_path / "stage-local"

    calls = {"count": 0, "fail_second_batch_once": True, "oversize_once": True}

    def _decompose_runner(req: OrganizerRequest) -> OrganizerResult:
        calls["count"] += 1
        marker = "Legacy batch items:\n"
        batch_data = json.loads(req.prompt.split(marker, 1)[1])
        ids = [row["legacy_id"] for row in batch_data]

        if "s-001" in ids and calls["oversize_once"]:
            calls["oversize_once"] = False
            return OrganizerResult(
                reply=json.dumps(
                    {
                        "dispositions": [
                            {
                                "legacy_id": "s-001",
                                "action": "migrated",
                                "drop_reason": "",
                                "atoms": [
                                    {
                                        "keywords": "rule",
                                        "summary": "Too long",
                                        "body": "x" * 850,
                                        "channels": ["global"],
                                        "sources": [],
                                    }
                                ],
                            },
                            {
                                "legacy_id": "s-002",
                                "action": "dropped",
                                "drop_reason": "episodic progress log",
                                "atoms": [],
                            },
                        ]
                    }
                )
            )

        if "s-003" in ids and calls["fail_second_batch_once"]:
            calls["fail_second_batch_once"] = False
            return OrganizerResult(
                error_kind="timeout", error_message="simulated crash"
            )

        disps = []
        for row in batch_data:
            lid = row["legacy_id"]
            if lid == "s-001":
                disps.append(
                    {
                        "legacy_id": "s-001",
                        "action": "split",
                        "drop_reason": "",
                        "atoms": [
                            {
                                "keywords": "rule, alpha",
                                "summary": "Atomic rule alpha",
                                "body": "Keep alpha concise and independent.",
                                "channels": ["global"],
                                "sources": row["sources"],
                            },
                            {
                                "keywords": "rule, beta",
                                "summary": "Atomic rule beta",
                                "body": "Keep beta separate from alpha.",
                                "channels": ["global"],
                                "sources": row["sources"],
                            },
                        ],
                    }
                )
            elif lid == "s-002":
                disps.append(
                    {
                        "legacy_id": "s-002",
                        "action": "dropped",
                        "drop_reason": "progress_log: one-off PR merge status",
                        "atoms": [],
                    }
                )
            elif lid == "s-003":
                disps.append(
                    {
                        "legacy_id": "s-003",
                        "action": "migrated",
                        "drop_reason": "",
                        "atoms": [
                            {
                                "keywords": "sqlite, busy_timeout",
                                "summary": "Set SQLite busy_timeout",
                                "body": "Configure busy_timeout cleanly; old note s-002 dropped.",
                                "channels": ["sqlite"],
                                "sources": row["sources"],
                            }
                        ],
                    }
                )
            elif lid == "l-001":
                disps.append(
                    {
                        "legacy_id": "l-001",
                        "action": "migrated",
                        "drop_reason": "",
                        "atoms": [
                            {
                                "keywords": "nvme, cache",
                                "summary": "Use /var/tmp/cache locally",
                                "body": "Store cache at /var/tmp/cache; pairs with s-003.",
                                "channels": ["host-ops"],
                                "sources": row["sources"],
                            }
                        ],
                    }
                )
        return OrganizerResult(reply=json.dumps({"dispositions": disps}))

    with pytest.raises(Exception, match="simulated crash"):
        run_checkpointed_decomposition(
            items=legacy_items,
            taxonomy=tax,
            staging_synced=stage_synced,
            staging_local=stage_local,
            work_dir=work_dir,
            config=cfg,
            batch_size=2,
            runner_override={"mock": _decompose_runner},
            checked_date="2026-12-14",
        )

    calls_before_resume = calls["count"]
    dres = run_checkpointed_decomposition(
        items=legacy_items,
        taxonomy=tax,
        staging_synced=stage_synced,
        staging_local=stage_local,
        work_dir=work_dir,
        config=cfg,
        batch_size=2,
        runner_override={"mock": _decompose_runner},
        checked_date="2026-12-14",
    )
    assert calls["count"] == calls_before_resume + 1
    assert dres.total_legacy == 4
    assert dres.processed_legacy == 4
    assert dres.split_legacy == 1
    assert dres.migrated_legacy == 2
    assert dres.dropped_legacy == 1
    assert dres.emitted_items == 4
    assert dres.refs_rewritten == 1
    assert any("s-002 (dropped)" in d for d in dres.dangling_refs)
    assert dres.lint_report.ok

    synced_v3 = load_pool_items(stage_synced, Pool.SYNCED)
    local_v3 = load_pool_items(stage_local, Pool.LOCAL)
    assert len(synced_v3) == 3
    assert len(local_v3) == 1
    sqlite_item = next(i for i in synced_v3 if "busy_timeout" in i.body)
    assert "s-003" not in local_v3[0].body
    assert sqlite_item.id in local_v3[0].body

    routing = load_routing(stage_synced, stage_local, state_dir=work_dir / "state")
    global_ids = routing.channels["global"].synced_members
    assert len(global_ids) == 2

    fail_once = {"sqlite": True}

    def _consolidate_runner(req: OrganizerRequest) -> OrganizerResult:
        if "channel `sqlite`" in req.prompt and fail_once["sqlite"]:
            fail_once["sqlite"] = False
            return OrganizerResult(error_kind="timeout", error_message="transient")
        if "channel `global`" in req.prompt:
            keep_id, drop_id = global_ids[0], global_ids[1]
            with CompactorMcpClient(req.mcp_server) as mcp:
                res = mcp.call(
                    "apply_operations",
                    {
                        "operations": [
                            {
                                "op": "merge",
                                "source_ids": [drop_id],
                                "target_id": keep_id,
                                "keywords": "rule, alpha, beta",
                                "summary": "Consolidated alpha and beta rule",
                                "body": "Keep alpha and beta concise after consolidation.",
                                "as_of": "unknown",
                                "sources": ["legacy:session:legacy-s-001#1"],
                                "rediscovery": False,
                                "contradiction": False,
                            }
                        ],
                        "resolved_pairs": [],
                    },
                )
                assert not res.is_error, res.text
            return OrganizerResult(reply="Consolidated global channel.")
        return noop_compactor_runner(req)

    cres1 = run_channel_consolidation(
        staging_synced=stage_synced,
        staging_local=stage_local,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _consolidate_runner},
    )
    assert not cres1.ok
    assert cres1.failed_channel == "synced:sqlite"
    assert "synced:global" in cres1.completed_channels

    cres2 = run_channel_consolidation(
        staging_synced=stage_synced,
        staging_local=stage_local,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _consolidate_runner},
    )
    assert cres2.ok
    assert cres2.lint_report.ok
    assert set(cres2.completed_channels) == {
        "synced:global",
        "synced:sqlite",
        "local:host-ops",
    }

    rep = generate_dry_run_report(
        legacy_items=legacy_items,
        staging_synced=stage_synced,
        staging_local=stage_local,
        work_dir=work_dir,
        sample_size=30,
        seed=7,
    )
    assert rep.ready_for_cutover is True
    assert rep.missing_dispositions == ()
    assert rep.legacy_counts["total"] == 4
    assert rep.v3_counts["total"] == 3
    assert rep.after_lengths.max <= 800
    assert rep.sample_size == 4
    s1_sample = next(s for s in rep.samples if s.legacy_id == "s-001")
    assert len(s1_sample.new_items) == 1
    assert s1_sample.new_items[0]["id"] == global_ids[0]

    md_text = format_report_markdown(rep)
    assert "Human Checkpoint 2" in md_text
    assert "s-002" in md_text
    save_report(
        rep,
        json_path=work_dir / "report.json",
        md_path=work_dir / "report.md",
    )
    assert (work_dir / "report.json").is_file()
    assert (work_dir / "report.md").is_file()
