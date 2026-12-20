"""Regression tests for Slice 6 review findings on reader, taxonomy, decompose, consolidate, report."""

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
    init_v3_pool,
    load_pool_items,
    load_routing,
)
from agentkit.memory._locks import atomic_write_json
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tools.rebuild_v3 import ChannelTaxonomy, TaxonomyChannel, run_model_prompt
from tools.rebuild_v3.cli import main as rebuild_cli_main
from tools.rebuild_v3.consolidate import run_channel_consolidation
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.decompose_validate import validate_batch_response
from tools.rebuild_v3.report import generate_dry_run_report
from tools.rebuild_v3.taxonomy import cluster_legacy_taxonomy, save_taxonomy
from tools.rebuild_v3.v2_reader import anchor_legacy_source, load_all_v2_items


def _make_cfg(tmp_path: Path) -> HostConfig:
    seat = SeatProfile(name="s", runner="mock", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=tmp_path / "live-s", local=tmp_path / "live-l"),
            state_dir=tmp_path / "state",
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
    keywords: str = "alpha, beta",
    summary: str = "Summary",
    body: str = "Body text.",
    sources: list[str] | None = None,
) -> Path:
    d = pool_root / "items"
    d.mkdir(parents=True, exist_ok=True)
    srcs = sources or [f"session:orig-{item_id}#1"]
    src_yaml = "\n".join(f'  - "{s}"' for s in srcs)
    path = d / f"{item_id}.md"
    path.write_text(
        f'---\nid: {item_id}\nkeywords: "{keywords}"\nsummary: "{summary}"\n'
        f"sources:\n{src_yaml}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return path


def test_secret_scrub_and_structured_dates_and_verified_sources(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    secret = "sk-super-secret-token-123456"
    res = run_model_prompt(
        "hi",
        seat=cfg.extractor.profile,
        config=cfg,
        runner_override={
            "mock": lambda _req: OrganizerResult(
                error_kind="runner_error",
                error_message=f"auth failed with {secret}",
                secrets=(secret,),
            )
        },
    )
    assert secret not in (res.error_message or "")

    tr_root = tmp_path / "transcripts"
    tr_root.mkdir()
    (tr_root / "sess-deadlines.jsonl").write_text(
        '{"ts":"2026-11-10T09:00:00Z","text":"Target launch deadline is 2030-05-01"}\n',
        encoding="utf-8",
    )
    anchored, verified_date, is_anc = anchor_legacy_source(
        "session:sess-deadlines#L1",
        pool=Pool.SYNCED,
        transcript_roots=(tr_root,),
    )
    assert is_anc is True
    assert verified_date == "2026-11-10"
    assert anchored.startswith("session:sess-deadlines@")

    fake_v3 = "session:fabricated@deadbeef#L1#sha:0123456789ab"
    wrapped, wdate, is_wanc = anchor_legacy_source(
        fake_v3, pool=Pool.SYNCED, transcript_roots=(tr_root,)
    )
    assert is_wanc is False
    assert wdate is None
    assert wrapped.startswith("legacy:")


def test_taxonomy_later_page_omitting_global_merges_cleanly(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    v2 = tmp_path / "v2"
    _write_v2(v2, "s-001", summary="Rule 1")
    _write_v2(v2, "s-002", summary="Rule 2")
    items = load_all_v2_items(v2, None, include_git_dates=False)
    page = {"n": 0}

    def _runner(_req: OrganizerRequest) -> OrganizerResult:
        page["n"] += 1
        if page["n"] == 1:
            return OrganizerResult(
                reply=json.dumps(
                    {
                        "channels": [
                            {
                                "slug": "sqlite",
                                "label": "SQLite rules.",
                                "scan": "matched",
                            }
                        ]
                    }
                )
            )
        return OrganizerResult(
            reply=json.dumps(
                {
                    "channels": [
                        {
                            "slug": "git",
                            "label": "Git rules.",
                            "scan": "matched",
                        }
                    ]
                }
            )
        )

    tax = cluster_legacy_taxonomy(
        items=items,
        config=cfg,
        runner_override={"mock": _runner},
        max_items_per_page=1,
    )
    assert [c.slug for c in tax.channels] == ["global", "git", "sqlite"]


def test_decompose_source_guard_pool_precheck_crash_recovery_and_resume_validation(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    v2_s = tmp_path / "v2-s"
    v2_l = tmp_path / "v2-l"
    s1_path = _write_v2(v2_s, "s-001", body="Synced fact.")
    _write_v2(v2_l, "l-001", body="Local fact.")
    items = load_all_v2_items(v2_s, v2_l, include_git_dates=False)

    _, errs = validate_batch_response(
        {
            "dispositions": [
                {
                    "legacy_id": "s-001",
                    "action": "migrated",
                    "atoms": [
                        {
                            "keywords": "k",
                            "summary": "s",
                            "body": "b",
                            "channels": ["global"],
                            "sources": [
                                "session:fabricated@deadbeef#L1#sha:0123456789ab"
                            ],
                        }
                    ],
                },
                {
                    "legacy_id": "l-001",
                    "action": "dropped",
                    "drop_reason": "test",
                    "atoms": [],
                },
            ]
        },
        items,
        frozenset({"global"}),
    )
    assert any("must come from legacy item sources" in e for e in errs)

    tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Global rules.", scan="always"),
        ),
    )
    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    with pytest.raises(ValidationError, match="staging directory not configured"):
        run_checkpointed_decomposition(
            items=items,
            taxonomy=tax,
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            runner_override={"mock": lambda _r: OrganizerResult(reply="{}")},
        )
    assert not stage_s.exists()

    only_synced = load_all_v2_items(v2_s, None, include_git_dates=False)

    def _ok_runner(_req: OrganizerRequest) -> OrganizerResult:
        return OrganizerResult(
            reply=json.dumps(
                {
                    "dispositions": [
                        {
                            "legacy_id": "s-001",
                            "action": "migrated",
                            "atoms": [
                                {
                                    "keywords": "k",
                                    "summary": "s",
                                    "body": "Migrated fact.",
                                    "channels": ["global"],
                                    "sources": ["session:orig-s-001#1"],
                                }
                            ],
                        }
                    ]
                }
            )
        )

    init_v3_pool(stage_s, Pool.SYNCED, checked_date="2026-12-14")
    orphan_id = "s-a1000000001"
    (stage_s / "v3" / "items" / f"{orphan_id}.md").write_text(
        "orphan", encoding="utf-8"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        work_dir / "decompose-checkpoint.json",
        {
            "version": 1,
            "taxonomy_sha256": "",
            "legacy_hashes": {},
            "in_flight_batch": {"items": {"synced": [orphan_id], "local": []}},
            "dispositions": {},
            "refs_rewritten": False,
            "refs_rewritten_count": 0,
            "dangling_refs": [],
            "ref_overflow_items": [],
        },
    )

    dres = run_checkpointed_decomposition(
        items=only_synced,
        taxonomy=tax,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _ok_runner},
        checked_date="2026-12-14",
    )
    assert dres.emitted_items == 1
    assert not (stage_s / "v3" / "items" / f"{orphan_id}.md").exists()
    assert len(load_pool_items(stage_s, Pool.SYNCED)) == 1

    changed_tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Changed label.", scan="always"),
        ),
    )
    with pytest.raises(ValidationError, match="taxonomy changed"):
        run_checkpointed_decomposition(
            items=only_synced,
            taxonomy=changed_tax,
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            runner_override={"mock": _ok_runner},
        )

    s1_path.write_text(
        '---\nid: s-001\nkeywords: "alpha"\nsummary: "Changed"\nsources:\n  - "session:orig-s-001#1"\n---\n\nEdited body.\n',
        encoding="utf-8",
    )
    edited_items = load_all_v2_items(v2_s, None, include_git_dates=False)
    with pytest.raises(ValidationError, match="content changed"):
        run_checkpointed_decomposition(
            items=edited_items,
            taxonomy=tax,
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            runner_override={"mock": _ok_runner},
        )

    empty_stage = tmp_path / "empty-stage"
    init_v3_pool(empty_stage, Pool.SYNCED, checked_date="2026-12-14")
    rep = generate_dry_run_report(
        legacy_items=only_synced,
        staging_synced=empty_stage,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep.ready_for_cutover is False
    assert rep.unresolved_dispositions == ("s-001",)


def test_consolidate_handles_deleted_channel_and_cli_fails_on_ref_overflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_cfg(tmp_path)
    v2_s = tmp_path / "v2-s"
    _write_v2(v2_s, "s-001", body="First item.")
    _write_v2(v2_s, "s-002", body="Second item.")
    items = load_all_v2_items(v2_s, None, include_git_dates=False)

    tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Global rules.", scan="always"),
            TaxonomyChannel(slug="alpha", label="Alpha topics.", scan="matched"),
            TaxonomyChannel(slug="beta", label="Beta topics.", scan="matched"),
        ),
    )
    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"

    def _dec_runner(_req: OrganizerRequest) -> OrganizerResult:
        return OrganizerResult(
            reply=json.dumps(
                {
                    "dispositions": [
                        {
                            "legacy_id": "s-001",
                            "action": "migrated",
                            "atoms": [
                                {
                                    "keywords": "a",
                                    "summary": "a",
                                    "body": "Alpha card.",
                                    "channels": ["alpha"],
                                    "sources": ["session:orig-s-001#1"],
                                }
                            ],
                        },
                        {
                            "legacy_id": "s-002",
                            "action": "migrated",
                            "atoms": [
                                {
                                    "keywords": "b",
                                    "summary": "b",
                                    "body": "Beta card.",
                                    "channels": ["beta"],
                                    "sources": ["session:orig-s-002#1"],
                                }
                            ],
                        },
                    ]
                }
            )
        )

    run_checkpointed_decomposition(
        items=items,
        taxonomy=tax,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _dec_runner},
        checked_date="2026-12-14",
    )

    def _comp_runner(req: OrganizerRequest) -> OrganizerResult:
        if "channel `alpha`" in req.prompt:
            with CompactorMcpClient(req.mcp_server) as mcp:
                res = mcp.call(
                    "apply_operations",
                    {
                        "operations": [
                            {
                                "op": "delete_channel",
                                "slug": "beta",
                                "merge_into": "alpha",
                            },
                        ]
                    },
                )
                assert not res.is_error, res.text
            return OrganizerResult(reply="Merged beta into alpha.")
        return OrganizerResult(reply="Clean.")

    cres = run_channel_consolidation(
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _comp_runner},
    )
    assert cres.ok is True
    assert "synced:alpha" in cres.completed_channels
    routing_after = load_routing(stage_s, None, state_dir=work_dir / "state")
    assert "beta" not in routing_after.channels
    assert len(routing_after.channels["alpha"].synced_members) == 2

    ovf_work = tmp_path / "ovf-work"
    ovf_stage = tmp_path / "ovf-stage"
    ovf_v2 = tmp_path / "ovf-v2"
    _write_v2(ovf_v2, "s-001", body="Source item.")
    _write_v2(ovf_v2, "s-002", body="Referrer item.")
    tax_path = tmp_path / "tax.json"
    save_taxonomy(tax_path, tax)
    runner_py = tmp_path / "ovf_runner.py"
    runner_py.write_text(
        "import json\n"
        "from agentkit.memory import OrganizerResult\n"
        "def run(req):\n"
        "    return OrganizerResult(reply=json.dumps({'dispositions': [\n"
        "        {'legacy_id': 's-001', 'action': 'split', 'atoms': [\n"
        "            {'keywords': 'a', 'summary': 'a', 'body': 'Part 1.', 'channels': ['global'], 'sources': ['session:orig-s-001#1']},\n"
        "            {'keywords': 'b', 'summary': 'b', 'body': 'Part 2.', 'channels': ['global'], 'sources': ['session:orig-s-001#1']},\n"
        "        ]},\n"
        "        {'legacy_id': 's-002', 'action': 'migrated', 'atoms': [\n"
        "            {'keywords': 'k', 'summary': 's' * 140 + ' s-001', 'body': 'Ref.', 'channels': ['global'], 'sources': ['session:orig-s-002#1']},\n"
        "        ]},\n"
        "    ]}))\n",
        encoding="utf-8",
    )
    host_toml = tmp_path / "ovf-host.toml"
    host_toml.write_text(
        '[host]\nid = "h1"\ntag = "a1"\n\n'
        f'[runners.ovf]\nfile = {json.dumps(str(runner_py))}\nfunc = "run"\n\n'
        '[profiles.p]\nrunner = "ovf"\nmodel = "m"\n\n'
        '[extractor]\nprofile = "p"\n',
        encoding="utf-8",
    )
    rc = rebuild_cli_main(
        [
            "decompose",
            "--synced",
            str(ovf_v2),
            "--staging-synced",
            str(ovf_stage),
            "--taxonomy",
            str(tax_path),
            "--work-dir",
            str(ovf_work),
            "--host",
            str(host_toml),
            "--json",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert len(out["ref_overflow_items"]) == 1
    ovf_items = load_all_v2_items(ovf_v2, None, include_git_dates=False)
    rep_ovf = generate_dry_run_report(
        legacy_items=ovf_items,
        staging_synced=ovf_stage,
        staging_local=None,
        work_dir=ovf_work,
    )
    assert rep_ovf.ready_for_cutover is False
    assert len(rep_ovf.ref_overflow_items) == 1
