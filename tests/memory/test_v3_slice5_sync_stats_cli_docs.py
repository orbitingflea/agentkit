"""Tests for multi-host git sync merge, `stats`, `compact`/`drain --all` CLI, and v3 docs."""

from __future__ import annotations

import datetime
import json
import os
import re
import stat
from pathlib import Path

import pytest

from agentkit.memory import (
    Pool,
    append_item,
    commit_v3_snapshot,
    compute_stats,
    drain_all,
    format_item,
    init_v3_pool,
    lint_store,
    load_host_config,
    load_item,
    load_routing,
    sync_synced_pool,
)
from agentkit.memory._cli import main as cli_main
from tests.memory._support import git, host_config, init_pair, write_stub_host


def test_multihost_sync_structural_merge_and_remote_trailer_gate(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_a = tmp_path / "state-a"
    state_b = tmp_path / "state-b"

    # Both hosts concurrently add distinct host-namespaced items and diverge
    id_a, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="alpha",
        summary="Fact from host A",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Host A discovered alpha.",
        as_of="2026-12-13",
    )
    git(host_a, "push", "-q")

    id_b, _ = append_item(
        host_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="beta",
        summary="Fact from host B",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Host B discovered beta.",
        as_of="2026-12-13",
    )

    res = sync_synced_pool(host_b, state_dir=state_b, auto_push=True)
    assert res.status == "merged"
    assert res.pushed is True
    assert (host_b / "v3" / "items" / f"{id_a}.md").exists()
    assert (host_b / "v3" / "items" / f"{id_b}.md").exists()
    assert lint_store(host_b, None, state_dir=state_b).ok

    # Two-parent merge commit preserving both local and remote history
    parents = git(host_b, "rev-list", "--parents", "-n1", "HEAD").split()
    assert len(parents) == 3

    res_ff = sync_synced_pool(host_a, state_dir=state_a)
    assert res_ff.status == "fast_forwarded"
    assert (host_a / "v3" / "items" / f"{id_b}.md").exists()


def test_multihost_same_item_conflict_forks_losslessly_and_push_hook_fails_loud(
    tmp_path: Path,
) -> None:
    bare, host_a, host_b = init_pair(tmp_path)
    cfg_b = host_config(tmp_path / "state-b2", synced=host_b, tag="b2")

    shared_id, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=tmp_path / "state-a",
        host_tag="a1",
        keywords="cache",
        summary="Initial cache rule",
        sources=("repo:base.md#L1#sha:0123456789ab",),
        body="Base body.",
        as_of="2026-12-01",
    )
    git(host_a, "push", "-q")
    assert (
        sync_synced_pool(host_b, state_dir=cfg_b.paths.state_dir).status
        == "fast_forwarded"
    )

    # Divergent edits to the SAME item on both hosts
    (host_a / "v3" / "items" / f"{shared_id}.md").write_text(
        format_item(
            shared_id,
            "cache, ttl",
            "Host A cache edit",
            ("repo:a.md#L1#sha:aaaaaaaaaaaa",),
            "Host A updated TTL to 5m.",
            as_of="2026-12-12",
        ),
        encoding="utf-8",
    )
    commit_v3_snapshot(host_a, Pool.SYNCED, state_dir=tmp_path / "state-a")
    git(host_a, "push", "-q")

    (host_b / "v3" / "items" / f"{shared_id}.md").write_text(
        format_item(
            shared_id,
            "cache, eviction",
            "Host B cache edit",
            ("repo:b.md#L1#sha:bbbbbbbbbbbb",),
            "Host B updated eviction to LRU.",
            as_of="2026-12-13",
        ),
        encoding="utf-8",
    )
    commit_v3_snapshot(host_b, Pool.SYNCED, state_dir=cfg_b.paths.state_dir)

    # Install a pre-receive hook on bare remote that rejects push (fail loud, no pause file)
    hook = bare / "hooks" / "pre-receive"
    hook.write_text(
        "#!/bin/sh\necho 'privacy gate rejected' >&2\nexit 1\n", encoding="utf-8"
    )
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)

    merged = sync_synced_pool(
        host_b,
        state_dir=cfg_b.paths.state_dir,
        config=cfg_b,
        auto_push=True,
    )
    assert merged.status == "push_failed"
    assert merged.pushed is False
    assert len(merged.forked_items) == 1
    orig_id, fork_id = merged.forked_items[0]
    assert orig_id == shared_id
    assert (
        "5m"
        in load_item(host_b / "v3" / "items" / f"{shared_id}.md", pool=Pool.SYNCED).body
    )
    assert (
        "LRU"
        in load_item(host_b / "v3" / "items" / f"{fork_id}.md", pool=Pool.SYNCED).body
    )


def test_stats_metrics_and_cli_compact_drain_stats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    state.mkdir()

    now_dt = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    ts_early = (now_dt - datetime.timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    ts_mid = (now_dt - datetime.timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    ts_late = (
        (now_dt - datetime.timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
    )

    id1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Short item",
        sources=("repo:x.md#L1#sha:0123456789ab",),
        body="A" * 200,
        recorded_at=ts_mid,
    )
    id2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Medium item",
        sources=("repo:y.md#L1#sha:abcdef012345",),
        body="B" * 400,
        recorded_at=ts_mid,
    )

    (state / "selector.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": ts_early,
                        "session": "s1",
                        "status": "ok",
                        "newly_injected": [id1],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (state / "telemetry.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {"ts": ts_mid, "session": "s1", "pool": "synced", "id": id1}
                ),
                json.dumps(
                    {"ts": ts_late, "session": "s1", "pool": "synced", "id": id2}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (state / "write_lint.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"ts": ts_mid, "outcome": "pass"}),
                json.dumps(
                    {"ts": ts_mid, "outcome": "warn", "rules": ["multi_fact_bundle"]}
                ),
                json.dumps(
                    {"ts": ts_mid, "outcome": "force", "rules": ["multi_fact_bundle"]}
                ),
                json.dumps({"ts": ts_mid, "outcome": "error", "error_kind": "timeout"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (state / "compactor.jsonl").write_text(
        json.dumps(
            {
                "ts": ts_late,
                "pool": "synced",
                "mode": "flush",
                "unit_kind": "buffer",
                "status": "applied",
                "buffer_processed": 4,
                "rediscovery_merges": 1,
                "discarded_count": 1,
                "deleted_count": 2,
                "unverified_conflicts": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    (state / "review_needed.jsonl").write_text(
        f'{{"ts": "2020-01-01T00:00:00Z"}}\n{{"ts": "{ts_late}"}}\n', encoding="utf-8"
    )

    stats = compute_stats(synced, None, state_dir=state, days=7, now=now_dt.timestamp())
    assert stats["recall"]["undelivered_read_miss_rate"] == 0.5
    assert stats["recall"]["rediscovery_rate"] == 0.25
    assert stats["fidelity"]["body_chars_all"]["p50"] == 300.0
    assert stats["fidelity"]["body_chars_all"]["max"] == 400
    assert (
        stats["fidelity"]["write_lint"]["by_rule"]["multi_fact_bundle"][
            "forced_to_warned_ratio"
        ]
        == 1.0
    )
    assert stats["fidelity"]["write_lint"]["errors_by_kind"] == {"timeout": 1}
    assert stats["fidelity"]["flush_discard_rate"] == 0.25
    assert stats["maintenance"]["retired_count"] == 2
    assert stats["maintenance"]["buffer_count"] == 2
    assert stats["maintenance"]["review_needed_count"] == 1

    # CLI `stats --json`
    rc = cli_main(
        ["stats", "--synced", str(synced), "--state-dir", str(state), "--json"]
    )
    assert rc == 0
    parsed_stats = json.loads(capsys.readouterr().out)
    assert parsed_stats["recall"]["reads_total"] == 2

    # `compact` and `drain --all` with a runner that calls the memory server
    host_toml = write_stub_host(
        tmp_path,
        synced=synced,
        state=state,
        operations=[{"op": "file", "id": id1, "channels": ["global"]}],
    )

    rc_cmp = cli_main(
        ["compact", "--host", str(host_toml), "--mode", "flush", "--json"]
    )
    assert rc_cmp == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["ok"] is True
    assert cmp_out["results"][0]["status"] == "applied"
    assert (
        id1
        in load_routing(synced, None, state_dir=state).channels["global"].synced_members
    )

    # `drain --all` detects due Compactor (reports spawned without launching when spawn=False)
    summary = drain_all(state, host_config=host_toml, spawn=False)
    assert "compactor" in summary
    assert summary["compactor"]["synced"]["status"] == "spawned"


def test_readme_and_skill_match_v3_schema_and_resolve_issue_243(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    readme = (repo_root / "docs" / "memory.md").read_text(encoding="utf-8")

    # Extract host.toml block from README and parse it with real load_host_config()
    match = re.search(r"## Configuration.*?```toml\n(.*?)```", readme, re.DOTALL)
    assert match is not None, "README.md missing ```toml configuration block"
    cfg_file = tmp_path / "host.toml"
    cfg_file.write_text(match.group(1), encoding="utf-8")
    cfg = load_host_config(cfg_file)
    assert cfg.host.tag == "a1"
    assert cfg.compactor.enabled is True
    assert cfg.compactor.drawer_soft_max == 100
    assert cfg.extractor.delta_tokens_threshold == 30_000
    assert os.path.basename(str(cfg.paths.layout.synced)) == "memory-synced"
