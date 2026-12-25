"""Tests for multi-host git sync merge, `stats`, `compact`/`drain --all` CLI, and v3 docs."""

from __future__ import annotations

import datetime
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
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
from tests.memory._compactor_mcp_client import mcp_test_env


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _setup_two_hosts(tmp_path: Path) -> tuple[Path, Path, Path]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    host_a = tmp_path / "host_a"
    subprocess.run(["git", "clone", "-q", str(bare), str(host_a)], check=True)
    _git(host_a, "config", "user.name", "host-a")
    _git(host_a, "config", "user.email", "a@test")
    init_v3_pool(host_a, Pool.SYNCED)
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-q", "-m", "init v3")
    branch = _git(host_a, "rev-parse", "--abbrev-ref", "HEAD")
    _git(host_a, "push", "-q", "-u", "origin", branch)

    host_b = tmp_path / "host_b"
    subprocess.run(["git", "clone", "-q", str(bare), str(host_b)], check=True)
    _git(host_b, "config", "user.name", "host-b")
    _git(host_b, "config", "user.email", "b@test")
    return bare, host_a, host_b


def _make_cfg(tmp_path: Path, synced: Path, *, tag: str = "a1") -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    ext = SeatProfile(name="extractor", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id=f"host-{tag}", tag=tag),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / f"state-{tag}",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=ext),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat, min_gap_minutes=0.0),
        custom_runners=MappingProxyType({}),
    )


def test_multihost_sync_structural_merge_and_remote_trailer_gate(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = _setup_two_hosts(tmp_path)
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
    _git(host_a, "push", "-q")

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
    parents = _git(host_b, "rev-list", "--parents", "-n1", "HEAD").split()
    assert len(parents) == 3

    res_ff = sync_synced_pool(host_a, state_dir=state_a)
    assert res_ff.status == "fast_forwarded"
    assert (host_a / "v3" / "items" / f"{id_b}.md").exists()


def test_multihost_same_item_conflict_forks_losslessly_and_push_hook_fails_loud(
    tmp_path: Path,
) -> None:
    bare, host_a, host_b = _setup_two_hosts(tmp_path)
    cfg_b = _make_cfg(tmp_path, host_b, tag="b2")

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
    _git(host_a, "push", "-q")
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
    _git(host_a, "push", "-q")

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
    assert not (cfg_b.paths.state_dir / "sync" / "push-paused-synced.json").exists()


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

    # Custom runner for CLI `compact` and `drain --all`
    runner_py = tmp_path / "custom_runner.py"
    src_dir = mcp_test_env()["PYTHONPATH"]
    runner_py.write_text(
        "import json, os, subprocess\n"
        "from agentkit.memory import OrganizerResult\n"
        "def run(req):\n"
        "    msgs = [\n"
        '        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},\n'
        '        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {\n'
        '            "name": "apply_operations",\n'
        f'            "arguments": {{"operations": [{{"op": "file", "id": "{id1}", "channels": ["global"]}}]}},\n'
        "        }},\n"
        "    ]\n"
        '    payload = "".join(json.dumps(m) + "\\n" for m in msgs).encode("utf-8")\n'
        f'    env = {{**os.environ, "PYTHONPATH": {src_dir!r}}}\n'
        "    subprocess.run(list(req.mcp_server.command), input=payload, capture_output=True, check=True, env=env)\n"
        '    return OrganizerResult(reply="Filed item.")\n',
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        f"""\
[host]
id = "cli-test"
tag = "c3"

[paths]
synced = "{synced}"
state_dir = "{state}"

[runners.stub]
file = "{runner_py}"
func = "run"

[profiles.ext]
runner = "stub"
model = "m"

[profiles.cmp]
runner = "stub"
model = "m"

[extractor]
profile = "ext"

[compactor]
enabled = true
profile = "cmp"
buffer_high = 1
min_gap_minutes = 0
patrol_interval_hours = 100
""",
        encoding="utf-8",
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
    assert summary["compactor"]["synced"]["status"] in {"spawned", "noop"}


def test_readme_and_skill_match_v3_schema_and_resolve_issue_243(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    readme = (repo_root / "docs" / "memory.md").read_text(encoding="utf-8")
    skill = (
        repo_root
        / "src"
        / "agentkit"
        / "assets"
        / "memory"
        / "skills"
        / "agentkit-memory"
        / "SKILL.md"
    ).read_text(encoding="utf-8")

    # No removed v2 concepts
    for forbidden in (
        "[organizer]",
        "agentkit memory organize",
        "commit-stage",
        "s-NNN",
        "l-NNN",
    ):
        assert forbidden not in readme, f"stale v2 reference in README.md: {forbidden}"
        assert forbidden not in skill, f"stale v2 reference in SKILL.md: {forbidden}"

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
