"""Regression tests for Slice 5 compactor follow-up issues (#270, #276, #278, #283)."""

from __future__ import annotations

import inspect
import subprocess
from pathlib import Path
from types import MappingProxyType
from typing import Any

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
    WriteLintConfig,
    append_item,
    drain_all,
    format_channel,
    init_v3_pool,
    load_routing,
    run_compactor,
    spawn_due_compactors,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    load_compactor_state,
    save_compactor_state,
)
from agentkit.memory._spawn import _compact_cmd
from tests.memory._compactor_mcp_client import (
    CompactorMcpClient,
    noop_compactor_runner,
)

_SLICE_LIMIT = "agentkit.memory._compactor_slice.MAX_INPUT_TOKENS"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _setup_hosts(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo_a = tmp_path / "repo_a"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo_a)], check=True)
    _git(repo_a, "config", "user.name", "host-a")
    _git(repo_a, "config", "user.email", "a@test")
    init_v3_pool(repo_a, Pool.SYNCED)
    _git(repo_a, "add", "-A")
    _git(repo_a, "commit", "-q", "-m", "init")
    branch = _git(repo_a, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo_a, "push", "-q", "-u", "origin", branch)

    repo_b = tmp_path / "repo_b"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo_b)], check=True)
    _git(repo_b, "config", "user.name", "host-b")
    _git(repo_b, "config", "user.email", "b@test")
    return bare, repo_a, repo_a, repo_b, repo_b


def _make_cfg(
    tmp_path: Path,
    synced: Path,
    *,
    tag: str = "b2",
    min_gap_minutes: float = 0.0,
    buffer_high: int = 1,
    patrol_interval_hours: float = 100.0,
) -> HostConfig:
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
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            buffer_high=buffer_high,
            patrol_interval_hours=patrol_interval_hours,
            min_gap_minutes=min_gap_minutes,
        ),
        custom_runners=MappingProxyType({}),
    )


def _write_host_toml(
    path: Path,
    *,
    synced: Path,
    state: Path,
    runner_py: Path,
    buffer_high: int = 20,
    min_gap_minutes: float = 10.0,
    patrol_interval_hours: float = 100.0,
) -> None:
    lines = [
        '[host]\nid = "cli-host"\ntag = "b2"\n',
        "[paths]",
        f'synced = "{synced}"',
        f'state_dir = "{state}"\n',
        f'[runners.stub]\nfile = "{runner_py}"\nfunc = "run"\n',
        '[profiles.ext]\nrunner = "stub"\nmodel = "m"\n',
        '[profiles.cmp]\nrunner = "stub"\nmodel = "m"\n',
        '[extractor]\nprofile = "ext"\n',
        "[compactor]",
        "enabled = true",
        'profile = "cmp"',
        f"buffer_high = {buffer_high}",
        f"min_gap_minutes = {min_gap_minutes}",
        f"patrol_interval_hours = {patrol_interval_hours}\n",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


@pytest.mark.parametrize("max_input_tokens", [3800, 3250])
def test_283_channel_wake_advances_aux_pages_without_repeating_page_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_input_tokens: int
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced)

    # Create many channels so auxiliary channel labels span multiple pages
    for idx in range(28):
        slug = f"topic-{idx:02d}"
        (synced / "v3" / "channels" / f"{slug}.md").write_text(
            format_channel(
                slug,
                f"Channel {idx:02d} description " + ("labelword " * 14),
                "matched",
                "2026-12-01",
                (),
                pool=Pool.SYNCED,
            ),
            encoding="utf-8",
        )

    item_ids: list[str] = []
    for i in range(6):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="b2",
            keywords=f"item-{i}, " + ("kw " * 8),
            summary=f"Summary {i} " + ("sum " * 8),
            sources=(f"repo:f{i}.md#L1#sha:0123456789a{i}",),
            body=f"Unique body marker ITEM_BODY_{i} " + ("detail " * 25),
            auto_commit=False,
        )
        item_ids.append(iid)

    (synced / "v3" / "channels" / "topic-00.md").write_text(
        format_channel(
            "topic-00",
            "Channel 00 target " + ("labelword " * 14),
            "matched",
            "1970-01-01",
            item_ids,
            pool=Pool.SYNCED,
        ),
        encoding="utf-8",
    )

    prompts: list[str] = []

    def _capture_runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        return noop_compactor_runner(req)

    monkeypatch.setattr(_SLICE_LIMIT, max_input_tokens)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="topic-00",
        runner_override={"fake": _capture_runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status in {"applied", "noop"}
    assert len(prompts) >= 3

    # Aux page 0 marker (`global` label line, sorted first) appears ONLY on page 0,
    # and `topic-00` label appears exactly once without repeating on later pages.
    pages_with_global_label = [i for i, p in enumerate(prompts) if "- global (" in p]
    assert pages_with_global_label == [0]
    pages_with_topic00_label = [i for i, p in enumerate(prompts) if "- topic-00 (" in p]
    assert len(pages_with_topic00_label) == 1

    # Every channel label appears exactly once across pages (none skipped or repeated)
    for idx in range(28):
        slug_marker = f"- topic-{idx:02d} ("
        seen_pages = [i for i, p in enumerate(prompts) if slug_marker in p]
        assert len(seen_pages) == 1, f"{slug_marker} seen on pages {seen_pages}"

    # Every primary item is seen exactly once across the wake
    for i in range(6):
        marker = f"ITEM_BODY_{i}"
        seen_on = [idx for idx, p in enumerate(prompts) if marker in p]
        assert len(seen_on) == 1, f"{marker} seen on pages {seen_on}"

    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["topic-00"]
        .checked_synced
        != "1970-01-01"
    )


def test_270_offline_host_still_compacts_locally_and_sync_failed_sets_last_run_at(
    tmp_path: Path,
) -> None:
    bare, _repo_a, _pool_a, repo_b, pool_b = _setup_hosts(tmp_path)
    cfg_b = _make_cfg(tmp_path, pool_b, min_gap_minutes=10.0, buffer_high=1)
    now = 1_700_000_000.0

    # Break remote URL on host B to simulate offline / unreachable remote
    _git(repo_b, "remote", "set-url", "origin", str(tmp_path / "unreachable.git"))

    iid, _ = append_item(
        pool_b,
        Pool.SYNCED,
        state_dir=cfg_b.paths.state_dir,
        host_tag="b2",
        keywords="offline",
        summary="Buffered while offline",
        sources=("repo:off.md#L1#sha:111111111111",),
        body="Should compact locally even when remote is unreachable.",
    )

    def _file_iid(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed offline item.")

    out = run_compactor(
        pool_b,
        None,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=cfg_b.paths.state_dir,
        mode="auto",
        runner_override={"fake": _file_iid},
        enforce_min_gap=True,
        auto_commit=True,
        auto_push=True,
        now_fn=lambda: now,
    )
    assert out.status == "applied"
    assert any("unreachable" in w or "fetch failed" in w for w in out.warnings)
    assert (
        iid
        in load_routing(pool_b, None, state_dir=cfg_b.paths.state_dir)
        .channels["global"]
        .synced_members
    )
    assert not (cfg_b.paths.state_dir / "sync" / "push-paused-synced.json").exists()
    st_after_off = load_compactor_state(cfg_b.paths.state_dir, Pool.SYNCED)
    assert st_after_off.last_run_at == now and st_after_off.last_sync_at == now

    # Restore remote URL and install a rejecting pre-receive hook (push_failed -> sync_failed)
    _git(repo_b, "remote", "set-url", "origin", str(bare))
    hook = bare / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho 'rejected' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    append_item(
        pool_b,
        Pool.SYNCED,
        state_dir=cfg_b.paths.state_dir,
        host_tag="b2",
        keywords="k1",
        summary="B1",
        sources=("repo:b1.md#L1#sha:aaaaaaaaaaaa",),
        body="B1 body.",
    )

    t_fail = now + 700.0
    res1 = run_compactor(
        cfg_b.paths.layout.synced,
        cfg_b.paths.layout.local,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=cfg_b.paths.state_dir,
        mode="auto",
        runner_override={"fake": noop_compactor_runner},
        auto_push=True,
        now_fn=lambda: t_fail,
    )
    assert res1.status == "sync_failed"
    assert (
        load_compactor_state(cfg_b.paths.state_dir, Pool.SYNCED).last_run_at == t_fail
    )

    # Retry 60s later is gated by min_gap_minutes instead of failing repeatedly
    res2 = run_compactor(
        cfg_b.paths.layout.synced,
        cfg_b.paths.layout.local,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=cfg_b.paths.state_dir,
        mode="auto",
        runner_override={"fake": noop_compactor_runner},
        auto_push=True,
        now_fn=lambda: t_fail + 60.0,
    )
    assert res2.status == "noop"


def test_276_detached_drain_all_auto_syncs_even_when_no_local_unit_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, repo_a, pool_a, repo_b, pool_b = _setup_hosts(tmp_path)
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"
    now = 1_700_000_000.0

    # Mark recent patrol so NO local compaction unit is due on host B
    save_compactor_state(state_b, Pool.SYNCED, CompactorState(last_patrol_at=now))

    # Host A pushes a new item; Host B commits 1 local item (below buffer_high=20)
    id_a, _ = append_item(
        pool_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="remote",
        summary="Remote item",
        sources=("repo:r.md#L1#sha:aaaaaaaaaaaa",),
        body="Remote item body.",
    )
    _git(repo_a, "push", "-q")
    id_b, _ = append_item(
        pool_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="local-b",
        summary="Local synced item",
        sources=("repo:b.md#L1#sha:bbbbbbbbbbbb",),
        body="Local synced body.",
    )

    runner_py = tmp_path / "stub.py"
    runner_py.write_text(
        "import json\nfrom agentkit.memory import OrganizerResult\n"
        'def run(req):\n    return OrganizerResult(reply=json.dumps({"operations": []}))\n',
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    _write_host_toml(
        host_toml,
        synced=pool_b,
        state=state_b,
        runner_py=runner_py,
        buffer_high=20,
        min_gap_minutes=10.0,
        patrol_interval_hours=100.0,
    )

    spawned_cmds: list[list[str]] = []

    def _capture_spawn(
        pool: Pool,
        state_dir: Path,
        *,
        host_config: Path | None = None,
        auto_push: bool = False,
    ) -> int:
        spawned_cmds.append(
            _compact_cmd(pool, state_dir, host_config=host_config, auto_push=auto_push)
        )
        return 5151

    monkeypatch.setattr(
        "agentkit.memory._compactor_due._spawn_compactor", _capture_spawn
    )
    summary = drain_all(state_b, host_config=host_toml, spawn=True, now=now)
    assert summary["compactor"]["synced"]["status"] == "spawned"
    assert summary["compactor"]["synced"]["unit_kind"] == "sync"
    assert len(spawned_cmds) == 1
    assert "--push" in spawned_cmds[0]

    # Execute the spawned CLI command verbatim: pulls id_a and pushes id_b
    cli_args = spawned_cmds[0][4:]
    assert cli_main(cli_args) == 0
    assert (pool_b / "v3" / "items" / f"{id_a}.md").exists()
    assert _git(repo_b, "rev-parse", "HEAD") == _git(repo_b, "rev-parse", "@{u}")
    assert (pool_b / "v3" / "items" / f"{id_b}.md").exists()
    assert load_compactor_state(state_b, Pool.SYNCED).last_sync_at > 0.0

    # Within min_gap_minutes, detached drain_all does NOT respawn an idle sync worker
    recent_sync = load_compactor_state(state_b, Pool.SYNCED).last_sync_at
    summary2 = drain_all(
        state_b, host_config=host_toml, spawn=True, now=recent_sync + 60.0
    )
    assert summary2["compactor"]["synced"]["status"] == "noop"
    assert len(spawned_cmds) == 1


def test_278_spawn_due_compactors_rejects_in_memory_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced)

    assert "config" not in inspect.signature(spawn_due_compactors).parameters
    monkeypatch.setattr(
        "agentkit.memory._compactor_due._spawn_compactor",
        lambda *a, **kw: pytest.fail("must not spawn with in-memory config"),
    )
    fn: Any = spawn_due_compactors
    with pytest.raises(TypeError):
        fn(cfg.paths.state_dir, config=cfg)


def test_review_fixes_positional_state_timeout_aux_stability_and_sync_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_pos = CompactorState(10.0, 20.0)
    assert (st_pos.last_run_at, st_pos.last_patrol_at, st_pos.last_sync_at) == (
        10.0,
        20.0,
        0.0,
    )

    # I06: Git timeout in has_upstream_remote returns False instead of crashing
    _, _, _, _, pool_b = _setup_hosts(tmp_path)
    from agentkit.memory._sync_git import has_upstream_remote

    def _timeout_git(*_a: object, **_kw: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=30.0)

    monkeypatch.setattr("agentkit.memory._git_commit._run_git", _timeout_git)
    assert has_upstream_remote(pool_b) is False
    monkeypatch.undo()

    # I07: Unevenly sized primary items (large first, tiny rest) never skip aux lines
    synced = tmp_path / "synced_i07"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced)
    for idx in range(24):
        slug = f"ch-{idx:02d}"
        (synced / "v3" / "channels" / f"{slug}.md").write_text(
            format_channel(
                slug,
                f"Channel {idx:02d} " + ("auxdesc " * 14),
                "matched",
                "2026-12-01",
                (),
                pool=Pool.SYNCED,
            ),
            encoding="utf-8",
        )
    ids: list[str] = []
    for i, reps in enumerate((60, 2, 2, 2)):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="b2",
            keywords=f"k{i}",
            summary=f"S{i}",
            sources=(f"repo:f{i}.md#L1#sha:0123456789a{i}",),
            body=f"MARK_{i} " + ("w " * reps),
            auto_commit=False,
        )
        ids.append(iid)
    (synced / "v3" / "channels" / "ch-00.md").write_text(
        format_channel(
            "ch-00", "Target", "matched", "1970-01-01", ids, pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    prompts: list[str] = []

    def _capture_i07(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        return noop_compactor_runner(req)

    monkeypatch.setattr(_SLICE_LIMIT, 3400)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="ch-00",
        runner_override={"fake": _capture_i07},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status in {"applied", "noop"}
    assert len(prompts) >= 3
    for idx in range(24):
        marker = f"- ch-{idx:02d} ("
        seen = [i for i, p in enumerate(prompts) if marker in p]
        assert len(seen) == 1, f"{marker} seen on pages {seen}"

    # I22: Active sync_cooldown suppresses BOTH pre-sync and post-sync
    cfg_b = _make_cfg(tmp_path, pool_b, min_gap_minutes=10.0, buffer_high=1)
    now = 1_700_000_500.0
    save_compactor_state(
        cfg_b.paths.state_dir, Pool.SYNCED, CompactorState(last_sync_at=now - 60.0)
    )
    iid_cd, _ = append_item(
        pool_b,
        Pool.SYNCED,
        state_dir=cfg_b.paths.state_dir,
        host_tag="b2",
        keywords="cd",
        summary="Cooldown item",
        sources=("repo:cd.md#L1#sha:cccccccccccc",),
        body="Compacts locally during sync cooldown without remote sync calls.",
    )
    sync_calls: list[bool] = []
    monkeypatch.setattr(
        "agentkit.memory._compactor.sync_synced_pool",
        lambda *_a, **kw: sync_calls.append(bool(kw.get("auto_push"))),
    )

    def _file_cd(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": iid_cd, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed cooldown item.")

    out_cd = run_compactor(
        pool_b,
        None,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=cfg_b.paths.state_dir,
        mode="auto",
        runner_override={"fake": _file_cd},
        enforce_min_gap=True,
        auto_commit=True,
        auto_push=True,
        now_fn=lambda: now,
    )
    assert out_cd.status == "applied"
    assert sync_calls == []
