"""Regression tests for Slice 5 CLI, stats, detached drain, and scheduled auto-sync findings."""

from __future__ import annotations

import datetime
import json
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
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    append_item,
    compute_stats,
    drain_all,
    format_channel,
    init_v3_pool,
    run_compactor,
    sync_synced_pool,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._locks import _LOCKS_DIRNAME, _trylock_run, _unlock_and_unlink
from tests.memory._compactor_mcp_client import mcp_test_env, noop_compactor_runner


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _write_host_toml(
    path: Path,
    *,
    synced: Path | None,
    local: Path | None,
    state: Path,
    runner_py: Path,
) -> None:
    lines = [
        '[host]\nid = "cli-test"\ntag = "a1"\n',
        "[paths]",
        f'state_dir = "{state}"',
    ]
    if synced is not None:
        lines.append(f'synced = "{synced}"')
    if local is not None:
        lines.append(f'local = "{local}"')
    lines.extend(
        [
            f'\n[runners.stub]\nfile = "{runner_py}"\nfunc = "run"\n',
            '[profiles.ext]\nrunner = "stub"\nmodel = "m"\n',
            '[profiles.cmp]\nrunner = "stub"\nmodel = "m"\n',
            '[extractor]\nprofile = "ext"\n',
            (
                '[compactor]\nenabled = true\nprofile = "cmp"\nbuffer_high = 1\n'
                "min_gap_minutes = 0\npatrol_interval_hours = 100\n"
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_i02_compact_channel_targets_only_matching_pool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    (local / "v3" / "channels" / "workstation.md").write_text(
        format_channel(
            "workstation", "Local box", "matched", "2026-12-01", (), pool=Pool.LOCAL
        ),
        encoding="utf-8",
    )
    runner_py = tmp_path / "stub.py"
    src_dir = mcp_test_env()["PYTHONPATH"]
    runner_py.write_text(
        "import json, os, subprocess\n"
        "from agentkit.memory import OrganizerResult\n"
        "def run(req):\n"
        "    msgs = [\n"
        '        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},\n'
        '        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "apply_operations", "arguments": {"operations": []}}},\n'
        "    ]\n"
        '    payload = "".join(json.dumps(m) + "\\n" for m in msgs).encode("utf-8")\n'
        f'    env = {{**os.environ, "PYTHONPATH": {src_dir!r}}}\n'
        "    subprocess.run(list(req.mcp_server.command), input=payload, capture_output=True, check=True, env=env)\n"
        '    return OrganizerResult(reply="No changes needed.")\n',
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    _write_host_toml(
        host_toml, synced=synced, local=local, state=state, runner_py=runner_py
    )

    rc = cli_main(
        ["compact", "--host", str(host_toml), "--channel", "workstation", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert [r["pool"] for r in payload["results"]] == ["local"]

    rc_missing = cli_main(
        ["compact", "--host", str(host_toml), "--channel", "nonexistent", "--json"]
    )
    assert rc_missing != 0
    capsys.readouterr()


def test_i17_i27_supervisor_note1_presync_noop_push_and_fail_loud(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    host_a, host_b = tmp_path / "host_a", tmp_path / "host_b"
    subprocess.run(["git", "clone", "-q", str(bare), str(host_a)], check=True)
    _git(host_a, "config", "user.name", "a")
    _git(host_a, "config", "user.email", "a@t")
    init_v3_pool(host_a, Pool.SYNCED)
    _git(host_a, "add", "-A")
    _git(host_a, "commit", "-q", "-m", "init")
    branch = _git(host_a, "rev-parse", "--abbrev-ref", "HEAD")
    _git(host_a, "push", "-q", "-u", "origin", branch)

    subprocess.run(["git", "clone", "-q", str(bare), str(host_b)], check=True)
    _git(host_b, "config", "user.name", "b")
    _git(host_b, "config", "user.email", "b@t")
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"

    # Host A pushes a new item to upstream; Host B has a previously committed local item
    id_a, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="upstream",
        summary="Upstream item",
        sources=("repo:u.md#L1#sha:aaaaaaaaaaaa",),
        body="Upstream body.",
    )
    _git(host_a, "push", "-q")

    id_b, _ = append_item(
        host_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="localcommit",
        summary="Already committed locally",
        sources=("repo:l.md#L1#sha:bbbbbbbbbbbb",),
        body="Local committed body.",
    )

    seat = SeatProfile(name="cmp", runner="fake", model="m")
    cfg_b = HostConfig(
        host=HostIdentity(id="host-b", tag="b2"),
        paths=HostPaths(
            layout=StoreLayout(synced=host_b),
            state_dir=state_b,
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            buffer_high=10,
            patrol_interval_hours=100.0,
            min_gap_minutes=0.0,
        ),
        custom_runners=MappingProxyType({}),
    )

    # I17 + Note 1: Even when compaction makes no edits, compact --push pre-syncs id_a AND pushes id_b!
    seen_prompt = ""

    def _noop_runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal seen_prompt
        seen_prompt = req.prompt
        return noop_compactor_runner(req)

    out = run_compactor(
        host_b,
        None,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=state_b,
        mode="flush",
        runner_override={"fake": _noop_runner},
        enforce_min_gap=False,
        auto_push=True,
    )
    assert out.status == "noop"
    # Pre-sync pulled id_a BEFORE compaction ran!
    assert id_a in seen_prompt
    assert _git(host_b, "rev-parse", "HEAD") == _git(host_b, "rev-parse", "@{u}")
    assert (host_b / "v3" / "items" / f"{id_b}.md").exists()

    # Auto-mode compactor with auto_push pulls new remote commits & pushes
    assert sync_synced_pool(host_a, state_dir=state_a).status == "fast_forwarded"
    id_a2, _ = append_item(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="upstream2",
        summary="Upstream item 2",
        sources=("repo:u2.md#L1#sha:cccccccccccc",),
        body="Upstream body 2.",
    )
    _git(host_a, "push", "-q")
    due_res = run_compactor(
        host_b,
        None,
        pool=Pool.SYNCED,
        config=cfg_b,
        state_dir=state_b,
        mode="auto",
        runner_override={"fake": _noop_runner},
        auto_push=True,
    )
    assert due_res.status in {"applied", "noop"}
    assert (host_b / "v3" / "items" / f"{id_a2}.md").exists()

    # I27: When push fails (push_paused), compact --push returns sync_failed, ok=false, rc=1
    hook = bare / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho 'gate blocked' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    append_item(
        host_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="unpushed",
        summary="Needs push",
        sources=("repo:p.md#L1#sha:dddddddddddd",),
        body="Should fail loud on push.",
    )
    runner_py = tmp_path / "stub2.py"
    src_dir = mcp_test_env()["PYTHONPATH"]
    runner_py.write_text(
        "import json, os, subprocess\n"
        "from agentkit.memory import OrganizerResult\n"
        "def run(req):\n"
        "    msgs = [\n"
        '        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},\n'
        '        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "apply_operations", "arguments": {"operations": []}}},\n'
        "    ]\n"
        '    payload = "".join(json.dumps(m) + "\\n" for m in msgs).encode("utf-8")\n'
        f'    env = {{**os.environ, "PYTHONPATH": {src_dir!r}}}\n'
        "    subprocess.run(list(req.mcp_server.command), input=payload, capture_output=True, check=True, env=env)\n"
        '    return OrganizerResult(reply="No changes needed.")\n',
        encoding="utf-8",
    )
    host_toml = tmp_path / "host_b.toml"
    _write_host_toml(
        host_toml, synced=host_b, local=None, state=state_b, runner_py=runner_py
    )
    rc_fail = cli_main(
        ["compact", "--host", str(host_toml), "--mode", "auto", "--push", "--json"]
    )
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["ok"] is False
    assert out_fail["results"][0]["status"] == "sync_failed"


def test_i38_drain_all_spawns_detached_compactor_and_respects_busy_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="buf",
        summary="Buffered",
        sources=("repo:b.md#L1#sha:111111111111",),
        body="Trigger flush.",
    )
    runner_py = tmp_path / "stub.py"
    runner_py.write_text(
        "def run(req):\n    raise AssertionError('must not run inline when spawn=True')\n",
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    _write_host_toml(
        host_toml, synced=synced, local=None, state=state, runner_py=runner_py
    )

    spawned_calls: list[tuple[Pool, bool]] = []

    def _fake_spawn(
        pool: Pool,
        state_dir: Path,
        *,
        host_config: Path | None = None,
        auto_push: bool = False,
    ) -> int:
        spawned_calls.append((pool, auto_push))
        return 4242

    monkeypatch.setattr("agentkit.memory._compactor_due._spawn_compactor", _fake_spawn)
    summary = drain_all(state, host_config=host_toml, spawn=True)
    assert summary["compactor"]["synced"]["status"] == "spawned"
    assert summary["compactor"]["synced"]["pid"] == 4242
    assert spawned_calls == [(Pool.SYNCED, True)]

    # Holding compactor-synced.lock makes drain_all report busy without spawning
    locks_dir = state / _LOCKS_DIRNAME
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / "compactor-synced.lock"
    fd = _trylock_run(lock_path)
    assert fd is not None
    try:
        summary_busy = drain_all(state, host_config=host_toml, spawn=True)
        assert summary_busy["compactor"]["synced"]["status"] == "busy"
        assert len(spawned_calls) == 1
    finally:
        _unlock_and_unlink(lock_path, fd)


def test_i21_i32_i33_i36_stats_pool_filter_errors_and_default_host_state_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    state.mkdir()

    now_dt = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    ts = (now_dt - datetime.timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    s_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s",
        summary="Synced",
        sources=("repo:s.md#L1#sha:111111111111",),
        body="Synced body.",
        recorded_at=ts,
    )
    l_id, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l",
        summary="Local",
        sources=("repo:l.md#L1#sha:222222222222",),
        body="Local body.",
        recorded_at=ts,
    )
    (state / "telemetry.jsonl").write_text(
        json.dumps({"ts": ts, "session": "s1", "pool": "synced", "id": s_id})
        + "\n"
        + json.dumps({"ts": ts, "session": "s1", "pool": "local", "id": l_id})
        + "\n",
        encoding="utf-8",
    )
    (state / "compactor.jsonl").write_text(
        json.dumps(
            {"ts": ts, "pool": "synced", "buffer_processed": 3, "deleted_count": 1}
        )
        + "\n"
        + json.dumps(
            {"ts": ts, "pool": "local", "buffer_processed": 5, "deleted_count": 4}
        )
        + "\n",
        encoding="utf-8",
    )

    # I21: Pool filter isolates recall & maintenance counts to requested pool
    st_s = compute_stats(
        synced, local, state_dir=state, pools=(Pool.SYNCED,), now=now_dt.timestamp()
    )
    assert st_s["recall"]["reads_total"] == 1
    assert st_s["recall"]["buffer_processed"] == 3
    assert st_s["maintenance"]["retired_count"] == 1
    assert list(st_s["pools"].keys()) == ["synced"]

    # I36: CLI stats --synced without --host uses default host.toml's state_dir!
    xdg_cfg = tmp_path / "xdg_config"
    (xdg_cfg / "agentkit-memory").mkdir(parents=True)
    (xdg_cfg / "agentkit-memory" / "host.toml").write_text(
        f'[host]\nid = "h"\ntag = "a1"\n[paths]\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
    rc = cli_main(["stats", "--synced", str(synced), "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["recall"]["reads_total"] == 2

    # I32: Explicitly requested unconfigured pool fails loud
    with pytest.raises(ValidationError, match="not configured"):
        compute_stats(synced, None, state_dir=state, pools=(Pool.LOCAL,))

    # I32 + I33: Corrupt store / malformed item fails loud instead of reporting 0 conflicts
    (synced / "v3" / "channels" / "global.md").unlink()
    with pytest.raises(ValidationError):
        compute_stats(synced, None, state_dir=state)


def test_cli_stats_honors_host_compactor_drawer_soft_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    ids = [
        append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords=f"k{i}",
            summary=f"s{i}",
            sources=[f"repo:a.py#L{i}#sha:{i:012x}"],
            body=f"body {i}",
            allow_legacy_sources=True,
            auto_commit=False,
        )[0]
        for i in range(1, 4)
    ]
    (synced / "v3" / "channels" / "big.md").write_text(
        format_channel("big", "Big.", "matched", "2026-12-14", ids),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "small.md").write_text(
        format_channel("small", "Small.", "matched", "2026-12-14", ids[:1]),
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        f'[host]\nid = "h"\ntag = "a1"\n'
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n'
        f'[profiles.p]\nrunner = "claude"\nmodel = "m"\n'
        f'[extractor]\nprofile = "p"\n'
        f'[compactor]\nenabled = true\nprofile = "p"\ndrawer_soft_min = 2\ndrawer_soft_max = 2\n',
        encoding="utf-8",
    )
    rc = cli_main(["stats", "--host", str(host_toml), "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["pools"]["synced"]["oversized_channels"] == ["big"]
    assert parsed["pools"]["synced"]["undersized_channels"] == ["small"]
