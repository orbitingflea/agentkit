"""Builders that several memory tests share."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    FileOp,
    HostConfig,
    HostIdentity,
    HostPaths,
    Pool,
    PublishRequest,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    encode_base32,
    format_channel,
    format_item,
    init_v3_pool,
    mint_repo_source,
    publish,
)
from agentkit.memory._compactor import CompactorMode, CompactorOutcome, run_compactor
from agentkit.memory._publish import PublishResult
from agentkit.memory._routing import Channel, ChannelScan, PoolRouting
from agentkit.memory.helper_plugin import handle
from tests.memory._compactor_mcp_client import mcp_test_env


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` without inherited GIT_ settings, except the config choice."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
        or name in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM")
    }
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "test")
    git(repo, "config", "user.email", "t@test")


def init_git_pool(path: Path, pool: Pool) -> Path:
    init_git_repo(path)
    init_v3_pool(path, pool)
    git(path, "add", "v3")
    git(path, "commit", "-qm", "init v3")
    return path


def init_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Return a bare remote with a synced pool, and two clones of it."""
    bare = tmp_path / "remote.git"
    bare.mkdir(parents=True)
    git(bare, "init", "--bare", "-q", "-b", "v3")
    host_a, host_b = tmp_path / "host-a", tmp_path / "host-b"
    git(tmp_path, "clone", "-q", str(bare), str(host_a))
    git(host_a, "config", "user.name", "Host A")
    git(host_a, "config", "user.email", "a@test")
    init_v3_pool(host_a, Pool.SYNCED, checked_date="2026-12-15")
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", "init v3")
    git(host_a, "push", "-q", "-u", "origin", "v3")
    git(tmp_path, "clone", "-q", str(bare), str(host_b))
    git(host_b, "config", "user.name", "Host B")
    git(host_b, "config", "user.email", "b@test")
    return bare, host_a, host_b


FAKE_SEAT = SeatProfile("s", "fake", "m", "high")
SMALL_DRAWERS: dict[str, Any] = {
    "drawer_soft_min": 2,
    "drawer_soft_max": 5,
    "buffer_batch_size": 10,
    "patrol_interval_hours": 4.0,
}


def host_config(
    state_dir: Path,
    *,
    synced: Path | None = None,
    local: Path | None = None,
    sources: SourcesConfig | None = None,
    tag: str = "a1",
    seat: SeatProfile = FAKE_SEAT,
    extractor: Mapping[str, Any] = MappingProxyType({}),
    write_lint: WriteLintConfig | None = None,
    compactor: Mapping[str, Any] | None = None,
    custom_runners: Mapping[str, Any] | None = None,
) -> HostConfig:
    """A host that runs on ``seat``; ``compactor=None`` turns the compactor off.

    The compactor's profile has its own name, so a test can tell the two apart.
    """
    extract: dict[str, Any] = {"profile": seat, "idle_fallback_seconds": 0.0}
    compact: dict[str, Any] = {
        "enabled": True,
        "profile": replace(seat, name="compactor"),
    }
    return HostConfig(
        host=HostIdentity(id=f"host-{tag}", tag=tag),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=state_dir,
            sources=sources or SourcesConfig(),
        ),
        extractor=ExtractorConfig(**{**extract, **extractor}),
        write_lint=write_lint or WriteLintConfig(enabled=False),
        compactor=(
            CompactorConfig()
            if compactor is None
            else CompactorConfig(**{**compact, **compactor})
        ),
        custom_runners=MappingProxyType(dict(custom_runners or {})),
    )


def make_src(repo: Path, rel: str, text: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return mint_repo_source(rel, 1, len(text.splitlines()), text)


def write_user_turn(path: Path, text: str) -> Path:
    """Write a transcript with one user message."""
    row = {"role": "user", "ts": "2026-12-13T10:00:00Z", "content": text}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def write_transcript(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in lines) + "\n",
        encoding="utf-8",
    )
    return path


def synced_id(n: int) -> str:
    return f"s-03k9ma1{encode_base32(n, 4)}"


def local_id(n: int) -> str:
    return f"l-03k9ma1{encode_base32(n, 4)}"


def make_ids(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-03k9ma1{encode_base32(i, 4)}" for i in range(count))


def pool_routing(
    *,
    channels: dict[str, Channel],
    buffer_ids: tuple[str, ...] = (),
) -> PoolRouting:
    item_ids = tuple(
        sorted({*buffer_ids, *(m for ch in channels.values() for m in ch.members)})
    )
    return PoolRouting(
        pool=Pool.SYNCED,
        root=Path("/tmp/fake-synced"),
        item_ids=item_ids,
        channels=channels,
        buffer_ids=buffer_ids,
        conflicts=(),
        redirects=(),
    )


def write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "kw",
    summary: str = "Summary",
    body: str = "Body text.",
    as_of: str = "2026-12-13",
    source: str = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab",
) -> tuple[Path, str]:
    init_v3_pool(pool_root, Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL)
    raw = format_item(
        item_id,
        keywords,
        summary,
        [source],
        body,
        as_of=as_of,
        recorded_at="2026-12-13T20:15:00Z",
    )
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(raw, encoding="utf-8")
    return path, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_channel(
    pool_root: Path,
    slug: str,
    label: str,
    members: list[str],
    *,
    pool: Pool = Pool.SYNCED,
    scan: ChannelScan = "matched",
) -> None:
    init_v3_pool(pool_root, pool)
    (pool_root / "v3" / "channels" / f"{slug}.md").write_text(
        format_channel(slug, label, scan, "2026-12-13", members, pool=pool),
        encoding="utf-8",
    )


def write_paths_config(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Write a host.toml with both pools. Return it, the pools and the state folder."""
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nlocal = "{local}"\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    return cfg, synced, local, state


_STUB_COMPACTOR = """\
import json, os, subprocess
from agentkit.memory import OrganizerResult

def run(req):
    call = {{"name": "apply_operations", "arguments": {{"operations": {operations!r}}}}}
    msgs = [
        {{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{}}}},
        {{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": call}},
    ]
    subprocess.run(
        list(req.mcp_server.command),
        input="".join(json.dumps(m) + "\\n" for m in msgs).encode("utf-8"),
        capture_output=True,
        check=True,
        env={{**os.environ, "PYTHONPATH": {pythonpath!r}}},
    )
    return OrganizerResult(reply="Done.")
"""


def write_stub_host(
    folder: Path,
    *,
    synced: Path,
    state: Path,
    local: Path | None = None,
    operations: Sequence[dict[str, Any]] = (),
) -> Path:
    """Write a host.toml whose compactor sends ``operations`` to the memory server."""
    runner = folder / "stub.py"
    runner.write_text(
        _STUB_COMPACTOR.format(
            operations=list(operations), pythonpath=mcp_test_env()["PYTHONPATH"]
        ),
        encoding="utf-8",
    )
    paths = f'state_dir = "{state}"\nsynced = "{synced}"\n'
    if local is not None:
        paths += f'local = "{local}"\n'
    host_toml = folder / "host.toml"
    host_toml.write_text(
        f"""\
[host]
id = "cli-test"
tag = "a1"
[paths]
{paths}
[runners.stub]
file = "{runner}"
func = "run"
[profiles.stub]
runner = "stub"
model = "m"
[extractor]
profile = "stub"
[compactor]
enabled = true
profile = "stub"
buffer_high = 1
min_gap_minutes = 0
patrol_interval_hours = 100
""",
        encoding="utf-8",
    )
    return host_toml


class SelectorCtx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]
    max_input_tokens: int | None = None
    delivered_receipts: tuple[str, ...] = ()
    final_round: bool = False


class BatchResult(NamedTuple):
    key: str
    record: Any


def ok_record(reply: str) -> SimpleNamespace:
    return SimpleNamespace(
        status="ok",
        reply=reply,
        error_kind=None,
        error_message="",
        duration_ms=500,
        usage=SimpleNamespace(
            input_tokens=100,
            cache_read_tokens=8000,
            cache_write_tokens=0,
            output_tokens=25,
            context_tokens=8100,
        ),
    )


def err_record(kind: str = "timed_out", msg: str = "err") -> SimpleNamespace:
    return SimpleNamespace(
        status="error",
        reply=None,
        error_kind=kind,
        error_message=msg,
        duration_ms=50,
        usage=SimpleNamespace(),
    )


def handle_checked(
    ctx: Any, results: Sequence[Any], grades: Mapping[str, int] | None = None
) -> Any:
    """Handle one scan wave and the check wave, which grades each note 8 by default."""
    out = handle(ctx, results)
    if getattr(out, "agentkit_helper_control", None) != "more_requests":
        return out
    checks = []
    for check in out.requests:
        assert (check.key.split("#")[0], check.launch) == ("check", "check")
        notes = check.prompt.partition("# Notes\n")[2]
        reply = {
            item_id: ["edit the file", (grades or {}).get(item_id, 8)]
            for item_id in re.findall(r"^- (\S+) \[", notes, re.MULTILINE)
        }
        checks.append(BatchResult(check.key, ok_record(json.dumps(reply))))
    return handle(ctx._replace(final_round=True), checks)


append_a1 = functools.partial(append_item, host_tag="a1")
append_nocommit = functools.partial(append_item, host_tag="a1", auto_commit=False)


def put(
    pool: Pool,
    pool_root: Path,
    state_dir: Path,
    *ops: FileOp,
    **kw: Any,
) -> PublishResult:
    return publish(
        PublishRequest(
            pool=pool,
            pool_root=pool_root,
            state_dir=state_dir,
            ops=ops,
            auto_commit=False,
            **kw,
        )
    )


def compact(
    synced: Path | None,
    local: Path | None = None,
    *,
    config: HostConfig,
    pool: Pool = Pool.SYNCED,
    mode: CompactorMode = "flush",
    state_dir: Path | None = None,
    **kw: Any,
) -> CompactorOutcome:
    return run_compactor(
        synced,
        local,
        pool=pool,
        config=config,
        state_dir=config.paths.state_dir if state_dir is None else state_dir,
        mode=mode,
        **kw,
    )


def seed_alpha_pool(
    tmp_path: Path, cfg: HostConfig, *, checked_date: str = "1970-01-01"
) -> tuple[Path, str, str]:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    i1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="k1",
        summary="Item 1",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body 1.",
    )
    i2, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="k2",
        summary="Item 2",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Body 2.",
    )
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha", "Alpha", "matched", checked_date, (i1,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    return synced, i1, i2
