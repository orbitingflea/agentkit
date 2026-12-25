"""Behavioral tests for v3 two-wave pagination and batch merging in `agentkit.memory.helper_plugin`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from agentkit.memory import (
    Pool,
    format_channel,
    format_item,
    init_v3_pool,
    load_session_context,
)
from agentkit.memory.helper_plugin import handle, requests
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    local_id,
    synced_id,
    write_paths_config,
)

SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "alpha, beta",
    summary: str = "Example summary",
) -> Path:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(
        format_item(
            item_id,
            keywords,
            summary,
            [SRC],
            "Durable fact.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
        encoding="utf-8",
    )
    return path


def _write_channel(
    pool_root: Path,
    slug: str,
    label: str,
    members: list[str],
    *,
    scan: str = "matched",
) -> None:
    pool = Pool.SYNCED if not members or members[0].startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    scan_lit = "always" if scan == "always" else "matched"
    (pool_root / "v3" / "channels" / f"{slug}.md").write_text(
        format_channel(slug, label, scan_lit, "2026-12-13", members, pool=pool),
        encoding="utf-8",
    )


def _ok_record(reply: str, *, duration_ms: int = 500) -> SimpleNamespace:
    return SimpleNamespace(
        status="ok",
        reply=reply,
        error_kind=None,
        error_message="",
        duration_ms=duration_ms,
        usage=SimpleNamespace(
            input_tokens=100,
            cache_read_tokens=8000,
            cache_write_tokens=0,
            output_tokens=25,
            context_tokens=8100,
        ),
    )


def test_requests_builds_wave0_root_and_global_without_already_injected(
    tmp_path: Path,
) -> None:
    cfg, synced, local, _ = write_paths_config(tmp_path)
    s1, s2, s3, l1 = synced_id(1), synced_id(2), synced_id(3), local_id(1)
    _write_item(synced, s1, summary="Global rule")
    _write_item(synced, s2, summary="Backend rule")
    _write_item(synced, s3, summary="Fresh buffered synced")
    _write_item(local, l1, summary="Fresh buffered local")
    _write_channel(synced, "global", "Global rules", [s1], scan="always")
    _write_channel(synced, "backend", "Backend services and APIs", [s2], scan="matched")

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-wave0",
            "cwd": str(tmp_path),
            "prompt": "Debug API",
        },
    )
    reqs = requests(
        SelectorCtx(events=events, cursor=None, options={"host_config": str(cfg)})
    )
    assert [r.key for r in reqs] == ["root", "global"]

    root_req, global_req = reqs
    assert root_req.system_prompt is not None
    assert "- backend: Backend services and APIs" in root_req.system_prompt
    assert s2 not in root_req.system_prompt
    assert f"- {s3} [new 2026-12-13]" in root_req.system_prompt
    assert f"- {l1} [new 2026-12-13]" in root_req.system_prompt
    assert s3 not in root_req.prompt
    assert l1 not in root_req.prompt

    assert global_req.system_prompt is not None
    assert f"- {s1} [2026-12-13]" in global_req.system_prompt


def test_handle_merges_wave_batch_results_fairly_without_pool_bias(
    tmp_path: Path,
) -> None:
    cfg, synced, local, state_dir = write_paths_config(tmp_path)
    s1, s2, l1 = synced_id(1), synced_id(2), local_id(1)
    _write_item(synced, s1, summary="S1")
    _write_item(synced, s2, summary="S2")
    _write_item(local, l1, summary="L1")
    _write_channel(synced, "global", "Global rules", [s1, s2], scan="always")

    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-batch",
                "launch": "t3-thread",
                "cwd": str(tmp_path),
                "prompt": "Batch",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
        final_round=True,
    )
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    batch = (
        BatchResult("global", _ok_record(json.dumps({"picks": [[s1, 2], [s2, 1]]}))),
        BatchResult("root", _ok_record(json.dumps({"picks": [[l1, 3]]}))),
    )
    posts = handle(ctx, batch)
    assert len(posts) == 1
    assert posts[0].text.index(l1) < posts[0].text.index(s1)
    assert s2 not in posts[0].text
    posts[0].on_delivered()
    assert load_session_context("sess-batch", state_dir=state_dir).injected == (
        l1,
        s1,
    )
