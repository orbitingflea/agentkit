"""Behavioral tests for v3 request pagination and batch merging in `agentkit.memory.helper_plugin`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.memory import (
    Pool,
    load_session_context,
)
from agentkit.memory.helper_plugin import handle, requests
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    handle_checked,
    local_id,
    synced_id,
    write_channel,
    write_item,
    write_paths_config,
)
from tests.memory._support import ok_record as _ok_record

SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "alpha, beta",
    summary: str = "Example summary",
) -> Path:
    return write_item(
        pool_root,
        item_id,
        keywords=keywords,
        summary=summary,
        body="Durable fact.",
        source=SRC,
    )[0]


def _write_channel(
    pool_root: Path,
    slug: str,
    label: str,
    members: list[str],
    *,
    scan: str = "matched",
) -> None:
    pool = Pool.SYNCED if not members or members[0].startswith("s-") else Pool.LOCAL
    write_channel(
        pool_root,
        slug,
        label,
        members,
        pool=pool,
        scan="always" if scan == "always" else "matched",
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


def test_handle_orders_the_cards_of_all_pools_by_grade(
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
    )
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    batch = (
        BatchResult("global", _ok_record(json.dumps({"picks": [s1, s2]}))),
        BatchResult("root", _ok_record(json.dumps({"picks": [l1]}))),
    )
    posts = handle_checked(ctx, batch, {l1: 9, s1: 3, s2: 2})
    assert len(posts) == 1
    assert posts[0].text.index(l1) < posts[0].text.index(s1)
    assert s2 not in posts[0].text
    posts[0].on_delivered()
    assert load_session_context("sess-batch", state_dir=state_dir).injected == (
        l1,
        s1,
    )


@pytest.mark.parametrize(
    ("options", "opened", "warns"),
    [
        ({}, 12, False),
        ({"max_channels": 16}, 16, False),
        ({"max_channels": 4}, 4, False),
        ({"max_channels": 0}, 0, False),
        ({"max_channels": 17}, 12, True),
        ({"max_channels": "4"}, 12, True),
    ],
)
def test_handle_opens_the_best_ranked_channels_up_to_max_channels(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    options: dict[str, object],
    opened: int,
    warns: bool,
) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    buffered = synced_id(1)
    _write_item(synced, buffered)
    slugs = [f"chan-{n:02}" for n in range(18)]
    for n, slug in enumerate(slugs):
        member = synced_id(100 + n)
        _write_item(synced, member)
        _write_channel(synced, slug, f"Channel {n}", [member])
    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-rank",
                "cwd": str(tmp_path),
                "prompt": "Rank",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg), **options},
    )
    (root,) = requests(ctx)
    assert "rank the 16 channels" in (root.system_prompt or "")
    ranked = slugs[::-1][:16]
    reply = json.dumps({"channels": ranked, "picks": [buffered]})
    more = handle(ctx, (BatchResult("root", _ok_record(reply)),))
    expected = [f"channel:{slug}" for slug in ranked[:opened]] or ["check"]
    assert [r.key for r in more.requests] == expected
    assert ("max_channels must be an integer" in caplog.text) == warns
