from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import T3SessionCursor, T3SessionTarget
from agentkit.agent._proc import ProcOutcome
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerResult,
    Pool,
    SeatProfile,
    StoreLayout,
    WriteLintConfig,
    init_v3_pool,
    resolve_source,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    load_bookmark,
    record_request,
    target_key,
)
from agentkit.memory._drain import _drain_transcript


def _make_config(local_root: Path, state_dir: Path) -> HostConfig:
    seat = SeatProfile(name="fake", runner="fake", model="fake")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="ab"),
        paths=HostPaths(
            layout=StoreLayout(synced=None, local=local_root),
            state_dir=state_dir,
        ),
        extractor=ExtractorConfig(
            profile=seat,
            delta_tokens_threshold=1,
            idle_fallback_seconds=1.0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=False),
        custom_runners={},
    )


def _item(
    position: int,
    *,
    kind: str = "user",
    text: str = "msg",
    finalized: bool = True,
) -> dict[str, Any]:
    return {
        "position": position,
        "itemId": f"item-{position}",
        "kind": kind,
        "text": text,
        "ts": "2026-12-20T04:00:00Z",
        "status": "completed" if finalized else "running",
        "finalized": finalized,
    }


def test_t3_idle_and_pending_reads_skip_full_history_and_bound_quiet_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    init_v3_pool(local_root, Pool.LOCAL)
    cfg = _make_config(local_root, state_dir)

    seen_cmds: list[list[str]] = []
    t3_items = [
        _item(0, text="Early context message."),
        _item(500, text="Earlier finalized message."),
        _item(501, kind="control", text="You have unread inbox message(s)."),
    ]

    def _fake_t3(cmd: list[str], **_kw: Any) -> ProcOutcome:
        seen_cmds.append(list(cmd))
        if "--after-position" in cmd:
            after = int(cmd[cmd.index("--after-position") + 1])
            items = [it for it in t3_items if it["position"] > after]
            if "--limit" in cmd:
                items = items[: int(cmd[cmd.index("--limit") + 1])]
        else:
            items = list(t3_items)
        return ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "thr-ctrl"}, "items": items}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        )

    monkeypatch.setattr("agentkit.agent._view.run_process", _fake_t3)

    target = T3SessionTarget(thread_id="thr-ctrl")
    key = target_key(cfg.paths.layout, target)
    bm_file = bookmark_path(state_dir, key)
    bm = record_request(
        bm_file,
        cfg.paths.layout,
        target,
        session="sess-ctrl",
        host_config=None,
        reason="session stop",
        stop_at=1000.0,
        force_extract=True,
    )
    bm.cursor = T3SessionCursor(position=500)
    bm_file.write_text(json.dumps(bm.to_dict()), encoding="utf-8")

    out = _drain_transcript(
        key,
        state_dir=state_dir,
        config=cfg,
        runner_override={"fake": lambda _req: OrganizerResult(reply="[]")},
        now_fn=lambda: 2000.0,
    )
    assert out.status == "noop"

    settled = load_bookmark(bm_file)
    assert settled is not None
    assert settled.cursor == T3SessionCursor(position=501)
    assert settled.stop_at is None
    assert settled.force_extract is False
    assert settled.quiet_stamp == (501,)
    assert settled.is_quiet() is True

    assert not any("--all" in c for c in seen_cmds)
    read_cmds = [c for c in seen_cmds if "--after-position" in c and "--limit" not in c]
    assert any(c[c.index("--after-position") + 1] == "500" for c in read_cmds)
    quiet_cmds = [c for c in seen_cmds if "--after-position" in c and "--limit" in c]
    assert any(
        c[c.index("--after-position") + 1] == "501" and c[c.index("--limit") + 1] == "1"
        for c in quiet_cmds
    )

    seen_cmds.clear()
    t3_items.append(_item(502, text="Running turn", finalized=False))
    pending_batch = target.read(cursor=T3SessionCursor(position=501))
    assert pending_batch.has_unread is False
    assert pending_batch.has_pending is True
    assert not any("--all" in c for c in seen_cmds)

    seen_cmds.clear()
    t3_items[-1] = _item(502, text="New finalized user reply.", finalized=True)
    unread_batch = target.read(cursor=T3SessionCursor(position=501))
    assert unread_batch.has_unread is True
    assert [ev.seq for ev in unread_batch.events] == [1, 501, 503]
    assert any("--all" in c for c in seen_cmds)


def test_t3_source_excerpt_bounds_page_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_cmds: list[list[str]] = []

    def _fake_t3(cmd: list[str], **_kw: Any) -> ProcOutcome:
        seen_cmds.append(list(cmd))
        items = [_item(pos, text=f"msg {pos}") for pos in (9, 10, 11)]
        return ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "thr-ex"}, "items": items}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        )

    monkeypatch.setattr("agentkit.agent._view.run_process", _fake_t3)

    resolved = resolve_source("t3:thr-ex#pos:9-11#sha:000000000000")
    assert resolved.reason == "digest_mismatch"
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert cmd[cmd.index("--after-position") + 1] == "8"
    assert cmd[cmd.index("--limit") + 1] == "3"
