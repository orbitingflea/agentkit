"""Regression tests for selector runtime, session show_source, and overflow loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    ConflictRecord,
    Pool,
    StoreLayout,
    ValidationError,
    append_item,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    init_v3_pool,
    load_item,
    load_receipts,
    load_selector_snapshot,
    load_session_context,
    mint_repo_source,
    show_source,
)
from agentkit.memory._selector_runtime import (
    _MAX_RUN_CACHE,
    SelectorRunState,
    cache_get,
    cache_pop,
    cache_put,
    target_from_ctx,
)
from agentkit.memory._session_state import _load_session_state, _session_path
from agentkit.memory.helper_plugin import handle, requests

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _sid(n: int) -> str:
    return f"s-03k9ma1{encode_base32(n, 4)}"


class _Cursor(NamedTuple):
    target: Any
    total_lines: int = 1
    committed_line: int = 0
    delta: str = "User: check"


class _Ctx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]
    max_input_tokens: int | None = None
    delivered_receipts: tuple[str, ...] = ()
    final_round: bool = False


class _BatchResult(NamedTuple):
    key: str
    record: Any


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "kw",
    summary: str = "Summary",
    body: str = "Body text.",
) -> tuple[Path, str]:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id, keywords, summary, [SRC_A], body, as_of="2026-12-13", recorded_at=TS
    )
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(raw, encoding="utf-8")
    return path, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _write_channel(
    pool_root: Path,
    slug: str,
    label: str,
    members: list[str],
    *,
    pool: Pool = Pool.SYNCED,
    scan: str = "matched",
) -> None:
    init_v3_pool(pool_root, pool)
    scan_lit = "always" if scan == "always" else "matched"
    (pool_root / "v3" / "channels" / f"{slug}.md").write_text(
        format_channel(slug, label, scan_lit, "2026-12-13", members, pool=pool),
        encoding="utf-8",
    )


def _make_cfg(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nlocal = "{local}"\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    return cfg, synced, local, state


def _ok(reply: str) -> SimpleNamespace:
    return SimpleNamespace(
        status="ok",
        reply=reply,
        error_kind=None,
        error_message="",
        duration_ms=25,
        usage=SimpleNamespace(input_tokens=30, output_tokens=10),
    )


def test_transcript_from_ctx_prefers_cursor_over_older_event_after_rotation(
    tmp_path: Path,
) -> None:
    old_tr = tmp_path / "old.jsonl"
    new_tr = tmp_path / "new.jsonl"
    newer_tr = tmp_path / "newer.jsonl"
    old_tr.write_text("{}\n", encoding="utf-8")
    new_tr.write_text("{}\n", encoding="utf-8")
    newer_tr.write_text("{}\n", encoding="utf-8")

    events_rotated = (
        {"event": "PostTool", "session_id": "s-154", "transcript_path": str(old_tr)},
        {"event": "PromptSubmit", "session_id": "s-154", "prompt": "Continue"},
    )
    assert target_from_ctx(
        events_rotated, _Cursor(target=FileSessionTarget.from_input(new_tr))
    ) == FileSessionTarget.from_input(new_tr)
    assert target_from_ctx(events_rotated, _Cursor(target=None)) == (
        FileSessionTarget.from_input(old_tr)
    )
    assert target_from_ctx(events_rotated, None) == FileSessionTarget.from_input(old_tr)

    events_latest_explicit = (
        {"event": "PostTool", "session_id": "s-154", "transcript_path": str(old_tr)},
        {
            "event": "PromptSubmit",
            "session_id": "s-154",
            "prompt": "Continue",
            "transcript_path": str(newer_tr),
        },
    )
    assert target_from_ctx(
        events_latest_explicit, _Cursor(target=FileSessionTarget.from_input(old_tr))
    ) == FileSessionTarget.from_input(newer_tr)

    events_t3_unresolved = (
        {"event": "PostTool", "session_id": "s-154", "transcript_path": str(old_tr)},
        {"event": "PromptSubmit", "session_id": "s-154", "launch": "t3-thread"},
    )
    assert (
        target_from_ctx(
            events_t3_unresolved, _Cursor(target=FileSessionTarget.from_input(new_tr))
        )
        is None
    )

    cfg, synced, _, state = _make_cfg(tmp_path)
    s1 = _sid(1)
    _write_item(synced, s1, summary="Rule 154")
    ctx = _Ctx(
        events=(
            {
                "event": "PostTool",
                "session_id": "sess-154",
                "cwd": str(tmp_path),
                "transcript_path": str(old_tr),
            },
            {
                "event": "PromptSubmit",
                "session_id": "sess-154",
                "cwd": str(tmp_path),
                "prompt": "After rotation",
            },
        ),
        cursor=_Cursor(
            target=FileSessionTarget.from_input(new_tr), delta="User: After rotation"
        ),
        options={"host_config": str(cfg)},
        final_round=True,
    )
    posts = handle(ctx, _ok(json.dumps({"picks": [[s1, 3]]})))
    assert len(posts) == 1
    posts[0].on_delivered()
    assert load_session_context("sess-154", state_dir=state).target == (
        FileSessionTarget.from_input(new_tr)
    )


def test_cache_put_preserves_wave0_runs_when_wave1_entries_fill_cache(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_buf, s_glob = _sid(1), _sid(2)
    _write_item(synced, s_buf, summary="Buffered 244")
    _write_item(synced, s_glob, summary="Global 244")
    _write_channel(synced, "global", "Global", [s_glob], scan="always")
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )

    inserted_keys: list[tuple[str, str, str]] = []
    try:
        for i in range(_MAX_RUN_CACHE):
            key = (str(state), f"abandoned-{i}", f"tok-{i:04d}")
            inserted_keys.append(key)
            cache_put(
                key,
                SelectorRunState(
                    snapshot=snap, cwd="", repo="", turn_context="", wave_index=1
                ),
            )

        w0_a = (str(state), "active-w0-a", "tok-w0-a")
        w0_b = (str(state), "active-w0-b", "tok-w0-b")
        inserted_keys.extend([w0_a, w0_b])
        cache_put(
            w0_a,
            SelectorRunState(
                snapshot=snap, cwd="", repo="", turn_context="", wave_index=0
            ),
        )
        assert cache_get(w0_a) is not None
        assert cache_get(inserted_keys[0]) is None

        cache_put(
            w0_b,
            SelectorRunState(
                snapshot=snap, cwd="", repo="", turn_context="", wave_index=0
            ),
        )
        assert cache_get(w0_a) is not None
        assert cache_get(w0_b) is not None
        assert cache_get(inserted_keys[1]) is None

        ctx = _Ctx(
            events=(
                {
                    "event": "PromptSubmit",
                    "session_id": "sess-244",
                    "cwd": str(tmp_path),
                    "prompt": "Check page validation",
                },
            ),
            cursor=None,
            options={"host_config": str(cfg)},
            final_round=True,
        )
        reqs = requests(ctx)
        assert [r.key for r in reqs] == ["root", "global"]
        posts = handle(
            ctx,
            (
                _BatchResult(
                    "root", _ok(json.dumps({"channels": [], "picks": [[s_glob, 3]]}))
                ),
                _BatchResult("global", _ok(json.dumps({"picks": []}))),
            ),
        )
        assert posts == ()
        logs = [
            json.loads(ln)
            for ln in (state / "selector.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        root_log = next(r for r in logs if r.get("batch_key") == "root")
        assert root_log["unknown_ids"] == [s_glob]
    finally:
        for key in inserted_keys:
            cache_pop(key)


@pytest.mark.parametrize(
    "exc",
    [OSError("transient read error"), ValidationError("corrupt channel file")],
)
def test_extend_selector_snapshot_failure_retries_without_truncated_wave1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_buf, s_be1, s_be2 = _sid(1), _sid(2), _sid(3)
    _, r_buf = _write_item(synced, s_buf, summary="Buffer rule")
    _, r_be1 = _write_item(synced, s_be1, summary="Backend conflict partner")
    _write_item(synced, s_be2, summary="Backend second item")
    _write_channel(synced, "backend", "Backend", [s_be1, s_be2], scan="matched")
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=s_buf, id_b=s_be1, rev_a=r_buf, rev_b=r_be1, noted_at=TS
                )
            ]
        ),
        encoding="utf-8",
    )

    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-i091",
                "cwd": str(tmp_path),
                "prompt": "Fix backend",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
        final_round=False,
    )
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["root"]

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise exc

    monkeypatch.setattr("agentkit.memory.helper_plugin.extend_selector_snapshot", _boom)
    res = handle(
        ctx,
        (
            _BatchResult(
                "root", _ok(json.dumps({"channels": ["backend"], "picks": []}))
            ),
        ),
    )
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert "wave1_snapshot_error" in res.reason
    assert _load_session_state(_session_path(state, "sess-i091")).round == 0
    logs = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        r.get("status") == "partial_scan"
        and "wave1_snapshot_error" in r.get("failed_keys", [])
        for r in logs
    )


def test_show_source_resolves_partner_snapshot_when_synced_unavailable(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    code = tmp_path / "code"
    code.mkdir()
    (code / "ev_s.txt").write_text("Synced evidence\n", encoding="utf-8")
    (code / "ev_l.txt").write_text("Local evidence\n", encoding="utf-8")
    src_s = mint_repo_source("ev_s.txt", 1, 1, "Synced evidence")
    src_l = mint_repo_source("ev_l.txt", 1, 1, "Local evidence")

    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    id_s, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="sync",
        summary="Synced fact.",
        sources=[src_s],
        body="Synced body.",
        as_of="2026-12-10",
        auto_commit=False,
    )
    rev_s = load_item(
        synced / "v3" / "items" / f"{id_s}.md", pool=Pool.SYNCED
    ).revision.sha256
    append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="loc",
        summary="Local override.",
        sources=[src_l],
        body="Local body.",
        as_of="2026-12-11",
        revises=[id_s],
        synced_root=synced,
        auto_commit=False,
    )

    rlog_none = tmp_path / "receipts_none.jsonl"
    res_none = show_source(
        None, local, id_s, repo_root=code, receipt_log=rlog_none, state_dir=state
    )
    assert len(res_none) == 1 and res_none[0].verified
    assert [r.item_rev for r in load_receipts(rlog_none)] == [rev_s]

    with pytest.raises(ValidationError):
        show_source(None, local, _sid(999), repo_root=code, state_dir=state)

    symlink_synced = tmp_path / "synced_link"
    symlink_synced.symlink_to(synced)
    with pytest.raises(ValidationError):
        show_source(symlink_synced, local, id_s, repo_root=code, state_dir=state)

    (synced / "v3" / "items" / f"{id_s}.md").write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        show_source(synced, local, id_s, repo_root=code, state_dir=state)
