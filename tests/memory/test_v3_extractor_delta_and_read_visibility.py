"""Regression tests for v3 extractor epistemic-delta contract and read-item visibility."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    _extract_io,
    extract_session,
    init_v3_pool,
    load_pool_items,
    load_routing,
    load_session_context,
    mint_repo_source,
    read_item,
    replay_session,
)
from agentkit.memory._extract_io import (
    _load_delivered_catalog_lines,
)
from agentkit.memory._stats_signals import find_delivered_session_items
from tests.memory._support import append_nocommit, host_config, write_transcript
from tests.memory.conftest import record_injected


def _make_cfg(
    synced: Path | None,
    local: Path | None,
    state: Path,
) -> HostConfig:
    return host_config(
        state,
        synced=synced,
        local=local,
        write_lint=WriteLintConfig(enabled=False, model_enabled=False),
    )


def _append_seed(
    root: Path,
    pool: Pool,
    state: Path,
    *,
    summary: str,
    keywords: str = "ops, policy",
    body: str = "Existing standing rule body.",
    src_file: str = "rule.txt",
) -> str:
    item_id, _ = append_nocommit(
        root,
        pool,
        state_dir=state,
        keywords=keywords,
        summary=summary,
        sources=[mint_repo_source(src_file, 1, 1, "seed evidence line")],
        body=body,
        as_of="2026-12-01",
    )
    return item_id


def test_proactively_read_items_visible_to_extractor_and_valid_for_revises(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    read_only_id = _append_seed(
        local,
        Pool.LOCAL,
        state,
        summary="Keep local cache floor at 8 GiB",
        keywords="cache, floor",
    )
    injected_only_id = _append_seed(
        synced,
        Pool.SYNCED,
        state,
        summary="Always pass explicit timeout on RPC calls",
        keywords="rpc, timeout",
    )

    read_item(synced, local, read_only_id, session="sess-read-only", state_dir=state)
    ctx_only = load_session_context("sess-read-only", state_dir=state)
    assert ctx_only.injected == ()
    assert ctx_only.read == (read_only_id,)

    lines_only, ids_only = _load_delivered_catalog_lines(
        StoreLayout(synced=synced, local=local),
        session="sess-read-only",
        state_dir=state,
    )
    assert ids_only == frozenset({read_only_id})
    assert len(lines_only) == 1
    assert read_only_id in lines_only[0]
    assert "Keep local cache floor at 8 GiB" in lines_only[0]

    quote = "Raise local cache floor from 8 GiB to 12 GiB after today's spill."
    tr = write_transcript(
        tmp_path / "read_revise.jsonl",
        [{"role": "user", "ts": "2026-12-17T05:00:00Z", "content": quote}],
    )
    seen_prompts: list[str] = []

    def fake_runner(req: OrganizerRequest) -> OrganizerResult:
        seen_prompts.append(req.prompt)
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "local",
                        "keywords": "cache, floor",
                        "summary": "Keep local cache floor at 12 GiB",
                        "body": "Raise the local cache floor from 8 GiB to 12 GiB after spill.",
                        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
                        "revises": [read_only_id],
                    }
                ]
            )
        )

    out = extract_session(
        synced,
        local,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-read-only",
        config=_make_cfg(synced, local, state),
        state_dir=state,
        runner_override={"fake": fake_runner},
        auto_commit=False,
    )
    assert out.status == "applied"
    assert len(out.created_ids) == 1
    assert out.review_needed_count == 0
    assert read_only_id in seen_prompts[0]
    assert "Keep local cache floor at 8 GiB" in seen_prompts[0]

    routing = load_routing(synced, local, state_dir=state)
    new_id = out.created_ids[0]
    assert any({c.id_a, c.id_b} == {read_only_id, new_id} for c in routing.conflicts)

    record_injected(state, "sess-both", [injected_only_id])
    read_item(synced, local, read_only_id, session="sess-both", state_dir=state)
    lines_both, ids_both = _load_delivered_catalog_lines(
        StoreLayout(synced=synced, local=local),
        session="sess-both",
        state_dir=state,
    )
    assert ids_both == frozenset({injected_only_id, read_only_id})
    assert len(lines_both) == 2


def test_extraction_after_a_compaction_still_sees_the_cards_that_the_replay_dropped(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    unread, read = (
        _append_seed(synced, Pool.SYNCED, state, summary=f"Item {i}") for i in range(2)
    )
    record_injected(state, "sess-drop", [read, unread])
    read_item(synced, None, read, session="sess-drop", state_dir=state)

    for in_context in ((read,), ()):
        replay_session(synced, None, session="sess-drop", state_dir=state)
        ctx = load_session_context("sess-drop", state_dir=state)
        assert ctx.injected == in_context
    pairs = {("sess-drop", unread), ("sess-drop", read)}
    assert find_delivered_session_items(state, pairs) == pairs
    lines, ids = _load_delivered_catalog_lines(
        StoreLayout(synced=synced), session="sess-drop", state_dir=state
    )
    assert [line.split()[1] for line in lines] == [unread, read]
    assert ids == {unread, read}


def test_delivered_catalog_dedups_orders_and_prioritizes_read_items_under_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cap = 10
    monkeypatch.setattr("agentkit.memory._extract_io._MAX_DELIVERED_CATALOG_LINES", cap)
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)

    total_injected = cap + 6
    injected_ids = [
        _append_seed(synced, Pool.SYNCED, state, summary=f"Injected item {i}")
        for i in range(total_injected)
    ]
    read_only_ids = [
        _append_seed(synced, Pool.SYNCED, state, summary=f"Read-only item {i}")
        for i in range(3)
    ]
    deleted_injected = _append_seed(
        synced, Pool.SYNCED, state, summary="Deleted injected item"
    )
    deleted_read = _append_seed(synced, Pool.SYNCED, state, summary="Deleted read item")

    record_injected(state, "sess-cap", [*injected_ids, deleted_injected])
    early_read_a, early_read_b = injected_ids[0], injected_ids[1]
    for iid in (
        early_read_a,
        read_only_ids[0],
        deleted_read,
        early_read_b,
        read_only_ids[1],
        read_only_ids[2],
    ):
        read_item(synced, None, iid, session="sess-cap", state_dir=state)
    read_item(synced, None, early_read_a, session="sess-cap", state_dir=state)

    (synced / "v3" / "items" / f"{deleted_injected}.md").unlink()
    (synced / "v3" / "items" / f"{deleted_read}.md").unlink()

    ctx = load_session_context("sess-cap", state_dir=state)
    assert ctx.read == (
        read_only_ids[0],
        deleted_read,
        early_read_b,
        read_only_ids[1],
        read_only_ids[2],
        early_read_a,
    )

    lines, ids = _load_delivered_catalog_lines(
        StoreLayout(synced=synced), session="sess-cap", state_dir=state
    )
    assert len(lines) == cap
    assert len(ids) == cap
    assert deleted_injected not in ids
    assert deleted_read not in ids

    expected_live_reads = [
        read_only_ids[0],
        early_read_b,
        read_only_ids[1],
        read_only_ids[2],
        early_read_a,
    ]
    for rid in expected_live_reads:
        assert rid in ids
    tail_ids = [line.split()[1] for line in lines[-len(expected_live_reads) :]]
    assert tail_ids == expected_live_reads

    extracted_line_ids = [line.split()[1] for line in lines]
    assert len(set(extracted_line_ids)) == cap
    expected_unread_count = cap - len(expected_live_reads)
    unread_injected = [
        iid for iid in injected_ids if iid not in {early_read_a, early_read_b}
    ]
    assert (
        extracted_line_ids[:expected_unread_count]
        == unread_injected[-expected_unread_count:]
    )


def test_delivered_catalog_fallback_includes_read_ids_on_catalog_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    inj_id = _append_seed(synced, Pool.SYNCED, state, summary="Injected item")
    read_id = _append_seed(synced, Pool.SYNCED, state, summary="Read item")
    record_injected(state, "sess-err", [inj_id])
    read_item(synced, None, read_id, session="sess-err", state_dir=state)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise OSError("temporary disk failure")

    monkeypatch.setattr("agentkit.memory._extract_io.list_catalog", _boom)
    lines, ids = _load_delivered_catalog_lines(
        StoreLayout(synced=synced), session="sess-err", state_dir=state
    )
    assert lines == ()
    assert ids == frozenset({inj_id, read_id})


@pytest.mark.parametrize("is_replaced", [False, True])
def test_next_run_knows_the_cards_written_before_a_store_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_replaced: bool
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    rules = {"Use port 8080.": 1, "Keep logs for 30 days.": 2}
    transcript = tmp_path / "chat.jsonl"
    append, has_failed = _extract_io.append_item, False

    def _fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal has_failed
        if kwargs["summary"] == "Keep logs for 30 days." and not has_failed:
            has_failed = True
            raise ValidationError("bad card")
        return append(*args, **kwargs)

    def _full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError("no space left on device")

    def _run(req: OrganizerRequest) -> OrganizerResult:
        drafts = [
            {
                "pool": "synced",
                "keywords": "ops, rule",
                "summary": rule,
                "body": f"The user said: {rule}",
                "evidence": [{"line_start": line, "line_end": line, "quote": rule}],
            }
            for rule, line in rules.items()
            if not re.search(rf"- s-\w+: {re.escape(rule)}", req.prompt)
        ]
        return OrganizerResult(reply=json.dumps(drafts))

    monkeypatch.setattr(_extract_io, "append_item", _fail_once)
    monkeypatch.setattr(_extract_io, "append_review_needed", _full_disk)
    texts = [list(rules)] * 3
    if is_replaced:
        texts.insert(0, ["An older chat."])
    errors = []
    for lines in texts:
        write_transcript(transcript, [{"role": "user", "content": t} for t in lines])
        run = extract_session(
            synced,
            None,
            targets=[FileSessionTarget.from_input(transcript)],
            config=_make_cfg(synced, None, state),
            state_dir=state,
            runner_override={
                "fake": (
                    _run if lines == list(rules) else lambda _: OrganizerResult("[]")
                )
            },
            auto_commit=False,
        )
        errors.append(run.error_kind)
    assert errors[-3:] == ["store_error", None, None]
    items = load_pool_items(synced, Pool.SYNCED)
    assert [item.summary for item in items] == list(rules)


def test_card_is_recorded_when_its_bookmark_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    transcript = tmp_path / "chat.jsonl"
    write_transcript(transcript, [{"role": "user", "content": "Use port 8080."}])
    draft = {
        "pool": "synced",
        "keywords": "ops, rule",
        "summary": "Use port 8080.",
        "body": "The user said: Use port 8080.",
        "evidence": [{"line_start": 1, "line_end": 1, "quote": "Use port 8080."}],
    }

    def _full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(_extract_io.TranscriptBatch, "publish", _full_disk)
    run = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(transcript)],
        config=_make_cfg(synced, None, state),
        state_dir=state,
        runner_override={"fake": lambda _: OrganizerResult(json.dumps([draft]))},
        auto_commit=False,
    )
    (item,) = load_pool_items(synced, Pool.SYNCED)
    assert run.error_kind == "store_error"
    assert run.created_ids == (item.id,)
    assert f"synced/v3/items/{item.id}.md" in run.changed_files
