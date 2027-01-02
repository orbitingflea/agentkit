"""End-to-end tests for selector traversal, receipt reconciliation, replay, and freshness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictRecord,
    RedirectEntry,
    canonical_conflict_pair,
    check_read_freshness,
    format_conflicts_json,
    format_read_freshness,
    format_redirects,
    load_session_context,
    read_item,
    replay_session,
)
from agentkit.memory._session_state import (
    PendingPost,
    SessionDelivery,
    _load_session_state,
    _locked_session,
    _session_path,
)
from agentkit.memory.helper_plugin import handle, requests
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    handle_checked,
    synced_id,
    write_channel,
    write_item,
    write_paths_config,
)
from tests.memory._support import err_record as _err
from tests.memory._support import ok_record as _ok
from tests.memory.conftest import record_injected

TS = "2026-12-13T20:15:00Z"


def test_three_wave_traversal_is_one_round_with_receipt_reconciliation(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    s_glob, s_be, s_fe, s_ops, s_buf = (
        synced_id(1),
        synced_id(2),
        synced_id(3),
        synced_id(4),
        synced_id(5),
    )
    write_item(synced, s_glob, summary="Global rule")
    write_item(synced, s_be, summary="Backend auth rule")
    write_item(synced, s_fe, summary="Frontend CSS rule")
    write_item(synced, s_ops, summary="Unopened ops rule")
    write_item(synced, s_buf, summary="Fresh buffered note")
    write_channel(synced, "global", "Global rules", [s_glob], scan="always")
    write_channel(synced, "backend", "Backend APIs", [s_be], scan="matched")
    write_channel(synced, "frontend", "Frontend UI", [s_fe], scan="matched")
    write_channel(synced, "ops", "Ops deploy", [s_ops], scan="matched")

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-2w",
            "launch": "t3-thread",
            "cwd": str(tmp_path),
            "prompt": "Fix backend auth and CSS",
        },
    )
    ctx_w0 = SelectorCtx(
        events=events, cursor=None, options={"host_config": str(cfg)}, final_round=False
    )
    wave0_reqs = requests(ctx_w0)
    assert [r.key for r in wave0_reqs] == ["root", "global"]

    wave0_res = (
        BatchResult(
            "root",
            _ok(
                json.dumps(
                    {
                        "channels": ["global", "backend", "frontend", "ops"],
                        "picks": [s_buf],
                    }
                )
            ),
        ),
        BatchResult("global", _ok(json.dumps({"picks": [s_glob]}))),
    )
    more = handle(ctx_w0, wave0_res)
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"
    assert [r.key for r in more.requests] == [
        "channel:backend",
        "channel:frontend",
        "channel:ops",
    ]
    assert _load_session_state(_session_path(state, "sess-2w")).round == 0

    wave1_res = (
        BatchResult("channel:backend", _ok(json.dumps({"picks": [s_be]}))),
        BatchResult("channel:frontend", _ok(json.dumps({"picks": [s_fe]}))),
        BatchResult("channel:ops", _ok(json.dumps({"picks": []}))),
    )
    posts = handle_checked(ctx_w0, wave1_res, {s_fe: 2})
    assert len(posts) == 1
    post = posts[0]
    for item_id in (s_glob, s_be, s_buf):
        assert item_id in post.text
    assert s_fe not in post.text
    assert s_ops not in post.text

    st_pre = _load_session_state(_session_path(state, "sess-2w"))
    assert st_pre.delivery is not None
    assert [p.key for p in st_pre.delivery.posts] == [post.key]
    assert st_pre.injected == {}

    ctx_retry = ctx_w0._replace(delivered_receipts=(post.key,))
    assert requests(ctx_retry) == ()
    st_post = _load_session_state(_session_path(state, "sess-2w"))
    assert st_post.round == 1
    assert set(st_post.injected) == {s_glob, s_be, s_buf}
    assert st_post.delivery is not None and st_post.delivery.posts == []


def test_pagination_partial_scan_retry_and_missing_check_round(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf_ids = [synced_id(i) for i in range(1, 15)]
    for idx, bid in enumerate(buf_ids):
        write_item(
            synced,
            bid,
            keywords=f"topic-{idx}, " + "x" * 60,
            summary=f"Buffered item {idx} " + "y" * 60,
        )
    write_channel(synced, "global", "Global", [], scan="always")
    for cidx in range(1, 7):
        cid = synced_id(100 + cidx)
        write_item(synced, cid, summary=f"Channel {cidx} item")
        write_channel(
            synced,
            f"chan-{cidx}",
            f"Domain channel {cidx} covering subsystem {cidx} " + "z" * 40,
            [cid],
            scan="matched",
        )

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-pag",
            "cwd": str(tmp_path),
            "prompt": "Paginate everything",
        },
    )
    # Small max_input_tokens forces multi-page root!
    ctx = SelectorCtx(
        events=events,
        cursor=None,
        options={"host_config": str(cfg)},
        max_input_tokens=500,
        final_round=False,
    )
    reqs = requests(ctx)
    assert len(reqs) >= 2
    assert all(r.key.startswith("root#") for r in reqs)
    combined = "\n".join((r.system_prompt or "") + "\n" + r.prompt for r in reqs)
    for bid in buf_ids:
        assert bid in combined
    for cidx in range(1, 7):
        assert f"- chan-{cidx}:" in combined

    # Partial failure in Wave 0 logs partial_scan and returns retry_batch.
    bad_wave = (
        BatchResult(
            reqs[0].key, _ok(json.dumps({"channels": ["chan-1"], "picks": []}))
        ),
        *(BatchResult(r.key, _err("timed_out", "boom")) for r in reqs[1:]),
    )
    retry = handle(ctx, bad_wave)
    assert getattr(retry, "agentkit_helper_control", None) == "retry_batch"
    assert "partial_scan" in retry.reason
    log_rows = [
        json.loads(line)
        for line in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(r.get("status") == "partial_scan" for r in log_rows)

    # All permanent input_too_large drops cleanly instead of infinite retry.
    ctx_perm = ctx._replace(events=({**events[0], "session_id": "sess-pag-perm"},))
    reqs2 = requests(ctx_perm)
    perm_wave = tuple(
        BatchResult(r.key, _err("input_too_large", "too big")) for r in reqs2
    )
    assert handle(ctx_perm, perm_wave) == ()

    # Without a round for the check, nothing is delivered.
    ctx_single = ctx._replace(
        events=({**events[0], "session_id": "sess-pag-single"},),
        final_round=True,
    )
    reqs3 = requests(ctx_single)
    ok_wave = (
        BatchResult(
            reqs3[0].key,
            _ok(json.dumps({"channels": ["chan-1"], "picks": [buf_ids[0]]})),
        ),
        *(
            BatchResult(r.key, _ok(json.dumps({"channels": [], "picks": []})))
            for r in reqs3[1:]
        ),
    )
    assert handle(ctx_single, ok_wave) == ()
    assert "its helper needs max_rounds = 3" in caplog.text


def test_postcompact_replay_tiers_and_conflict_exclusion(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    c1, c2, r_old, r_new, u_hi, u_lo, ignored = (
        synced_id(1),
        synced_id(2),
        synced_id(3),
        synced_id(4),
        synced_id(5),
        synced_id(6),
        synced_id(7),
    )
    _, rev_c1 = write_item(
        synced, c1, keywords="kc " * 25, summary="Conflict A " + "a" * 90
    )
    _, rev_c2 = write_item(
        synced, c2, keywords="kd " * 25, summary="Conflict B " + "b" * 90
    )
    write_item(synced, r_old, summary="Read earlier")
    write_item(synced, r_new, summary="Read most recent")
    write_item(synced, u_hi, summary="Unsent high grade")
    write_item(synced, u_lo, summary="Unsent low grade")
    write_item(synced, ignored, summary="Shown but not read")
    id_a, id_b = canonical_conflict_pair(c1, c2)
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=id_a, id_b=id_b, rev_a=rev_c1, rev_b=rev_c2, noted_at=TS
                )
            ]
        ),
        encoding="utf-8",
    )

    session = "sess-replay"
    record_injected(state, session, [c1, r_old, r_new, ignored])
    unsent = [
        {"id": u_lo, "line_hash": "", "grade": 5},
        {"id": u_hi, "line_hash": "", "grade": 8},
    ]
    with _locked_session(state, session) as st:
        st.delivery = SessionDelivery("b", 1, {}, [PendingPost("k", "", unsent, {})])
    read_item(synced, None, c1, session=session, state_dir=state)
    read_item(synced, None, r_old, session=session, state_dir=state)
    read_item(synced, None, r_new, session=session, state_dir=state)

    plan = replay_session(synced, None, session=session, state_dir=state)
    assert "[CONFLICT" in plan.text
    assert [m.id for m in plan.replayed_items] == [c1, c2, r_new, r_old, u_hi, u_lo]
    assert plan.text.count(c1) == 1 and plan.text.count(c2) == 1

    st_after = _load_session_state(_session_path(state, session))
    assert st_after.read == {}
    assert set(st_after.injected) == {c1, c2, r_new, r_old, u_hi, u_lo}


def test_prompt_submit_freshness_reports_updates_and_redirects_without_truncation(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2, s3, s_target = synced_id(1), synced_id(2), synced_id(3), synced_id(4)
    write_item(synced, s1, keywords="a " * 30, summary="Old 1 " + "x" * 100)
    write_item(synced, s2, keywords="b " * 30, summary="Old 2 " + "y" * 100)
    p3, _ = write_item(synced, s3, summary="Will redirect")
    write_item(synced, s_target, summary="Redirect target")

    for iid in (s1, s2, s3):
        read_item(synced, None, iid, session="sess-fr", state_dir=state)

    write_item(synced, s1, keywords="a " * 30, summary="New 1 " + "x" * 100)
    write_item(synced, s2, keywords="b " * 30, summary="New 2 " + "y" * 100)
    p3.unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s3, new_ids=(s_target, s1), date="2026-12-13")]
        ),
        encoding="utf-8",
    )

    f1 = check_read_freshness(synced, None, session="sess-fr", state_dir=state)
    txt1 = format_read_freshness(f1)
    assert [e.id for e in f1.updated_read] == [s1, s2]
    assert f1.redirected_read == ((s3, (s_target, s1)),)
    assert f1.deleted_read == ()
    assert f"- {s3} -> {s_target}, {s1}" in txt1

    f2 = check_read_freshness(synced, None, session="sess-fr", state_dir=state)
    assert not f2.has_changes
    assert load_session_context("sess-fr", state_dir=state).injected == ()
