"""End-to-end tests for two-wave selector traversal, receipt reconciliation, replay, and freshness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

from tests.memory.conftest import record_injected

from agentkit.memory import (
    ConflictRecord,
    Pool,
    RedirectEntry,
    canonical_conflict_pair,
    check_read_freshness,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    format_read_freshness,
    format_redirects,
    init_v3_pool,
    load_overflow_batch,
    load_session_context,
    read_item,
    replay_session,
)
from agentkit.memory._session_state import _load_session_state, _session_path
from agentkit.memory.helper_plugin import handle, requests

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
SRC_B = "session:s-b@b2c3d4e5#L10-L15#sha:abcdef012345"
TS = "2026-12-13T20:15:00Z"


def _sid(n: int) -> str:
    return f"s-03k9ma1{encode_base32(n, 4)}"


def _lid(n: int) -> str:
    return f"l-03k9ma1{encode_base32(n, 4)}"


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
    as_of: str = "2026-12-13",
) -> tuple[Path, str]:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id, keywords, summary, [SRC_A], body, as_of=as_of, recorded_at=TS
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
        duration_ms=100,
        usage=SimpleNamespace(input_tokens=50, output_tokens=20),
    )


def _err(kind: str = "timed_out", msg: str = "timeout") -> SimpleNamespace:
    return SimpleNamespace(
        status="error",
        reply=None,
        error_kind=kind,
        error_message=msg,
        duration_ms=100,
        usage=SimpleNamespace(),
    )


def test_two_wave_traversal_and_single_round_increment_with_receipt_reconciliation(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_glob, s_be, s_fe, s_ops, s_buf = _sid(1), _sid(2), _sid(3), _sid(4), _sid(5)
    _write_item(synced, s_glob, summary="Global rule")
    _write_item(synced, s_be, summary="Backend auth rule")
    _write_item(synced, s_fe, summary="Frontend CSS rule")
    _write_item(synced, s_ops, summary="Unopened ops rule")
    _write_item(synced, s_buf, summary="Fresh buffered note")
    _write_channel(synced, "global", "Global rules", [s_glob], scan="always")
    _write_channel(synced, "backend", "Backend APIs", [s_be], scan="matched")
    _write_channel(synced, "frontend", "Frontend UI", [s_fe], scan="matched")
    _write_channel(synced, "ops", "Ops deploy", [s_ops], scan="matched")

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-2w",
            "launch": "t3-thread",
            "cwd": str(tmp_path),
            "prompt": "Fix backend auth and CSS",
        },
    )
    ctx_w0 = _Ctx(
        events=events, cursor=None, options={"host_config": str(cfg)}, final_round=False
    )
    wave0_reqs = requests(ctx_w0)
    assert [r.key for r in wave0_reqs] == ["root", "global"]

    # Wave 0 nominates 3 channels + global; plugin caps to <=2 valid matched channels!
    wave0_res = (
        _BatchResult(
            "root",
            _ok(
                json.dumps(
                    {
                        "channels": ["global", "backend", "frontend", "ops"],
                        "picks": [[s_buf, 2]],
                    }
                )
            ),
        ),
        _BatchResult("global", _ok(json.dumps({"picks": [[s_glob, 3]]}))),
    )
    more = handle(ctx_w0, wave0_res)
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"
    assert [r.key for r in more.requests] == ["channel:backend", "channel:frontend"]
    # Round counter must NOT increment on Wave 0 handoff.
    assert _load_session_state(_session_path(state, "sess-2w")).round == 0

    ctx_w1 = ctx_w0._replace(final_round=True)
    wave1_res = (
        _BatchResult("channel:backend", _ok(json.dumps({"picks": [[s_be, 3]]}))),
        _BatchResult("channel:frontend", _ok(json.dumps({"picks": [[s_fe, 1]]}))),
    )
    posts = handle(ctx_w1, wave1_res)
    assert len(posts) == 1
    post = posts[0]
    assert post.key and len(post.key) == 8
    for item_id in (s_glob, s_be, s_buf, s_fe):
        assert item_id in post.text
    assert s_ops not in post.text

    # Simulate crash BEFORE on_delivered: pending_deliveries has post.key!
    st_pre = _load_session_state(_session_path(state, "sess-2w"))
    assert post.key in st_pre.pending_deliveries
    assert st_pre.injected == {}

    # Crash retry with delivered_receipts=(post.key,) reconciles state & skips LLM calls!
    ctx_retry = ctx_w0._replace(delivered_receipts=(post.key,))
    assert requests(ctx_retry) == ()
    st_post = _load_session_state(_session_path(state, "sess-2w"))
    assert st_post.round == 1
    assert set(st_post.injected) == {s_glob, s_be, s_buf, s_fe}
    assert post.key not in st_post.pending_deliveries


def test_pagination_partial_scan_retry_and_final_round_delivery(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    buf_ids = [_sid(i) for i in range(1, 15)]
    for idx, bid in enumerate(buf_ids):
        _write_item(
            synced,
            bid,
            keywords=f"topic-{idx}, " + "x" * 60,
            summary=f"Buffered item {idx} " + "y" * 60,
        )
    _write_channel(synced, "global", "Global", [], scan="always")
    for cidx in range(1, 7):
        cid = _sid(100 + cidx)
        _write_item(synced, cid, summary=f"Channel {cidx} item")
        _write_channel(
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
    ctx = _Ctx(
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
        _BatchResult(
            reqs[0].key, _ok(json.dumps({"channels": ["chan-1"], "picks": []}))
        ),
        *(_BatchResult(r.key, _err("timed_out", "boom")) for r in reqs[1:]),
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
    reqs2 = requests(ctx)
    perm_wave = tuple(
        _BatchResult(r.key, _err("input_too_large", "too big")) for r in reqs2
    )
    assert handle(ctx, perm_wave) == ()

    # final_round=True (max_rounds=1) delivers Wave 0 picks without returning more_requests.
    ctx_single = ctx._replace(final_round=True)
    reqs3 = requests(ctx_single)
    ok_wave = (
        _BatchResult(
            reqs3[0].key,
            _ok(json.dumps({"channels": ["chan-1"], "picks": [[buf_ids[0], 3]]})),
        ),
        *(
            _BatchResult(r.key, _ok(json.dumps({"channels": [], "picks": []})))
            for r in reqs3[1:]
        ),
    )
    posts = handle(ctx_single, ok_wave)
    assert isinstance(posts, tuple) and len(posts) == 1
    assert buf_ids[0] in posts[0].text


def test_postcompact_replay_tiers_pending_inclusion_and_conflict_exclusion(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    c1, c2, r_old, r_new, u_hi, u_lo = (
        _sid(1),
        _sid(2),
        _sid(3),
        _sid(4),
        _sid(5),
        _sid(6),
    )
    _, rev_c1 = _write_item(
        synced, c1, keywords="kc " * 25, summary="Conflict A " + "a" * 90
    )
    _, rev_c2 = _write_item(
        synced, c2, keywords="kd " * 25, summary="Conflict B " + "b" * 90
    )
    _write_item(synced, r_old, summary="Read earlier")
    _write_item(synced, r_new, summary="Read most recent")
    _write_item(synced, u_hi, summary="Pending high grade")
    _write_item(synced, u_lo, summary="Unread low grade")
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
    record_injected(state, session, [c1, r_old, r_new, u_lo])
    read_item(synced, None, c1, session=session, state_dir=state)
    read_item(synced, None, r_old, session=session, state_dir=state)
    read_item(synced, None, r_new, session=session, state_dir=state)

    # Inject an unconfirmed pending delivery (u_hi) before compaction.
    from agentkit.memory._overflow import record_pending_delivery

    record_pending_delivery(
        state,
        session,
        "feedface",
        target_round=2,
        items=[{"id": u_hi, "line_hash": "", "grade": 3}],
        seen_conflicts={},
        deferred=[],
    )

    # Case A: Tight budget overflows conflict group (c1, c2); NEITHER c1 nor c2 leaks into Tiers 2/3!
    plan = replay_session(synced, None, session=session, state_dir=state, max_chars=460)
    assert len(plan.text) <= 460
    assert c1 not in plan.text and c2 not in plan.text
    assert r_new in plan.text
    assert plan.overflow_token is not None
    assert f"agentkit memory overflow {plan.overflow_token}" in plan.text
    ovf = load_overflow_batch(state, plan.overflow_token)
    assert len(ovf.conflict_groups) == 1
    assert set(ovf.conflict_groups[0]["member_ids"]) == {c1, c2}

    # Unreplayed items dropped from state.injected; state.read & pending cleared!
    st_after = _load_session_state(_session_path(state, session))
    assert st_after.read == {}
    assert st_after.pending_deliveries == {}
    assert c1 not in st_after.injected and c2 not in st_after.injected
    assert r_new in st_after.injected


def test_prompt_submit_freshness_respects_budget_and_reports_redirects(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2, s3, s_target = _sid(1), _sid(2), _sid(3), _sid(4)
    _write_item(synced, s1, keywords="a " * 30, summary="Old 1 " + "x" * 100)
    _write_item(synced, s2, keywords="b " * 30, summary="Old 2 " + "y" * 100)
    p3, _ = _write_item(synced, s3, summary="Will redirect")
    _write_item(synced, s_target, summary="Redirect target")

    for iid in (s1, s2, s3):
        read_item(synced, None, iid, session="sess-fr", state_dir=state)

    _write_item(synced, s1, keywords="a " * 30, summary="New 1 " + "x" * 100)
    _write_item(synced, s2, keywords="b " * 30, summary="New 2 " + "y" * 100)
    p3.unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s3, new_ids=(s_target,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )

    # First check with tight max_chars: only s1 fits; s2 & s3 stay unacknowledged!
    f1 = check_read_freshness(
        synced, None, session="sess-fr", state_dir=state, max_chars=360
    )
    txt1 = format_read_freshness(f1)
    assert len(txt1) <= 360
    assert [e.id for e in f1.updated_read] == [s1]
    assert f1.redirected_read == ()

    # Second check delivers the remaining unacknowledged s2 update and s3 redirect!
    f2 = check_read_freshness(
        synced, None, session="sess-fr", state_dir=state, max_chars=8500
    )
    txt2 = format_read_freshness(f2)
    assert [e.id for e in f2.updated_read] == [s2]
    assert f2.redirected_read == ((s3, (s_target,)),)
    assert f2.deleted_read == ()
    assert f"- {s3} -> {s_target}" in txt2

    # Third check is clean (all acknowledged).
    f3 = check_read_freshness(synced, None, session="sess-fr", state_dir=state)
    assert not f3.has_changes
    assert load_session_context("sess-fr", state_dir=state).injected == ()
