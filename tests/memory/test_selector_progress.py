"""Regression tests for content-addressed selector progress reuse across retries."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from agentkit.memory import load_session_context, replay_session
from agentkit.memory._selector_progress import (
    _PROGRESS_TTL_S,
    ProgressEntry,
    _progress_path,
    clear_progress,
    load_progress,
    save_progress,
)
from agentkit.memory._selector_runtime import batch_fingerprint
from agentkit.memory._session_state import _locked_session
from agentkit.memory.helper_plugin import handle, requests
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    err_record,
    ok_record,
    synced_id,
    write_channel,
    write_item,
    write_paths_config,
)


def _ctx(
    tmp_path: Path,
    cfg: Path,
    *,
    session_id: str = "sess-prog",
    prompt: str = "Check memory",
    max_input_tokens: int | None = None,
    final_round: bool = False,
) -> SelectorCtx:
    events = (
        {
            "event": "PromptSubmit",
            "session_id": session_id,
            "cwd": str(tmp_path),
            "prompt": prompt,
        },
    )
    return SelectorCtx(
        events=events,
        cursor=None,
        options={"host_config": str(cfg)},
        max_input_tokens=max_input_tokens,
        final_round=final_round,
    )


def _grade_checks(checks: tuple, *, grade: int = 8) -> list[BatchResult]:
    out: list[BatchResult] = []
    for req in checks:
        notes = req.prompt.partition("# Notes\n")[2]
        ids = re.findall(r"^- (\S+) \[", notes, re.MULTILINE)
        out.append(
            BatchResult(
                req.key, ok_record(json.dumps({iid: ["use", grade] for iid in ids}))
            )
        )
    return out


def _selector_logs(state: Path) -> list[dict]:
    path = state / "selector.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_wave0_partial_retry_reuses_root_and_logs_once(tmp_path: Path) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf_id, glob_id, ch_id = synced_id(1), synced_id(2), synced_id(3)
    write_item(synced, buf_id, summary="Buffer note")
    write_item(synced, glob_id, summary="Global rule")
    write_item(synced, ch_id, summary="Alpha note")
    write_channel(synced, "global", "Global rules", [glob_id], scan="always")
    write_channel(synced, "alpha", "Alpha channel", [ch_id], scan="matched")

    ctx = _ctx(tmp_path, cfg, session_id="sess-w0")
    reqs1 = requests(ctx)
    assert [r.key for r in reqs1] == ["root", "global"]

    retry = handle(
        ctx,
        (
            BatchResult(
                "root",
                ok_record(json.dumps({"channels": ["alpha"], "picks": [buf_id]})),
            ),
            BatchResult("global", err_record("model_busy", "busy")),
        ),
    )
    assert getattr(retry, "agentkit_helper_control", None) == "retry_batch"
    assert _progress_path(state, "sess-w0").exists()

    reqs2 = requests(ctx)
    assert [r.key for r in reqs2] == ["global"]
    more_w1 = handle(
        ctx, (BatchResult("global", ok_record(json.dumps({"picks": [glob_id]}))),)
    )
    assert [r.key for r in more_w1.requests] == ["channel:alpha"]

    more_w2 = handle(
        ctx, (BatchResult("channel:alpha", ok_record(json.dumps({"picks": [ch_id]}))),)
    )
    assert [r.key for r in more_w2.requests] == ["check"]

    posts = handle(ctx._replace(final_round=True), _grade_checks(more_w2.requests))
    for post in posts:
        post.on_delivered()

    assert sorted(load_session_context("sess-w0", state_dir=state).injected) == [
        buf_id,
        glob_id,
        ch_id,
    ]
    assert not _progress_path(state, "sess-w0").exists()

    ok_logs = [
        row
        for row in _selector_logs(state)
        if row.get("status") == "ok" and "batch_key" in row
    ]
    assert [(row["batch_key"], row["wave"]) for row in ok_logs] == [
        ("root", 0),
        ("global", 0),
        ("channel:alpha", 1),
        ("check", 2),
    ]


def test_wave1_and_wave2_retries_skip_completed_requests(tmp_path: Path) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf_id, glob_id = synced_id(1), synced_id(2)
    ch_ids = [synced_id(10 + i) for i in range(3)]
    write_item(synced, buf_id, summary="Buf")
    write_item(synced, glob_id, summary="Glob")
    write_channel(synced, "global", "Global", [glob_id], scan="always")
    for idx, iid in enumerate(ch_ids):
        write_item(synced, iid, summary=f"Chan {idx}")
        write_channel(synced, f"ch-{idx}", f"Channel {idx}", [iid], scan="matched")

    ctx = _ctx(tmp_path, cfg, session_id="sess-w12")
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    w1 = handle(
        ctx,
        (
            BatchResult(
                "root",
                ok_record(
                    json.dumps(
                        {"channels": ["ch-0", "ch-1", "ch-2"], "picks": [buf_id]}
                    )
                ),
            ),
            BatchResult("global", ok_record(json.dumps({"picks": [glob_id]}))),
        ),
    )
    assert [r.key for r in w1.requests] == [
        "channel:ch-0",
        "channel:ch-1",
        "channel:ch-2",
    ]

    retry = handle(
        ctx,
        (
            BatchResult("channel:ch-0", ok_record(json.dumps({"picks": [ch_ids[0]]}))),
            BatchResult("channel:ch-1", ok_record(json.dumps({"picks": [ch_ids[1]]}))),
            BatchResult("channel:ch-2", err_record("model_busy", "busy")),
        ),
    )
    assert getattr(retry, "agentkit_helper_control", None) == "retry_batch"

    reqs_w1_retry = requests(ctx)
    assert [r.key for r in reqs_w1_retry] == ["channel:ch-2"]
    w2 = handle(
        ctx,
        (BatchResult("channel:ch-2", ok_record(json.dumps({"picks": [ch_ids[2]]}))),),
    )
    assert [r.key for r in w2.requests] == ["check"]

    reqs_w2_retry = requests(ctx)
    assert [r.key for r in reqs_w2_retry] == ["check"]
    posts = handle(ctx._replace(final_round=True), _grade_checks(reqs_w2_retry))
    for post in posts:
        post.on_delivered()

    assert sorted(load_session_context("sess-w12", state_dir=state).injected) == sorted(
        [buf_id, glob_id, *ch_ids]
    )
    assert not _progress_path(state, "sess-w12").exists()


def test_l0_buffer_churn_replays_global_and_cached_wave1_channels(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf1, buf2, glob_id = synced_id(1), synced_id(2), synced_id(3)
    ch0, ch1 = synced_id(10), synced_id(11)
    write_item(synced, buf1, summary="Initial buffer")
    write_item(synced, glob_id, summary="Global rule")
    write_item(synced, ch0, summary="Ch 0")
    write_item(synced, ch1, summary="Ch 1")
    write_channel(synced, "global", "Global", [glob_id], scan="always")
    write_channel(synced, "ch-0", "Channel 0", [ch0], scan="matched")
    write_channel(synced, "ch-1", "Channel 1", [ch1], scan="matched")

    ctx = _ctx(tmp_path, cfg, session_id="sess-churn")
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    handle(
        ctx,
        (
            BatchResult(
                "root",
                ok_record(json.dumps({"channels": ["ch-0", "ch-1"], "picks": [buf1]})),
            ),
            BatchResult("global", ok_record(json.dumps({"picks": [glob_id]}))),
        ),
    )
    retry = handle(
        ctx,
        (
            BatchResult("channel:ch-0", ok_record(json.dumps({"picks": [ch0]}))),
            BatchResult("channel:ch-1", err_record("model_busy", "busy")),
        ),
    )
    assert getattr(retry, "agentkit_helper_control", None) == "retry_batch"

    write_item(synced, buf2, summary="Newly arrived L0 note")

    reqs_retry = requests(ctx)
    assert [r.key for r in reqs_retry] == ["root"]
    more_w1 = handle(
        ctx,
        (
            BatchResult(
                "root",
                ok_record(
                    json.dumps({"channels": ["ch-0", "ch-1"], "picks": [buf1, buf2]})
                ),
            ),
        ),
    )
    assert [r.key for r in more_w1.requests] == ["channel:ch-1"]

    more_w2 = handle(
        ctx, (BatchResult("channel:ch-1", ok_record(json.dumps({"picks": [ch1]}))),)
    )
    assert [r.key for r in more_w2.requests] == ["check"]
    posts = handle(ctx._replace(final_round=True), _grade_checks(more_w2.requests))
    for post in posts:
        post.on_delivered()

    assert sorted(
        load_session_context("sess-churn", state_dir=state).injected
    ) == sorted([buf1, buf2, glob_id, ch0, ch1])


def test_multipage_root_preserves_wave0_key_order_for_nominations(
    tmp_path: Path,
) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    for idx in range(1, 15):
        write_item(
            synced,
            synced_id(idx),
            keywords=f"k{idx}, " * 12,
            summary=f"Buf {idx} " + "x" * 70,
        )
    for cidx in range(1, 7):
        cid = synced_id(100 + cidx)
        write_item(synced, cid, summary=f"Ch {cidx}")
        write_channel(
            synced,
            f"chan-{cidx}",
            f"Channel {cidx} " + "desc " * 18,
            [cid],
            scan="matched",
        )

    ctx = _ctx(tmp_path, cfg, session_id="sess-order", max_input_tokens=500)
    reqs = requests(ctx)
    label_reqs = [
        r for r in reqs if "(none on this page)" not in (r.system_prompt or "")
    ]
    assert len(label_reqs) >= 2
    first_req, second_req = label_reqs[0], label_reqs[1]
    first_slug = re.search(r"- (chan-\d+):", first_req.system_prompt or "").group(1)
    second_slug = re.search(r"- (chan-\d+):", second_req.system_prompt or "").group(1)

    attempt1 = []
    for r in reqs:
        if r.key == first_req.key:
            attempt1.append(BatchResult(r.key, err_record("model_busy", "busy")))
        elif r.key == second_req.key:
            attempt1.append(
                BatchResult(
                    r.key,
                    ok_record(json.dumps({"channels": [second_slug], "picks": []})),
                )
            )
        else:
            attempt1.append(
                BatchResult(r.key, ok_record(json.dumps({"channels": [], "picks": []})))
            )
    assert handle(ctx, attempt1).agentkit_helper_control == "retry_batch"

    reqs2 = requests(ctx)
    assert [r.key for r in reqs2] == [first_req.key]
    more = handle(
        ctx,
        (
            BatchResult(
                first_req.key,
                ok_record(json.dumps({"channels": [first_slug], "picks": []})),
            ),
        ),
    )
    assert [r.key for r in more.requests] == [
        f"channel:{first_slug}",
        f"channel:{second_slug}",
    ]


def test_multipage_check_partial_retry_and_body_edit_invalidation(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 13)]
    for item_id in ids:
        write_item(synced, item_id, body="word " * 150)

    ctx = _ctx(tmp_path, cfg, session_id="sess-chk", max_input_tokens=2500)
    scans = requests(ctx)
    checks = handle(
        ctx,
        [BatchResult(r.key, ok_record(json.dumps({"picks": ids}))) for r in scans],
    ).requests
    assert len(checks) >= 2

    first_ids = re.findall(r"^- (\S+) \[", checks[0].prompt, re.MULTILINE)
    retry = handle(
        ctx,
        (
            BatchResult(
                checks[0].key,
                ok_record(json.dumps({i: ["use", 8] for i in first_ids})),
            ),
            *(BatchResult(c.key, err_record("model_busy", "busy")) for c in checks[1:]),
        ),
    )
    assert retry.agentkit_helper_control == "retry_batch"

    reqs_cached = requests(ctx)
    assert [r.key for r in reqs_cached] == [c.key for c in checks[1:]]

    write_item(synced, first_ids[0], body="updated " * 90)
    reqs_edited = requests(ctx)
    assert checks[0].key in [r.key for r in reqs_edited]

    posts = handle(ctx._replace(final_round=True), _grade_checks(reqs_edited))
    for post in posts:
        post.on_delivered()
    assert sorted(load_session_context("sess-chk", state_dir=state).injected) == ids


def test_save_plan_retry_replays_all_waves_with_zero_model_calls(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    item_id = synced_id(1)
    write_item(synced, item_id, summary="Important note")

    ctx = _ctx(tmp_path, cfg, session_id="sess-save")
    assert [r.key for r in requests(ctx)] == ["root"]
    more = handle(
        ctx, (BatchResult("root", ok_record(json.dumps({"picks": [item_id]}))),)
    )
    assert [r.key for r in more.requests] == ["check"]

    (state / "sessions").write_text("not a folder", encoding="utf-8")
    retry = handle(ctx._replace(final_round=True), _grade_checks(more.requests))
    assert retry.agentkit_helper_control == "retry_batch"
    assert _progress_path(state, "sess-save").exists()

    (state / "sessions").unlink()
    sent = requests(ctx)
    assert getattr(sent, "agentkit_helper_control", None) == "send_posts"
    assert len(sent.posts) == 1
    for post in sent.posts:
        post.on_delivered()
    assert load_session_context("sess-save", state_dir=state).injected == (item_id,)
    assert not _progress_path(state, "sess-save").exists()


def test_mixed_cached_ok_and_permanent_error_keeps_cached_picks(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf_id, buf2_id, glob_id = synced_id(1), synced_id(3), synced_id(2)
    write_item(synced, buf_id, summary="Buf")
    write_item(synced, buf2_id, summary="Buf 2")
    write_item(synced, glob_id, summary="Glob")
    write_channel(synced, "global", "Global", [glob_id], scan="always")

    ctx = _ctx(tmp_path, cfg, session_id="sess-mix")
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    retry = handle(
        ctx,
        (
            BatchResult(
                "root", ok_record(json.dumps({"channels": [], "picks": [buf_id]}))
            ),
            BatchResult("global", err_record("timed_out", "slow")),
        ),
    )
    assert retry.agentkit_helper_control == "retry_batch"

    assert [r.key for r in requests(ctx)] == ["global"]
    more = handle(
        ctx, (BatchResult("global", err_record("input_too_large", "too big")),)
    )
    assert [r.key for r in more.requests] == ["check"]
    posts = handle(ctx._replace(final_round=True), _grade_checks(more.requests))
    for post in posts:
        post.on_delivered()
    assert load_session_context("sess-mix", state_dir=state).injected == (buf_id,)


def test_progress_invalidation_ttl_corrupt_final_round_replay_and_symlinks(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    buf_id, buf2_id, glob_id = synced_id(1), synced_id(3), synced_id(2)
    write_item(synced, buf_id, summary="Buf")
    write_item(synced, buf2_id, summary="Buf 2")
    write_item(synced, glob_id, summary="Glob")
    write_channel(synced, "global", "Global", [glob_id], scan="always")

    ctx = _ctx(tmp_path, cfg, session_id="sess-edge", prompt="Prompt A")
    batch_a = batch_fingerprint("sess-edge", ctx.events, None)
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    handle(
        ctx,
        (
            BatchResult(
                "root", ok_record(json.dumps({"channels": [], "picks": [buf_id]}))
            ),
            BatchResult("global", err_record("model_busy", "busy")),
        ),
    )
    prog_path = _progress_path(state, "sess-edge")
    assert prog_path.exists()

    assert (
        load_progress(
            state, "sess-edge", batch_a, now=time.time() + _PROGRESS_TTL_S + 5.0
        )
        == {}
    )
    assert not prog_path.exists()

    assert [r.key for r in requests(ctx)] == ["root", "global"]
    handle(
        ctx,
        (
            BatchResult(
                "root", ok_record(json.dumps({"channels": [], "picks": [buf_id]}))
            ),
            BatchResult("global", err_record("model_busy", "busy")),
        ),
    )
    ctx_b = _ctx(tmp_path, cfg, session_id="sess-edge", prompt="Prompt B")
    assert [r.key for r in requests(ctx_b)] == ["root", "global"]
    assert not prog_path.exists()

    prog_path.parent.mkdir(parents=True, exist_ok=True)
    prog_path.write_text("{corrupt json", encoding="utf-8")
    assert load_progress(state, "sess-edge", batch_a) == {}

    prog_path.unlink()
    assert [r.key for r in requests(ctx)] == ["root", "global"]
    handle(
        ctx,
        (
            BatchResult(
                "root", ok_record(json.dumps({"channels": [], "picks": [buf_id]}))
            ),
            BatchResult("global", err_record("model_busy", "busy")),
        ),
    )
    assert [r.key for r in requests(ctx._replace(final_round=True))] == ["global"]
    assert (
        handle(
            ctx._replace(final_round=True),
            (BatchResult("global", ok_record(json.dumps({"picks": [glob_id]}))),),
        )
        == ()
    )
    assert not prog_path.exists()

    assert [r.key for r in requests(ctx)] == ["root", "global"]
    more = handle(
        ctx,
        (
            BatchResult(
                "root", ok_record(json.dumps({"channels": [], "picks": [buf_id]}))
            ),
            BatchResult("global", ok_record(json.dumps({"picks": [glob_id]}))),
        ),
    )
    assert [r.key for r in more.requests] == ["check"]
    with _locked_session(state, "sess-edge") as st:
        st.read[buf_id] = {"sha256": "0" * 64, "read_seq": 1}
    replay_session(synced, None, session="sess-edge", state_dir=state)
    assert [r.key for r in requests(ctx)] == ["root"]

    decoy = tmp_path / "decoy.json"
    decoy.write_text('{"keep": true}', encoding="utf-8")
    sym_path = _progress_path(state, "sess-sym")
    sym_path.parent.mkdir(parents=True, exist_ok=True)
    sym_path.symlink_to(decoy)
    entry = ProgressEntry(digest="a" * 64, ok_row={"status": "ok"})
    assert load_progress(state, "sess-sym", "deadbeef") == {}
    save_progress(state, "sess-sym", "deadbeef", {"root": entry})
    clear_progress(state, "sess-sym")
    assert sym_path.is_symlink()
    assert decoy.read_text(encoding="utf-8") == '{"keep": true}'
