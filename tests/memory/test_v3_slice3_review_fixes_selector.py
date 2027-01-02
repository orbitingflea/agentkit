"""Regression tests for Slice 3 review findings (selector, format, snapshot, plugin)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.agent._limits import check_input_limit
from agentkit.agent._types import AllowlistTools
from agentkit.helper._stateless import _prepare_stateless_prompts
from agentkit.memory import (
    ConflictRecord,
    StoreLayout,
    format_conflicts_json,
    load_selector_snapshot,
)
from agentkit.memory._selector_check import build_check_specs
from agentkit.memory._selector_format import (
    _est_tokens,
    available_input_tokens,
    format_catalog_line,
    paginate_channel_requests,
    paginate_root_requests,
)
from agentkit.memory._selector_parse import (
    merge_channel_nominations,
    parse_channel_reply,
    parse_check_reply,
    parse_root_reply,
)
from agentkit.memory._selector_runtime import (
    _MAX_RUN_CACHE,
    SelectorRunState,
    cache_get,
    cache_pop,
    cache_put,
)
from agentkit.memory._session_state import (
    SessionTask,
    _load_session_state,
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

TS = "2026-12-13T20:15:00Z"


def test_i01_mixed_ok_and_permanent_error_keeps_valid_picks_without_retry(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    s_buf, s_glob = synced_id(1), synced_id(2)
    write_item(synced, s_buf, summary="Buffered note")
    write_item(synced, s_glob, summary="Global rule")
    write_channel(synced, "global", "Global", [s_glob], scan="always")

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-i01",
            "cwd": str(tmp_path),
            "prompt": "Check",
        },
    )
    ctx = SelectorCtx(events=events, cursor=None, options={"host_config": str(cfg)})
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["root", "global"]

    mixed = (
        BatchResult("root", _ok(json.dumps({"channels": [], "picks": [s_buf]}))),
        BatchResult("global", _err("input_too_large", "too big")),
    )
    posts = handle_checked(ctx, mixed)
    assert isinstance(posts, tuple) and len(posts) == 1
    assert s_buf in posts[0].text
    logs = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(r.get("status") == "partial_scan" for r in logs)


def test_i02_malformed_root_replies_rejected_and_retried(tmp_path: Path) -> None:
    for bad in (
        '{"picks": null}',
        '{"channels": null, "picks": []}',
        '{"channels": ["backend"], "picks": null}',
        "{}",
    ):
        assert parse_root_reply(bad) is None

    cfg, synced, _, state = write_paths_config(tmp_path)
    s1 = synced_id(1)
    write_item(synced, s1, summary="Buf")
    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-i02",
                "cwd": str(tmp_path),
                "prompt": "Hi",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["root"]
    res = handle(ctx, (BatchResult("root", _ok('{"picks": null}')),))
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert _load_session_state(_session_path(state, "sess-i02")).round == 0


def test_i05_pagination_strictly_respects_token_budget_with_huge_delta_and_long_lines(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2 = synced_id(1), synced_id(2)
    write_item(synced, s1, keywords="k " * 40, summary="s " * 60)
    write_item(synced, s2, keywords="m " * 40, summary="t " * 60)
    write_channel(synced, "ch1", "Label " + "x" * 200, [s2], scan="matched")
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)

    huge_ctx = "Workspace cwd: /w\nRecent session activity:\n" + ("delta line\n" * 5000)
    budget = available_input_tokens(600)
    buf_items = [
        (
            s1,
            format_catalog_line(s1, "2026-12-13", "k " * 40, "s " * 60, is_buffer=True),
        )
    ]
    root_pages = paginate_root_requests(
        [snap.routing.channels["ch1"]],
        buf_items,
        huge_ctx,
        max_input_tokens=600,
    )
    assert root_pages
    for page in root_pages:
        assert _est_tokens(page.system_prompt) + _est_tokens(page.user_prompt) <= budget

    ch_pages = paginate_channel_requests(
        "ch1",
        [(s2, "x" * 2000)],
        huge_ctx,
        key_prefix="channel:ch1",
        max_input_tokens=600,
    )
    assert ch_pages
    for page in ch_pages:
        assert _est_tokens(page.system_prompt) + _est_tokens(page.user_prompt) <= budget

    # Without these tags, the model answers the request of the session instead of picking.
    for page in (*root_pages, *ch_pages):
        assert page.user_prompt.startswith("<agent_session>\n...")
        _, reply_format = page.user_prompt.split("\n</agent_session>\n\n")
        assert reply_format.startswith("Reply with JSON only:")

    assert (
        paginate_channel_requests(
            "ch1", [(s2, "short")], "ctx", key_prefix="c", max_input_tokens=50
        )
        == []
    )
    assert available_input_tokens(50) <= 50


@pytest.mark.parametrize(
    ("channel_count", "asked"), [(20, "16"), (16, "16"), (3, "3"), (0, None)]
)
def test_root_prompt_asks_to_rank_no_more_channels_than_it_lists(
    tmp_path: Path, channel_count: int, asked: str | None
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    for n in range(channel_count):
        write_item(synced, synced_id(n + 1))
        write_channel(synced, f"ch-{n}", "Label", [synced_id(n + 1)], scan="matched")
    write_item(synced, synced_id(99))
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    channels = [ch for ch in snap.routing.channels.values() if ch.scan == "matched"]
    assert len(channels) == channel_count
    (page,) = paginate_root_requests(channels, [("s-new", "- s-new: note")], "ctx")
    assert "\nChannels:\n" in page.system_prompt
    if asked is None:
        assert "Always name" not in page.system_prompt
        assert "(none on this page)" in page.system_prompt
        assert '"channels"' not in page.user_prompt
        assert page.channel_slugs == frozenset()
    else:
        assert f"rank the {asked} channels" in page.system_prompt
        assert f"Always name {asked}." in page.system_prompt
        assert '"channels"' in page.user_prompt
        assert page.channel_slugs == {ch.slug for ch in channels}


def test_root_pages_without_channels_fit_tight_budget_and_cannot_nominate_channels(
    tmp_path: Path,
) -> None:
    buf_id = synced_id(1)
    buf_line = format_catalog_line(
        buf_id, "2027-01-02", "short", "Short note", is_buffer=True
    )
    tight_pages = paginate_root_requests(
        [], [(buf_id, buf_line)], "Workspace cwd: /w", prompt_budget=250
    )
    assert len(tight_pages) == 1
    assert tight_pages[0].item_ids == frozenset({buf_id})
    assert tight_pages[0].channel_slugs == frozenset()
    assert '"channels"' not in tight_pages[0].user_prompt
    assert (
        _est_tokens(tight_pages[0].system_prompt)
        + _est_tokens(tight_pages[0].user_prompt)
        <= 250
    )

    cfg, synced, _, _ = write_paths_config(tmp_path)
    ch_item = synced_id(2)
    other_item = synced_id(3)
    write_item(synced, ch_item, summary="Channel A note")
    write_item(synced, other_item, summary="Channel B note")
    write_channel(synced, "alpha", "Alpha channel", [ch_item], scan="matched")
    write_channel(synced, "beta", "Beta channel", [other_item], scan="matched")
    buf_ids = [synced_id(n) for n in range(10, 26)]
    for bid in buf_ids:
        write_item(synced, bid, keywords="buf " * 15, summary="Buffered " * 15)

    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-no-ch-page",
                "cwd": str(tmp_path),
                "prompt": "Check",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg), "max_channels": 1},
        max_input_tokens=600,
    )
    reqs = requests(ctx)
    root_reqs = [r for r in reqs if r.key.startswith("root")]
    assert len(root_reqs) >= 2
    with_ch = [r for r in root_reqs if "(none on this page)" not in r.system_prompt]
    without_ch = [r for r in root_reqs if "(none on this page)" in r.system_prompt]
    assert with_ch and without_ch
    for r in without_ch:
        assert '"channels"' not in r.prompt

    batch = [
        BatchResult(
            r.key,
            _ok(
                json.dumps(
                    {"channels": ["alpha", "beta"], "picks": []}
                    if r in with_ch
                    else {"channels": ["beta"], "picks": []}
                )
            ),
        )
        for r in root_reqs
    ]
    more = handle(ctx, tuple(batch))
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"
    assert [r.key for r in more.requests] == ["channel:alpha"]


def test_channel_nominations_merge_known_names_by_their_best_rank() -> None:
    known = {f"c{n}" for n in range(20)}
    first = ["c0", "unknown", *(f"c{n}" for n in range(2, 18))]
    merged = merge_channel_nominations([first, ["c1", "c0"]], known)
    assert merged == ("c0", "c1", *(f"c{n}" for n in range(2, 12)))
    assert merge_channel_nominations([first], known, limit=4) == (
        "c0",
        "c2",
        "c3",
        "c4",
    )


def test_i13_reply_validation_rejects_items_not_presented_on_page(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    s_buf, s_glob, s_unopened = synced_id(1), synced_id(2), synced_id(3)
    _, r_buf = write_item(synced, s_buf, summary="Buffered")
    write_item(synced, s_glob, summary="Global")
    _, r_un = write_item(synced, s_unopened, summary="Unopened conflict partner")
    write_channel(synced, "global", "Global", [s_glob], scan="always")
    write_channel(synced, "secret", "Secret", [s_unopened], scan="matched")
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=s_buf, id_b=s_unopened, rev_a=r_buf, rev_b=r_un, noted_at=TS
                )
            ]
        ),
        encoding="utf-8",
    )

    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-i13",
                "cwd": str(tmp_path),
                "prompt": "Test",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
        final_round=True,
    )
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["root", "global"]
    # `root` hallucinates `s_glob` (other page) and `s_unopened` (conflict partner, unopened).
    posts = handle(
        ctx,
        (
            BatchResult(
                "root",
                _ok(json.dumps({"channels": [], "picks": [s_glob, s_unopened]})),
            ),
            BatchResult("global", _ok(json.dumps({"picks": []}))),
        ),
    )
    assert posts == ()
    logs = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    root_log = next(r for r in logs if r.get("batch_key") == "root")
    assert set(root_log["unknown_ids"]) == {s_glob, s_unopened}


def test_i20_wave1_cache_eviction_requests_retry_instead_of_partial_delivery(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    s_buf, s_be = synced_id(1), synced_id(2)
    write_item(synced, s_buf, summary="Wave 0 buffer")
    write_item(synced, s_be, summary="Wave 1 backend")
    write_channel(synced, "backend", "Backend", [s_be], scan="matched")

    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-i20",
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
    more = handle(
        ctx,
        (
            BatchResult(
                "root",
                _ok(json.dumps({"channels": ["backend"], "picks": [s_buf]})),
            ),
        ),
    )
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"

    # Evict all cache entries before Wave 1 arrives.
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    for i in range(_MAX_RUN_CACHE + 5):
        cache_put(
            (str(state), f"other-{i}", f"tok-{i}"),
            SelectorRunState(
                snapshot=snap,
                cwd="",
                repo="",
                turn_context="",
                task=SessionTask(),
                wave_index=1,
            ),
        )
    res = handle(
        ctx,
        (BatchResult("channel:backend", _ok(json.dumps({"picks": [s_be]}))),),
    )
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert "wave0_state_lost" in res.reason
    for i in range(_MAX_RUN_CACHE + 5):
        cache_pop((str(state), f"other-{i}", f"tok-{i}"))
    assert cache_get((str(state), "other-0", "tok-0")) is None


def test_scan_replies_keep_the_reply_order_and_drop_old_grades() -> None:
    reply = '{"picks": [["s-03k9ma10002", NaN], "s-03k9ma10001", "s-03k9ma10002", 7]}'
    assert parse_channel_reply(reply) == ("s-03k9ma10002", "s-03k9ma10001")
    parsed = parse_root_reply('{"channels": ["ops", "backend"], "picks": []}')
    assert parsed is not None and parsed.channels == ("ops", "backend")


def test_check_reply_rounds_scores_down_and_ignores_values_without_a_score() -> None:
    reply = """Here is the JSON:
```json
{"a": ["none", 0], "b": ["edit x", 3.9], "c": 7, "d": ["edit y", NaN], "e": ["none"]}
```"""
    assert parse_check_reply(reply) == {"a": 0, "b": 3, "c": 7}
    assert parse_check_reply("{}") is None
    assert parse_check_reply("no JSON") is None


def test_check_reply_rejects_scores_outside_0_to_10() -> None:
    reply = json.dumps(
        {
            "low": ["none", -1],
            "neg_frac": ["none", -0.1],
            "zero": ["none", 0],
            "ten": ["edit", 10],
            "ten_float": ["edit", 10.0],
            "above_frac": ["edit", 10.5],
            "high": ["edit", 100],
            "huge_pos": ["edit", 10**400],
            "huge_neg": ["none", -(10**400)],
            "flag": ["edit", True],
        }
    )
    assert parse_check_reply(reply) == {"zero": 0, "ten": 10, "ten_float": 10}
    assert parse_check_reply(json.dumps({"high": ["edit", 100]})) is None
    assert parse_check_reply(json.dumps({"low": ["none", -1]})) is None
    assert parse_check_reply(json.dumps({"huge": ["edit", 10**400]})) is None


def test_build_check_specs_accounts_for_nul_and_surrogate_sanitization(
    tmp_path: Path,
) -> None:
    _, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 12)]
    for item_id in ids:
        write_item(synced, item_id, body=("x\x00" * 200))
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    rules_with_nuls = "rule\x00" * 1000
    session_with_nuls = "Workspace cwd: /w\n" + ("s\x00\ud800" * 200)
    tools = AllowlistTools({}, (), False)

    for runner, model, max_in, prompt_budget in (
        ("claude", "claude-haiku-5-5", 10_000, 9_000),
        ("codex", "gpt-5", 13_002, 9_000),
    ):
        pages = build_check_specs(
            ids,
            snap,
            state_dir=state,
            session_id="sess-nul",
            session=session_with_nuls,
            rules=rules_with_nuls,
            prompt_budget=prompt_budget,
        )
        for page in pages:
            sys_prompt, prompt = _prepare_stateless_prompts(
                {"launch": {"runner": runner, "model": model}},
                page.system_prompt,
                page.user_prompt,
                preserve_empty_sys=True,
            )
            blocked = check_input_limit(
                model,
                max_in,
                prompt,
                system_prompt=sys_prompt,
                tools=tools,
            )
            assert blocked is None, getattr(blocked, "error_message", "")
        assert len(pages) > 1
        assert sorted(i for p in pages for i in p.item_ids) == ids

    assert (
        build_check_specs(
            ids[:1],
            snap,
            state_dir=state,
            session_id="sess-nul",
            session="Workspace cwd: /w",
            rules="\x00" * 5_000,
            prompt_budget=9_000,
        )
        == []
    )
