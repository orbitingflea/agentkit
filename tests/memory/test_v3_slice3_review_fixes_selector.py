"""Regression tests for Slice 3 review findings (selector, format, snapshot, plugin)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.memory import (
    ConflictRecord,
    Pool,
    StoreLayout,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    init_v3_pool,
    load_selector_snapshot,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._selector_format import (
    _est_tokens,
    available_input_tokens,
    format_catalog_line,
    paginate_channel_requests,
    paginate_root_requests,
)
from agentkit.memory._selector_parse import parse_channel_reply, parse_root_reply
from agentkit.memory._selector_runtime import (
    _MAX_RUN_CACHE,
    SelectorRunState,
    cache_get,
    cache_pop,
    cache_put,
)
from agentkit.memory._session_state import (
    _clamp_grade,
    _load_session_state,
    _session_path,
)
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
        duration_ms=50,
        usage=SimpleNamespace(input_tokens=40, output_tokens=10),
    )


def _err(kind: str, msg: str = "err") -> SimpleNamespace:
    return SimpleNamespace(
        status="error",
        reply=None,
        error_kind=kind,
        error_message=msg,
        duration_ms=50,
        usage=SimpleNamespace(),
    )


def test_i01_mixed_ok_and_permanent_error_keeps_valid_picks_without_retry(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_buf, s_glob = _sid(1), _sid(2)
    _write_item(synced, s_buf, summary="Buffered note")
    _write_item(synced, s_glob, summary="Global rule")
    _write_channel(synced, "global", "Global", [s_glob], scan="always")

    events = (
        {
            "event": "PromptSubmit",
            "session_id": "sess-i01",
            "cwd": str(tmp_path),
            "prompt": "Check",
        },
    )
    ctx = _Ctx(
        events=events, cursor=None, options={"host_config": str(cfg)}, final_round=True
    )
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["root", "global"]

    mixed = (
        _BatchResult("root", _ok(json.dumps({"channels": [], "picks": [[s_buf, 3]]}))),
        _BatchResult("global", _err("input_too_large", "too big")),
    )
    posts = handle(ctx, mixed)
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
        '{"ids": null}',
        '{"channels": null, "picks": []}',
        '{"channels": ["backend"], "picks": null}',
        "{}",
    ):
        assert parse_root_reply(bad).parsed is False

    cfg, synced, _, state = _make_cfg(tmp_path)
    s1 = _sid(1)
    _write_item(synced, s1, summary="Buf")
    ctx = _Ctx(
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
    res = handle(ctx, (_BatchResult("root", _ok('{"picks": null}')),))
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert _load_session_state(_session_path(state, "sess-i02")).round == 0


def test_i05_pagination_strictly_respects_token_budget_with_huge_delta_and_long_lines(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2 = _sid(1), _sid(2)
    _write_item(synced, s1, keywords="k " * 40, summary="s " * 60)
    _write_item(synced, s2, keywords="m " * 40, summary="t " * 60)
    _write_channel(synced, "ch1", "Label " + "x" * 200, [s2], scan="matched")
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_all=True
    )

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
        "Label",
        [(s2, "x" * 2000)],
        huge_ctx,
        key_prefix="channel:ch1",
        max_input_tokens=600,
    )
    assert ch_pages
    for page in ch_pages:
        assert _est_tokens(page.system_prompt) + _est_tokens(page.user_prompt) <= budget

    assert (
        paginate_channel_requests(
            "ch1", "Label", [(s2, "short")], "ctx", key_prefix="c", max_input_tokens=50
        )
        == []
    )
    assert available_input_tokens(50) <= 50


def test_root_and_channel_prompts_use_unified_two_grade_spec(
    tmp_path: Path,
) -> None:
    cfg, synced, _, _ = _make_cfg(tmp_path)
    s_glob, s_be = _sid(1), _sid(2)
    _write_item(synced, s_glob, summary="Standing workflow rule")
    _write_item(synced, s_be, summary="Backend rule")
    _write_channel(synced, "global", "Global standing rules", [s_glob], scan="always")
    _write_channel(synced, "backend", "Backend APIs", [s_be], scan="matched")

    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-two-grade-prompt",
                "cwd": str(tmp_path),
                "prompt": "Fix backend",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
        final_round=False,
    )
    w0 = requests(ctx)
    by_key = {r.key: r for r in w0}
    assert set(by_key) == {"root", "global"}
    root_sys = by_key["root"].system_prompt or ""
    assert "3=required rule/blocker, 2=directly relevant" in root_sys
    assert "Skip general background." in root_sys
    assert (
        'Reply with JSON only: {"channels": ["slug1", "slug2"], "picks": [["<id>", <2-3>], ...]}.'
        in by_key["root"].prompt
    )
    glob_sys = by_key["global"].system_prompt or ""
    assert (
        "Score each pick `[id, grade]` where 3 = directly required rule or blocker for this turn, "
        "2 = strongly relevant to this specific task."
    ) in glob_sys
    assert "Do not pick general background or loosely related items." in glob_sys
    assert (
        'Reply with JSON only: {"picks": [["<id>", <2-3>], ...]}.'
        in by_key["global"].prompt
    )

    more = handle(
        ctx,
        (
            _BatchResult(
                "root", _ok(json.dumps({"channels": ["backend"], "picks": []}))
            ),
            _BatchResult("global", _ok(json.dumps({"picks": [[s_glob, 1]]}))),
        ),
    )
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"
    assert [r.key for r in more.requests] == ["channel:backend"]
    be_sys = more.requests[0].system_prompt or ""
    assert (
        "Score each pick `[id, grade]` where 3 = directly required rule or blocker for this turn, "
        "2 = strongly relevant to this specific task."
    ) in be_sys
    assert "Do not pick general background or loosely related items." in be_sys
    assert (
        'Reply with JSON only: {"picks": [["<id>", <2-3>], ...]}.'
        in more.requests[0].prompt
    )

    posts = handle(
        ctx._replace(final_round=True),
        (_BatchResult("channel:backend", _ok(json.dumps({"picks": [[s_be, 2]]}))),),
    )
    assert len(posts) == 1
    assert s_be in posts[0].text
    assert s_glob not in posts[0].text


def test_overflow_cli_subcommand_is_removed() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["overflow", "deadbeef"])
    assert exc_info.value.code == 2


def test_i13_reply_validation_rejects_items_not_presented_on_page(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_buf, s_glob, s_unopened = _sid(1), _sid(2), _sid(3)
    _, r_buf = _write_item(synced, s_buf, summary="Buffered")
    _write_item(synced, s_glob, summary="Global")
    _, r_un = _write_item(synced, s_unopened, summary="Unopened conflict partner")
    _write_channel(synced, "global", "Global", [s_glob], scan="always")
    _write_channel(synced, "secret", "Secret", [s_unopened], scan="matched")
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

    ctx = _Ctx(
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
            _BatchResult(
                "root",
                _ok(
                    json.dumps(
                        {"channels": [], "picks": [[s_glob, 3], [s_unopened, 3]]}
                    )
                ),
            ),
            _BatchResult("global", _ok(json.dumps({"picks": []}))),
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
    cfg, synced, _, state = _make_cfg(tmp_path)
    s_buf, s_be = _sid(1), _sid(2)
    _write_item(synced, s_buf, summary="Wave 0 buffer")
    _write_item(synced, s_be, summary="Wave 1 backend")
    _write_channel(synced, "backend", "Backend", [s_be], scan="matched")

    ctx = _Ctx(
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
            _BatchResult(
                "root",
                _ok(json.dumps({"channels": ["backend"], "picks": [[s_buf, 3]]})),
            ),
        ),
    )
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"

    # Evict all cache entries before Wave 1 arrives.
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=False
    )
    for i in range(_MAX_RUN_CACHE + 5):
        cache_put(
            (str(state), f"other-{i}", f"tok-{i}"),
            SelectorRunState(
                snapshot=snap, cwd="", repo="", turn_context="", wave_index=1
            ),
        )
    res = handle(
        ctx._replace(final_round=True),
        (_BatchResult("channel:backend", _ok(json.dumps({"picks": [[s_be, 3]]}))),),
    )
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert "wave0_state_lost" in res.reason
    for i in range(_MAX_RUN_CACHE + 5):
        cache_pop((str(state), f"other-{i}", f"tok-{i}"))
    assert cache_get((str(state), "other-0", "tok-0")) is None


def test_i21_i30_unified_clamp_grade_and_non_finite_json_floats() -> None:
    assert _clamp_grade(2.6) == 3
    assert _clamp_grade(3.0) == 3
    assert _clamp_grade(0) == 1
    assert _clamp_grade(float("nan")) == 2
    assert _clamp_grade(float("inf")) == 2
    assert _clamp_grade(float("-inf")) == 2

    parsed_ch = parse_channel_reply(
        '{"picks": [["s-03k9ma10001", NaN], ["s-03k9ma10002", Infinity], ["s-03k9ma10003", -Infinity], ["s-03k9ma10004", 2.6]]}'
    )
    assert parsed_ch.parsed is True
    assert [(p.id, p.grade) for p in parsed_ch.picks] == [
        ("s-03k9ma10001", 2),
        ("s-03k9ma10002", 2),
        ("s-03k9ma10003", 2),
        ("s-03k9ma10004", 3),
    ]
    parsed_root = parse_root_reply('{"channels": [["backend", NaN]], "picks": []}')
    assert parsed_root.parsed is True
    assert parsed_root.channels == (("backend", 2),)
