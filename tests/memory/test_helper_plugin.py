"""Behavioral tests for `agentkit.memory.helper_plugin` on v3 pools."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import Mock

import pytest

from agentkit.memory import (
    Pool,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    encode_base32,
    format_item,
    init_v3_pool,
    load_session_context,
    read_item,
    replay_session,
)
from agentkit.memory._delivery import plan_delivery
from agentkit.memory._delivery_state import confirm_posts
from agentkit.memory._session_state import (
    SessionDelivery,
    _load_session_state,
    _locked_session,
    _session_path,
)
from agentkit.memory._write import NewItem, write_item
from agentkit.memory.helper_plugin import PLUGIN, handle, requests
from tests.memory._support import (
    BatchResult,
    handle_checked,
    host_config,
    write_paths_config,
)

S1 = "s-03k9ma10001"
S999 = "s-03k9ma1zzzz"
L1 = "l-03k9ma10001"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


class _Cursor(NamedTuple):
    path: Path
    total_lines: int
    size_bytes: int
    last_seen_line: int
    committed_line: int = 0
    delta: str = ""


class _Ctx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]
    delivered_receipts: tuple[str, ...] = ()
    final_round: bool = False


def _handle_root(ctx: _Ctx, record: Any) -> Any:
    """Build Wave 0, answer its only `root` request with `record`, and finish the run."""
    assert [r.key for r in requests(ctx)] == ["root"]
    return handle_checked(ctx, (BatchResult("root", record),))


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "alpha, beta",
    summary: str = "Example summary",
    body: str = "Durable fact body.",
) -> Path:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    if not (pool_root / "v3" / "items").is_dir():
        init_v3_pool(pool_root, pool)
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(
        format_item(
            item_id, keywords, summary, [SRC], body, as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    return path


def _ok_record(
    reply: str,
    *,
    duration_ms: int = 1200,
    input_tokens: int = 50,
    cache_read_tokens: int = 9000,
    output_tokens: int = 40,
    context_tokens: int = 9050,
) -> SimpleNamespace:
    return SimpleNamespace(
        status="ok",
        reply=reply,
        error_kind=None,
        error_message="",
        duration_ms=duration_ms,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=0,
            output_tokens=output_tokens,
            context_tokens=context_tokens,
        ),
    )


def _err_record(
    error_kind: str = "timed_out",
    error_message: str = "selector exceeded 60s",
    duration_ms: int = 60000,
) -> SimpleNamespace:
    return SimpleNamespace(
        status="error",
        reply=None,
        error_kind=error_kind,
        error_message=error_message,
        duration_ms=duration_ms,
        usage=SimpleNamespace(),
    )


def _read_selector_log(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "selector.jsonl"
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_plugin_needs_its_own_stateless_helper(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert PLUGIN.mcp_tools == ()
    assert PLUGIN.handle is handle
    assert PLUGIN.requests is requests
    ctx = _Ctx(events=(), cursor=None, options={})
    assert PLUGIN.preamble(ctx) == ""
    assert PLUGIN.prompt(ctx) is None
    assert "needs its own helper with stateless = true" in caplog.text


def test_handle_delivers_replays_and_logs_telemetry(tmp_path: Path) -> None:
    cfg, synced, local, state_dir = write_paths_config(tmp_path)
    _write_item(synced, S1, keywords="alpha", summary="Alpha rule")
    _write_item(local, L1, keywords="beta", summary="Beta fact")
    transcript = tmp_path / "sess.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")

    ctx1 = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-rot",
                "launch": "t3-thread",
                "cwd": str(tmp_path),
                "prompt": "Check rules",
                "transcript_path": str(transcript),
            },
        ),
        cursor=_Cursor(transcript, 2, 100, 0, delta="User: Check rules"),
        options={"host_config": str(cfg)},
    )
    posts1 = _handle_root(ctx1, _ok_record(json.dumps({"picks": [S1, S999]})))
    assert len(posts1) == 1
    assert S1 in posts1[0].text
    assert S999 not in posts1[0].text
    posts1[0].on_delivered()
    assert load_session_context("sess-rot", state_dir=state_dir).injected == (S1,)

    ctx2 = ctx1._replace(events=({**ctx1.events[0], "prompt": "Check facts"},))
    posts2 = _handle_root(
        ctx2, _ok_record(f'```json\n{{"picks": ["{S1}", "{L1}"]}}\n```')
    )
    assert len(posts2) == 1
    assert S1 not in posts2[0].text
    assert L1 in posts2[0].text
    posts2[0].on_delivered()
    assert load_session_context("sess-rot", state_dir=state_dir).injected == (S1, L1)

    read_item(synced, local, L1, session="sess-rot", state_dir=state_dir)
    replayed = replay_session(synced, local, session="sess-rot", state_dir=state_dir)
    assert [m.id for m in replayed.replayed_items] == [L1]

    logs = _read_selector_log(state_dir)
    assert [r.get("unknown_ids") for r in logs] == [
        [S999],
        [],
        None,
        [S1],
        [],
        None,
    ]
    assert [r.get("newly_injected") for r in logs] == [
        None,
        None,
        [S1],
        None,
        None,
        [L1],
    ]


def test_error_and_empty_reply_retry_the_batch_and_log_audit_row(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state_dir = write_paths_config(tmp_path)
    _write_item(synced, S1)
    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-err",
                "launch": "interactive-cli",
                "cwd": str(tmp_path),
                "prompt": "hello",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    for record in (_err_record("timed_out", "60s timeout"), _ok_record("   ")):
        retry = _handle_root(ctx, record)
        assert retry.agentkit_helper_control == "retry_batch"
        assert retry.reason == "partial_scan: root"
    assert load_session_context("sess-err", state_dir=state_dir).injected == ()
    logs = _read_selector_log(state_dir)
    assert [(r["status"], r.get("error_kind")) for r in logs] == [
        ("error", "timed_out"),
        ("partial_scan", None),
        ("error", "empty_reply"),
        ("partial_scan", None),
    ]


def _resumed_posts(ctx: _Ctx) -> Any:
    """Return the saved posts that `requests` sends without a model call."""
    resumed: Any = requests(ctx)
    assert resumed.agentkit_helper_control == "send_posts"
    return resumed.posts


def _large_batch(tmp_path: Path, count: int) -> tuple[_Ctx, Any, list[str], Path]:
    """Return a context, a reply that picks `count` items, their IDs, and the state folder."""
    cfg, synced, _, state_dir = write_paths_config(tmp_path)
    ids = [f"s-03k9ma1{encode_base32(idx, 4)}" for idx in range(1, count + 1)]
    for item_id in ids:
        _write_item(
            synced,
            item_id,
            body="Body text " + ("y" * 350),
        )
    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-large",
                "launch": "t3-delegate",
                "cwd": str(tmp_path),
                "prompt": "Big task",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    return ctx, _ok_record(json.dumps({"picks": ids})), ids, state_dir


def _delivered_ids(state_dir: Path) -> list[str]:
    return [
        i for r in _read_selector_log(state_dir) for i in r.get("newly_injected", ())
    ]


@pytest.mark.parametrize("receipt_saved", [True, False])
def test_retry_after_partial_delivery_sends_exactly_the_remaining_posts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, receipt_saved: bool
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 90)
    posts = _handle_root(ctx, reply)
    assert len(posts) >= 3
    for post in posts:
        assert len(post.text.encode("utf-16-le")) // 2 <= 8500
        assert len(post.text.encode("utf-8")) <= 60_000
    if receipt_saved:
        posts[0].on_delivered()

    # The saved plan is enough for the retry, so it does not read the pool again.
    monkeypatch.setattr(
        "agentkit.memory.helper_plugin.load_selector_snapshot",
        Mock(side_effect=OSError("pool is not readable")),
    )
    retry_ctx = ctx._replace(delivered_receipts=(posts[0].key,))
    retry_posts = _resumed_posts(retry_ctx)
    assert [(p.key, p.text) for p in retry_posts] == [
        (p.key, p.text) for p in posts[1:]
    ]
    for post in retry_posts:
        post.on_delivered()

    combined = "\n".join(p.text for p in posts)
    assert all(item_id in combined for item_id in ids)
    injected = load_session_context("sess-large", state_dir=state_dir).injected
    assert sorted(injected) == sorted(_delivered_ids(state_dir)) == sorted(ids)
    state = _load_session_state(_session_path(state_dir, "sess-large"))
    assert state.round == 1
    assert requests(retry_ctx) == ()


def test_unsent_posts_go_out_before_the_posts_of_a_changed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 90)
    late_id = "s-03k9ma1zzzz"
    _write_item(tmp_path / "synced", late_id)
    posts = _handle_root(ctx, reply)
    posts[0].on_delivered()

    # The session wrote more before the retry, so the batch is not the same any more.
    grown = ctx._replace(events=(*ctx.events, {**ctx.events[0], "prompt": "More"}))
    with monkeypatch.context() as broken:
        broken.setattr(
            "agentkit.memory.helper_plugin.load_selector_snapshot",
            Mock(side_effect=OSError("pool is not readable")),
        )
        assert [p.key for p in _resumed_posts(grown)] == [p.key for p in posts[1:]]
    picks = [ids[-1], late_id]
    retry_posts = _handle_root(grown, _ok_record(json.dumps({"picks": picks})))
    assert [(p.key, p.text) for p in retry_posts[:-1]] == [
        (p.key, p.text) for p in posts[1:]
    ]
    assert late_id in retry_posts[-1].text and ids[-1] not in retry_posts[-1].text
    for post in retry_posts:
        post.on_delivered()
    assert sorted(_delivered_ids(state_dir)) == sorted([*ids, late_id])
    assert _load_session_state(_session_path(state_dir, "sess-large")).round == 1


def test_every_post_of_a_very_large_batch_is_recorded(tmp_path: Path) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 900)
    posts = handle_checked(ctx, [BatchResult(r.key, reply) for r in requests(ctx)])
    assert len(posts) > 32
    for post in posts:
        post.on_delivered()
    injected = load_session_context("sess-large", state_dir=state_dir).injected
    assert sorted(injected) == sorted(_delivered_ids(state_dir)) == sorted(ids)


def _mark_read(state_dir: Path, ids: list[str]) -> None:
    with _locked_session(state_dir, "sess-large") as st:
        for seq, item_id in enumerate(ids, start=1):
            st.read[item_id] = {"sha256": "", "read_seq": seq}


def test_compaction_replays_unsent_posts_instead_of_sending_them(
    tmp_path: Path,
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 90)
    posts = _handle_root(ctx, reply)
    posts[0].on_delivered()
    # A card of an unsent post changes before the compaction.
    _write_item(tmp_path / "synced", ids[-1], summary="Newest text")

    replayed = replay_session(
        tmp_path / "synced", None, session="sess-large", state_dir=state_dir
    )
    unread = [item_id for item_id in ids if f"- {item_id} " in posts[0].text]
    unsent = [item_id for item_id in ids if item_id not in unread]
    assert unread and sorted(m.id for m in replayed.replayed_items) == unsent
    assert all(replayed.text.count(f"- {item_id} ") == 1 for item_id in unsent)
    assert "Newest text" in replayed.text
    assert sorted(_delivered_ids(state_dir)) == ids
    assert requests(ctx) == ()

    # The replay counts as delivery, so a new batch sends only the cards that it dropped.
    grown = ctx._replace(events=(*ctx.events, {**ctx.events[0], "prompt": "More"}))
    text = "\n".join(post.text for post in _handle_root(grown, reply))
    assert [item_id for item_id in ids if f"- {item_id} " in text] == unread


def test_replay_that_exceeds_one_hook_reply_sends_the_other_cards_as_posts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 90)
    for post in _handle_root(ctx, reply):
        post.on_delivered()
    _mark_read(state_dir, ids)
    limit = 12_000
    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", limit)
    replayed = replay_session(
        tmp_path / "synced", None, session="sess-large", state_dir=state_dir
    )
    assert 0 < len(json.dumps(replayed.text)) <= limit
    shown = [m.id for m in replayed.replayed_items]
    assert load_session_context("sess-large", state_dir=state_dir).injected == tuple(
        shown
    )

    posts = _resumed_posts(ctx)
    text = "\n".join([replayed.text, *(p.text for p in posts)])
    assert shown and all(text.count(f"- {item_id} ") == 1 for item_id in ids)
    for post in posts:
        assert len(post.text.encode("utf-16-le")) // 2 <= 8500
        post.on_delivered()
    injected = load_session_context("sess-large", state_dir=state_dir).injected
    assert sorted(injected) == ids and requests(ctx) == ()


def test_replay_while_a_batch_is_planned_loses_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 90)
    for post in _handle_root(ctx, reply):
        post.on_delivered()
    _mark_read(state_dir, ids)
    _write_item(tmp_path / "synced", S999)  # The only item that is left to scan.
    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", 12_000)
    texts: list[str] = []

    def _replay() -> None:
        plan = replay_session(
            tmp_path / "synced", None, session="sess-large", state_dir=state_dir
        )
        texts.append(plan.text)

    hook = threading.Thread(target=_replay)

    def _plan_during_replay(*args: Any, **kwargs: Any) -> Any:
        hook.start()
        hook.join(timeout=0.1)
        return plan_delivery(*args, **kwargs)

    monkeypatch.setattr(
        "agentkit.memory._selector_runtime.plan_delivery", _plan_during_replay
    )
    grown = ctx._replace(events=(*ctx.events, {**ctx.events[0], "prompt": "More"}))
    assert _handle_root(grown, reply) == ()
    hook.join()

    text = "\n".join([*texts, *(p.text for p in _resumed_posts(grown))])
    assert all(text.count(f"- {item_id} ") == 1 for item_id in ids)


def test_unsaved_delivery_plan_retries_the_batch(tmp_path: Path) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 1)
    assert [r.key for r in requests(ctx)] == ["root"]
    assert handle(ctx, (BatchResult("root", reply),)).requests
    (state_dir / "sessions").write_text("not a folder", encoding="utf-8")
    retry = handle(ctx, (BatchResult("check", _ok_record(f'{{"{ids[0]}": 8}}')),))
    assert retry.agentkit_helper_control == "retry_batch"
    assert "cannot save the delivery plan" in retry.reason


def test_replay_preserves_unsent_posts_when_pool_is_unavailable(
    tmp_path: Path,
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 3)
    posts = _handle_root(ctx, reply)
    assert len(posts) == 1

    synced, local = tmp_path / "synced", tmp_path / "local"
    _write_item(local, L1, keywords="local", summary="Local rule")
    _mark_read(state_dir, [L1])

    synced.rename(tmp_path / "away")
    with pytest.raises(ValidationError, match="synced pool is unavailable"):
        replay_session(synced, local, session="sess-large", state_dir=state_dir)
    assert _delivered_ids(state_dir) == []
    assert [p.key for p in _resumed_posts(ctx)] == [posts[0].key]

    (tmp_path / "away").rename(synced)
    restored = replay_session(synced, local, session="sess-large", state_dir=state_dir)
    assert sorted(m.id for m in restored.replayed_items) == sorted([*ids, L1])
    assert sorted(_delivered_ids(state_dir)) == ids
    assert requests(ctx) == ()


def test_replay_overflow_replaces_stale_completed_delivery_round_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state_dir = tmp_path / "synced", tmp_path / "state"
    ids = [f"s-03k9ma1{encode_base32(idx, 4)}" for idx in range(1, 10)]
    for idx, sid in enumerate(ids, start=1):
        _write_item(
            synced,
            sid,
            keywords=("kw-" + sid + ", ") * 6 + "end",
            summary="Synced summary " + ("x" * 100),
        )
        with _locked_session(state_dir, "sess-meta") as st:
            st.round = 3
            st.delivery = SessionDelivery(
                batch="oldbatch",
                round=1,
                log={"session": "sess-meta", "event": "PromptSubmit", "cwd": "/old"},
                posts=[],
            )
            st.read[sid] = {"sha256": "0" * 64, "read_seq": idx}

    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", 1_000)
    plan = replay_session(synced, None, session="sess-meta", state_dir=state_dir)
    assert plan.overflow

    after = _load_session_state(_session_path(state_dir, "sess-meta"))
    assert after.delivery is not None
    assert after.delivery.batch == "oldbatch"
    assert after.delivery.round == 3
    assert after.delivery.log == {"session": "sess-meta", "event": "PostCompact"}
    assert len(after.delivery.posts) == len(plan.overflow)

    confirm_posts(state_dir, "sess-meta", [p.key for p in after.delivery.posts])
    delivered_rows = [
        row for row in _read_selector_log(state_dir) if row.get("newly_injected")
    ]
    assert delivered_rows
    assert all(row.get("event") == "PostCompact" for row in delivered_rows)
    assert all("cwd" not in row for row in delivered_rows)


def test_replay_overflow_keeps_unsent_cards_out_of_delivered_and_revises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, reply, ids, state_dir = _large_batch(tmp_path, 40)
    synced = tmp_path / "synced"
    transcript = tmp_path / "sess-large.jsonl"
    quote = "Switch to port 9090 instead of the old rule."
    transcript.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": quote}})
        + "\n",
        encoding="utf-8",
    )
    ctx_with_transcript = ctx._replace(
        events=(
            {
                **ctx.events[0],
                "launch": "interactive-cli",
                "transcript_path": str(transcript),
            },
        ),
        cursor=_Cursor(transcript, 1, 100, 0, delta=f"User: {quote}"),
    )
    posts = _handle_root(ctx_with_transcript, reply)
    assert len(posts) >= 2

    limit = 4_000
    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", limit)
    replayed = replay_session(synced, None, session="sess-large", state_dir=state_dir)
    shown_ids = {m.id for m in replayed.replayed_items}
    overflow_ids = {m.id for chunk in replayed.overflow for m in chunk.delivered_items}
    assert shown_ids and overflow_ids and shown_ids.isdisjoint(overflow_ids)
    assert shown_ids | overflow_ids == set(ids)

    sess_ctx = load_session_context("sess-large", state_dir=state_dir)
    assert set(sess_ctx.delivered) == shown_ids
    assert overflow_ids.isdisjoint(sess_ctx.delivered)
    assert set(_delivered_ids(state_dir)) == shown_ids

    cfg = host_config(
        state_dir,
        synced=synced,
        write_lint=WriteLintConfig(enabled=False),
    )
    unseen_id = next(iter(sorted(overflow_ids)))
    seen_id = next(iter(sorted(shown_ids)))
    with pytest.raises(ValidationError, match="not injected or read"):
        write_item(
            StoreLayout(synced=synced),
            NewItem(
                pool=Pool.SYNCED,
                keywords="port",
                summary="Use port 9090.",
                body=quote,
                quotes=(quote,),
                revises=(unseen_id,),
            ),
            session="sess-large",
            config=cfg,
            state_dir=state_dir,
        )

    revised_seen, _ = write_item(
        StoreLayout(synced=synced),
        NewItem(
            pool=Pool.SYNCED,
            keywords="port",
            summary="Use port 9090.",
            body=quote,
            quotes=(quote,),
            revises=(seen_id,),
        ),
        session="sess-large",
        config=cfg,
        state_dir=state_dir,
    )
    assert revised_seen

    remaining_posts = _resumed_posts(ctx_with_transcript)
    for post in remaining_posts:
        post.on_delivered()

    sess_after = load_session_context("sess-large", state_dir=state_dir)
    assert set(sess_after.delivered) == set(ids)
    assert sorted(_delivered_ids(state_dir)) == sorted(ids)

    revised_unseen, _ = write_item(
        StoreLayout(synced=synced),
        NewItem(
            pool=Pool.SYNCED,
            keywords="port",
            summary="Use port 9090 now.",
            body=quote,
            quotes=(quote,),
            revises=(unseen_id,),
        ),
        session="sess-large",
        config=cfg,
        state_dir=state_dir,
    )
    assert revised_unseen
