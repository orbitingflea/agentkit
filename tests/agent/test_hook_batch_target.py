from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from unittest.mock import call, patch

import pytest
from fakes import t3_token as _t3_token

from agentkit.agent import (
    FileSessionTarget,
    T3SessionTarget,
    _session_stream,
    parse_session_target,
    prepare_hook_batch,
    resolve_hook_batch_target,
)
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX
from agentkit.memory import (
    HostPaths,
    Pool,
    StoreLayout,
    handle_agentkit_hook_payload,
    init_v3_pool,
    load_session_context,
)
from agentkit.memory._bookmarks import iter_bookmarks
from agentkit.memory._selector_runtime import target_from_ctx


def _live_file(path: Path) -> Path:
    path.write_text('{"role":"user","content":"ok"}\n', encoding="utf-8")
    return path


def test_resolve_hook_batch_target_precedence_and_empty_events(
    tmp_path: Path,
) -> None:
    old_file = _live_file(tmp_path / "old.jsonl")
    mid_file = _live_file(tmp_path / "mid.jsonl")
    new_file = _live_file(tmp_path / "new.jsonl")
    missing_file = tmp_path / "missing.jsonl"
    bad_dir = tmp_path / "bad_dir.jsonl"
    bad_dir.mkdir()
    fifo_file = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo_file)
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()
    t3_a = T3SessionTarget(thread_id="thr-a", base_dir=str(t3_dir))
    fb_file = FileSessionTarget.from_input(mid_file)

    assert resolve_hook_batch_target((), fallback_target=fb_file) == fb_file
    assert resolve_hook_batch_target((), fallback_target=t3_a) == t3_a
    assert resolve_hook_batch_target(()) is None

    # Precedence: latest explicit > fallback_target > most recent earlier explicit.
    assert resolve_hook_batch_target(
        (
            {"transcript_path": str(old_file)},
            {"transcript_path": str(new_file)},
        ),
        fallback_target=fb_file,
    ) == FileSessionTarget.from_input(new_file)
    assert (
        resolve_hook_batch_target(
            (
                {"transcript_path": str(old_file)},
                {"event": "PromptSubmit"},
            ),
            fallback_target=fb_file,
        )
        == fb_file
    )
    assert (
        resolve_hook_batch_target(
            (
                {"transcript_path": str(old_file)},
                {"transcript_path": str(mid_file)},
                {"event": "PromptSubmit"},
            )
        )
        == fb_file
    )
    # Non-live file candidates fall back to earlier live targets or fallback_target.
    for unusable in (missing_file, bad_dir, fifo_file):
        assert resolve_hook_batch_target(
            (
                {"transcript_path": str(old_file)},
                {"transcript_path": str(unusable)},
            )
        ) == FileSessionTarget.from_input(old_file)
        assert (
            resolve_hook_batch_target(
                ({"transcript_path": str(unusable)},),
                fallback_target=fb_file,
            )
            == fb_file
        )
        assert resolve_hook_batch_target(({"transcript_path": str(unusable)},)) is None


def test_a_target_that_is_not_valid_never_selects_another_session(
    tmp_path: Path,
) -> None:
    fallback = FileSessionTarget.from_input(_live_file(tmp_path / "old.jsonl"))
    for inbox in ("garbage", "a:b", 3):
        event = {"launch": "t3-thread", "inbox_target": inbox, "t3_thread_id": "other"}
        assert resolve_hook_batch_target((event,)) is None
    for path in (3, ["old.jsonl"]):
        events = deque([{"transcript_path": fallback.path}, {"transcript_path": path}])
        assert resolve_hook_batch_target(events, fallback_target=fallback) is None
    events = deque([{"transcript_path": fallback.path}, {"transcript_path": None}])
    assert resolve_hook_batch_target(events) == fallback


def test_a_linked_transcript_path_selects_the_real_file(tmp_path: Path) -> None:
    real = _live_file(tmp_path / "real.jsonl")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    target = resolve_hook_batch_target(({"transcript_path": str(link)},))
    assert target == FileSessionTarget(path=str(real.resolve()))


def test_t3_text_stays_out_of_a_batch_without_a_target() -> None:
    event = {"launch": "t3-thread", "event": "PromptSubmit", "prompt": "raw voice"}
    batch = prepare_hook_batch((event,))
    assert batch.target is None and not batch.requires_trace
    assert batch.events == ({"launch": "t3-thread", "event": "PromptSubmit"},)


def test_prepare_hook_batch_only_resolves_the_latest_inbox(tmp_path: Path) -> None:
    old = {"launch": "t3-thread", "inbox_target": _t3_token(tmp_path, "old")}
    latest = {"launch": "t3-thread", "inbox_target": _t3_token(tmp_path, "latest")}
    with patch.object(
        _session_stream,
        "resolve_subscription_scope",
        wraps=_session_stream.resolve_subscription_scope,
    ) as resolve:
        batch = prepare_hook_batch(
            ({**old, "prompt": "first"}, {**latest, "prompt": "last"})
        )
    assert batch.target == T3SessionTarget("latest", base_dir=str(tmp_path))
    assert batch.requires_trace and batch.events == (old, latest)
    resolve.assert_called_once_with(latest["inbox_target"])


def test_fallback_precedes_lazy_inbox_search(tmp_path: Path) -> None:
    recent = _t3_token(tmp_path, "recent")
    events = (
        {"launch": "t3-thread", "inbox_target": _t3_token(tmp_path, "old")},
        {"launch": "t3-thread", "inbox_target": recent},
        {"launch": "t3-thread", "inbox_target": "invalid"},
        {"event": "PostTool"},
    )
    fallback = T3SessionTarget("fallback", base_dir=str(tmp_path))
    with patch.object(
        _session_stream,
        "resolve_subscription_scope",
        wraps=_session_stream.resolve_subscription_scope,
    ) as resolve:
        assert resolve_hook_batch_target(events, fallback_target=fallback) == fallback
        resolve.assert_not_called()
        assert resolve_hook_batch_target(events) == T3SessionTarget(
            "recent", base_dir=str(tmp_path)
        )
    assert resolve.call_args_list == [call("invalid"), call(recent)]


def test_resolve_hook_batch_target_t3_mode_and_fail_closed(
    tmp_path: Path,
) -> None:
    old_file = _live_file(tmp_path / "old.jsonl")
    new_file = _live_file(tmp_path / "new.jsonl")
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()
    tok_a = _t3_token(t3_dir, "thr-a")
    t3_a = T3SessionTarget(thread_id="thr-a", base_dir=str(t3_dir))
    t3_b = T3SessionTarget(thread_id="thr-b", base_dir=str(t3_dir))
    fb_file = FileSessionTarget.from_input(old_file)

    # Any T3 launch in the batch enables T3 mode and rejects file targets.
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread", "inbox_target": tok_a},
                {"event": "PostTool", "transcript_path": str(new_file)},
            ),
            fallback_target=fb_file,
        )
        == t3_a
    )
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread", "inbox_target": tok_a},
                {"event": "PromptSubmit"},
            ),
            fallback_target=t3_b,
        )
        == t3_b
    )
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread"},
                {"event": "PostTool", "transcript_path": str(new_file)},
            ),
            fallback_target=fb_file,
        )
        is None
    )

    # Latest explicit invalid target fails closed without falling back.
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread", "inbox_target": tok_a},
                {"launch": "t3-thread"},
            ),
            fallback_target=t3_b,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread", "inbox_target": tok_a},
                {"launch": "t3-thread", "inbox_target": f"{T3_TOKEN_PREFIX}corrupt"},
            ),
            fallback_target=t3_b,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            (
                {"transcript_path": str(old_file)},
                {"transcript_path": "bad\x00path.jsonl"},
            ),
            fallback_target=fb_file,
        )
        is None
    )
    # Non-string launch in an earlier event does not raise TypeError.
    assert resolve_hook_batch_target(
        (
            {"launch": ["bad"]},
            {"launch": "interactive-cli", "transcript_path": str(new_file)},
        )
    ) == FileSessionTarget.from_input(new_file)

    fresh_t3 = T3SessionTarget(
        thread_id="thr-a", base_dir=str(t3_dir), run_id="run:thr-a:1"
    )
    fresh_t3_other = T3SessionTarget(
        thread_id="thr-a", base_dir=str(t3_dir), run_id="run:thr-a:2"
    )
    assert fresh_t3.canonical_key != t3_a.canonical_key
    assert fresh_t3.canonical_key != fresh_t3_other.canonical_key
    assert fresh_t3.origin == "t3:thr-a#run:thr-a:1"
    assert parse_session_target(fresh_t3.to_dict()) == fresh_t3
    assert (
        parse_session_target({"kind": "t3", "thread_id": "thr-a", "run_id": 123})
        is None
    )
    assert (
        resolve_hook_batch_target(
            (
                {
                    "launch": "t3-thread",
                    "t3_thread_id": "thr-a",
                    "t3_base_dir": str(t3_dir),
                    "t3_run_id": "run:thr-a:1",
                    "scheduled_fresh": True,
                    "transcript_path": str(new_file),
                },
            )
        )
        == fresh_t3
    )
    assert (
        resolve_hook_batch_target(
            (
                {
                    "launch": "t3-thread",
                    "t3_thread_id": "thr-a",
                    "scheduled_fresh": True,
                    "transcript_path": str(new_file),
                },
            ),
            fallback_target=T3SessionTarget("thr-a"),
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            (
                {"launch": "t3-thread", "t3_thread_id": "thr-a"},
                {
                    "launch": "t3-thread",
                    "t3_thread_id": "thr-a",
                    "t3_base_dir": str(t3_dir),
                    "t3_run_id": "run:thr-a:1",
                    "scheduled_fresh": True,
                    "transcript_path": str(new_file),
                },
            ),
            fallback_target=T3SessionTarget("thr-a"),
        )
        == fresh_t3
    )
    assert (
        resolve_hook_batch_target(
            (
                {
                    "launch": "t3-thread",
                    "t3_thread_id": "thr-a",
                    "t3_base_dir": str(t3_dir),
                    "t3_run_id": "run:thr-a:1",
                    "scheduled_fresh": True,
                },
                {"event": "PostTool", "transcript_path": str(new_file)},
            ),
            fallback_target=T3SessionTarget("thr-a", base_dir=str(t3_dir)),
        )
        == fresh_t3
    )
    assert resolve_hook_batch_target(
        (
            {
                "launch": "t3-subagent",
                "scheduled_fresh": True,
                "transcript_path": str(new_file),
            },
        )
    ) == FileSessionTarget.from_input(new_file)


def test_memory_hooks_and_selector_keep_live_target_and_skip_t3_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _live_file(tmp_path / "good.jsonl")
    missing = tmp_path / "missing.jsonl"
    bad_dir = tmp_path / "bad_dir.jsonl"
    bad_dir.mkdir()
    good_target = FileSessionTarget.from_input(good)

    assert (
        target_from_ctx(
            (
                {"event": "PostTool", "transcript_path": str(good)},
                {"event": "PromptSubmit", "transcript_path": str(missing)},
            ),
            None,
        )
        == good_target
    )

    # PromptSubmit and Stop with directory/missing paths keep the recorded readable transcript.
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    paths = HostPaths(layout=StoreLayout(synced=synced), state_dir=state)
    handle_agentkit_hook_payload(
        {
            "event": "PromptSubmit",
            "session_id": "s-live",
            "launch": "interactive-cli",
            "transcript_path": str(good),
        },
        paths,
        spawn_on_stop=False,
    )
    for unusable in (missing, bad_dir):
        handle_agentkit_hook_payload(
            {
                "event": "PromptSubmit",
                "session_id": "s-live",
                "launch": "interactive-cli",
                "transcript_path": str(unusable),
            },
            paths,
            spawn_on_stop=False,
        )
        assert load_session_context("s-live", state_dir=state).target == good_target

    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "session_id": "s-live",
            "launch": "interactive-cli",
            "transcript_path": str(bad_dir),
            "stop_hook_active": False,
        },
        paths,
        spawn_on_stop=False,
    )
    assert [bm.target for _, _, bm in iter_bookmarks(state)] == [good_target]

    # T3 hooks never invoke T3SessionTarget.check() during resolution.
    def _fail_check(_self: T3SessionTarget) -> str:
        raise AssertionError("T3SessionTarget.check() must not run on hook resolution")

    monkeypatch.setattr(T3SessionTarget, "check", _fail_check)
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()
    tok = _t3_token(t3_dir, "thr-no-check")
    expected_t3 = T3SessionTarget(thread_id="thr-no-check", base_dir=str(t3_dir))
    assert (
        resolve_hook_batch_target(({"launch": "t3-thread", "inbox_target": tok},))
        == expected_t3
    )
    assert (
        target_from_ctx(({"launch": "t3-thread", "inbox_target": tok},), None)
        == expected_t3
    )
