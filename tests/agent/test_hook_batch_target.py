from __future__ import annotations

import base64
import json
from pathlib import Path

from agentkit.agent import (
    FileSessionTarget,
    T3SessionTarget,
    resolve_hook_batch_target,
    resolve_hook_session_target,
)
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX


def _t3_token(base_dir: Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode()
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{T3_TOKEN_PREFIX}{enc}"


def test_resolve_hook_batch_target_precedence_and_empty_events(
    tmp_path: Path,
) -> None:
    old_file = tmp_path / "old.jsonl"
    mid_file = tmp_path / "mid.jsonl"
    new_file = tmp_path / "new.jsonl"
    unborn_file = tmp_path / "unborn.jsonl"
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
    # Preserves unborn file target without stat/check.
    assert resolve_hook_batch_target(
        ({"launch": "interactive-cli", "transcript_path": str(unborn_file)},)
    ) == FileSessionTarget.from_input(unborn_file)
    assert resolve_hook_session_target(
        {"launch": "interactive-cli", "transcript_path": str(unborn_file)}
    ) == FileSessionTarget.from_input(unborn_file)


def test_resolve_hook_batch_target_t3_mode_and_fail_closed(
    tmp_path: Path,
) -> None:
    old_file = tmp_path / "old.jsonl"
    new_file = tmp_path / "new.jsonl"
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
