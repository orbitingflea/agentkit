"""Edge-case regression tests for subscription read tracking, nudges, and sentinels."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _sub_nudge
from agentkit.agent._sub_store import prune_idle_subscriptions


def _make_t3_token(base_dir: str, thread_id: str) -> str:
    raw = json.dumps({"b": base_dir, "t": thread_id}, separators=(",", ":")).encode()
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"agentkit:t3:v1:{encoded}"


def _pending_sentinel(home: Path, token: str) -> Path:
    scope = agentkit.agent.resolve_subscription_scope(token)
    return home / ".agentkit" / "state" / "subscriptions" / ".pending" / scope.scope_id


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with open(path, "ab") as fh:
        fh.write((json.dumps(row) + "\n").encode("utf-8"))


def _ev(
    agent: str, sid: str, cwd: Path, tr: Path | None = None, **extra: Any
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event": "SessionStart",
        "agent": agent,
        "launch": "interactive-cli",
        "automated": False,
        "session_id": sid,
        "cwd": str(cwd),
    }
    if tr is not None:
        out["transcript_path"] = str(tr)
    out.update(extra)
    return out


def _claude_result(content: str, *, call_id: str = "tu-1") -> dict[str, Any]:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "is_error": False,
                    "content": content,
                }
            ],
        },
    }


def test_codex_code_mode_json_encoded_quotes_backslashes_and_unicode(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "unicode_rules.md"
    body = (
        'Rule 1: quote "exact text" with \\backslash\\ path.\n'
        'Rule 2: 中文规范说明 with "quotes" and \\n escape.\n'
    )
    doc.write_text(body, encoding="utf-8")

    tr = tmp_path / "codex.jsonl"
    tr.write_text("", encoding="utf-8")
    base = _ev("codex", "cx-json-1", tmp_path, tr)
    agentkit.agent.run_restoration(
        base, defaults=[("interactive-cli", str(doc))], home=home
    )

    envelope = {
        "chunk_id": "c1",
        "wall_time_seconds": 0.1,
        "exit_code": 0,
        "original_token_count": 40,
        "output": body,
    }
    _append_jsonl(
        tr,
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc-json",
                "output": "Script completed in 0.1s\nOutput:\n"
                + json.dumps(envelope, ensure_ascii=True),
            },
        },
    )
    post = {**base, "event": "PostTool", "tool_class": "shell", "command": "js"}
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert not _pending_sentinel(home, "cx-json-1").exists()

    tr2 = tmp_path / "codex-str.jsonl"
    tr2.write_text("", encoding="utf-8")
    base2 = _ev("codex", "cx-json-2", tmp_path, tr2)
    agentkit.agent.run_restoration(
        base2, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(
        tr2,
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc-str",
                "output": "Script completed in 0.1s\nOutput:\n"
                + json.dumps(body, ensure_ascii=True),
            },
        },
    )
    post2 = {**base2, "event": "PostTool", "tool_class": "shell", "command": "js"}
    assert agentkit.agent.run_restoration(post2, home=home) is None
    assert not _pending_sentinel(home, "cx-json-2").exists()


def test_empty_and_whitespace_files_never_nudge_even_without_transcript(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    empty_doc = tmp_path / "empty.md"
    empty_doc.write_text("", encoding="utf-8")
    ws_doc = tmp_path / "ws.md"
    ws_doc.write_text("   \n\t\n", encoding="utf-8")

    ev = _ev("claude", "sid-empty-init", tmp_path)
    agentkit.agent.run_restoration(
        ev,
        defaults=[
            ("interactive-cli", str(empty_doc)),
            ("interactive-cli", str(ws_doc)),
        ],
        home=home,
    )
    assert not _pending_sentinel(home, "sid-empty-init").exists()
    post = {**ev, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert agentkit.agent.run_restoration(post, home=home) is None

    shrunk = tmp_path / "shrunk.md"
    shrunk.write_text("Initial non-empty rule content here.\n", encoding="utf-8")
    ev2 = _ev("claude", "sid-empty-later", tmp_path)
    agentkit.agent.run_restoration(
        ev2, defaults=[("interactive-cli", str(shrunk))], home=home
    )
    assert _pending_sentinel(home, "sid-empty-later").is_file()
    shrunk.write_text("  \n ", encoding="utf-8")
    post2 = {**ev2, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(post2, home=home) is None
    assert not _pending_sentinel(home, "sid-empty-later").exists()
    assert agentkit.agent.run_restoration(post2, home=home) is None


def test_late_post_tool_from_previous_session_cannot_clear_or_consume_handoff(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "rules.md"
    body = "Important policy rule that every session must read in full.\n"
    doc.write_text(body, encoding="utf-8")
    token = _make_t3_token(str(tmp_path), "thr-handoff-guard")

    tr_old = tmp_path / "old.jsonl"
    tr_old.write_text("", encoding="utf-8")
    tr_new = tmp_path / "new.jsonl"
    tr_new.write_text("", encoding="utf-8")

    ev_old = _ev(
        "claude", "sid-old", tmp_path, tr_old, launch="t3-thread", inbox_target=token
    )
    agentkit.agent.run_restoration(
        ev_old, defaults=[("t3-thread", str(doc))], home=home
    )
    _append_jsonl(tr_old, _claude_result(body, call_id="old-read"))

    ev_new = _ev(
        "claude", "sid-new", tmp_path, tr_new, launch="t3-thread", inbox_target=token
    )
    agentkit.agent.run_restoration(
        ev_new, defaults=[("t3-thread", str(doc))], home=home
    )
    sentinel = _pending_sentinel(home, token)
    assert sentinel.is_file()

    late_post = {
        **ev_old,
        "event": "PostTool",
        "tool_class": "read",
        "file_path": str(doc),
    }
    assert agentkit.agent.run_restoration(late_post, home=home) is None
    assert agentkit.agent.run_restoration(late_post, home=home) is None
    assert sentinel.is_file()
    st = agentkit.agent.read_subscriptions(token, home=home)
    assert st is not None and st.read_tracker is not None
    assert st.read_tracker.session_id == "sid-new"
    assert st.read_tracker.nudges == 0
    assert st.read_tracker.grace is True

    new_post = {**ev_new, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(new_post, home=home) is None
    n1 = agentkit.agent.run_restoration(new_post, home=home)
    assert n1 is not None and "reminder 1/3" in n1


def test_post_compact_without_transcript_never_clears_via_pre_compact_reads(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "policy.md"
    body = "Mandatory post-compaction policy text to re-read verbatim.\n"
    doc.write_text(body, encoding="utf-8")

    tr = tmp_path / "session.jsonl"
    _append_jsonl(tr, _claude_result(body, call_id="pre-compact"))

    sid = "sid-pc-no-tp"
    agentkit.agent.subscribe(sid, [doc], home=home)
    pc_ev = _ev("claude", sid, tmp_path, None, event="PostCompact")
    agentkit.agent.run_restoration(pc_ev, home=home)
    sentinel = _pending_sentinel(home, sid)
    assert sentinel.is_file()

    post_with_tr = {
        **_ev("claude", sid, tmp_path, tr),
        "event": "PostTool",
        "tool_class": "shell",
        "command": "ls",
    }
    assert agentkit.agent.run_restoration(post_with_tr, home=home) is None
    assert sentinel.is_file()
    nudge1 = agentkit.agent.run_restoration(post_with_tr, home=home)
    assert nudge1 is not None and "reminder 1/3" in nudge1
    assert sentinel.is_file()

    _append_jsonl(tr, _claude_result(body, call_id="post-compact"))
    assert agentkit.agent.run_restoration(post_with_tr, home=home) is None
    assert not sentinel.exists()


def test_pending_sentinel_mtime_refreshed_and_protected_from_idle_prune(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "guide.md"
    doc.write_text("Long-lived active scope rule content.\n", encoding="utf-8")

    ev = _ev("claude", "active-long", tmp_path)
    agentkit.agent.run_restoration(
        ev, defaults=[("interactive-cli", str(doc))], home=home
    )
    sentinel = _pending_sentinel(home, "active-long")
    assert sentinel.is_file()
    old_ts = time.time() - 31 * 86400
    os.utime(sentinel, (old_ts, old_ts))

    agentkit.agent.run_restoration({**ev, "event": "PostCompact"}, home=home)
    assert os.lstat(sentinel).st_mtime > old_ts + 3600

    agentkit.agent.run_restoration(
        _ev("claude", "old-dead", tmp_path),
        defaults=[("interactive-cli", str(doc))],
        home=home,
    )
    old_scope = agentkit.agent.resolve_subscription_scope("old-dead").scope_id
    old_sentinel = _pending_sentinel(home, "old-dead")
    assert old_sentinel.is_file()
    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    os.utime(subs_dir / f"{old_scope}.json", (old_ts, old_ts))

    os.utime(sentinel, (old_ts, old_ts))
    assert prune_idle_subscriptions(home) == 1
    assert sentinel.is_file()
    assert not old_sentinel.exists()


def test_early_return_reconcile_does_not_unlink_concurrently_created_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "guide.md"
    doc.write_text("Concurrent activation sentinel safety rule.\n", encoding="utf-8")
    ev = _ev("claude", "sid-race", tmp_path)
    agentkit.agent.subscribe("sid-race", [doc], home=home)

    real_read = _sub_nudge.read_subscriptions

    def racing_read(*args: Any, **kwargs: Any) -> Any:
        peek = real_read(*args, **kwargs)
        agentkit.agent.run_restoration({**ev, "event": "PostCompact"}, home=home)
        return peek

    monkeypatch.setattr(_sub_nudge, "read_subscriptions", racing_read)
    post = {**ev, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert _pending_sentinel(home, "sid-race").is_file()
