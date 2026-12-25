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


def _make_multi_anchor_doc(path: Path, tag: str) -> str:
    lines = [
        f"Rule {i:02d} for {tag}: verify every requirement before editing."
        for i in range(1, 25)
    ]
    body = "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")
    return body


def test_offset_advances_incrementally_and_skips_rescan_on_post_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "rules.md"
    body = _make_multi_anchor_doc(doc, "inc")
    tr = tmp_path / "claude.jsonl"
    tr.write_text("", encoding="utf-8")

    ev = _ev("claude", "sid-offset-inc", tmp_path, tr)
    agentkit.agent.run_restoration(
        ev, defaults=[("interactive-cli", str(doc))], home=home
    )
    for i in range(5):
        _append_jsonl(tr, _claude_result(f"noise line {i}", call_id=f"tu-n{i}"))
    post = {**ev, "event": "PostTool", "tool_class": "shell", "command": "ls"}

    seen_counts: list[int] = []
    real_decode = _sub_nudge.decode_tool_outputs

    def spy_decode(lines: Any) -> list[list[str]]:
        seen_counts.append(len(lines))
        return real_decode(lines)

    monkeypatch.setattr(_sub_nudge, "decode_tool_outputs", spy_decode)

    assert agentkit.agent.run_restoration(post, home=home) is None
    assert seen_counts == [5]
    st1 = agentkit.agent.read_subscriptions("sid-offset-inc", home=home)
    assert st1 is not None and st1.read_tracker is not None
    assert st1.read_tracker.transcript_offset == tr.stat().st_size

    nudge1 = agentkit.agent.run_restoration(post, home=home)
    assert nudge1 is not None and "reminder 1/3" in nudge1
    assert seen_counts == [5]

    _append_jsonl(tr, _claude_result("one more unrelated line", call_id="tu-n5"))
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert seen_counts == [5, 1]
    st2 = agentkit.agent.read_subscriptions("sid-offset-inc", home=home)
    assert st2 is not None and st2.read_tracker is not None
    assert st2.read_tracker.transcript_offset == tr.stat().st_size

    _append_jsonl(tr, _claude_result(body, call_id="tu-read"))
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert seen_counts == [5, 1, 1]
    assert not _pending_sentinel(home, "sid-offset-inc").exists()


def test_partial_anchor_match_holds_offset_at_earliest_remaining_partial(
    tmp_path: Path,
) -> None:
    doc_a = tmp_path / "a.md"
    body_a = _make_multi_anchor_doc(doc_a, "alpha")
    lines_a = body_a.splitlines()
    doc_b = tmp_path / "b.md"
    body_b = _make_multi_anchor_doc(doc_b, "beta")
    lines_b = body_b.splitlines()

    tr = tmp_path / "claude.jsonl"
    tr.write_text("", encoding="utf-8")
    _append_jsonl(tr, _claude_result("noise before partials", call_id="tu-0"))
    a_half1_off = tr.stat().st_size
    _append_jsonl(tr, _claude_result("\n".join(lines_a[:12]), call_id="tu-a1"))
    b_half1_off = tr.stat().st_size
    _append_jsonl(tr, _claude_result("\n".join(lines_b[:12]), call_id="tu-b1"))
    _append_jsonl(tr, _claude_result("noise after partials", call_id="tu-1"))

    confirmed, tp, off = _sub_nudge.scan_transcript_for_reads(
        [str(doc_a), str(doc_b)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=str(tr),
        tracked_offset=0,
    )
    assert confirmed == set()
    assert tp == str(tr)
    assert off == a_half1_off

    _append_jsonl(tr, _claude_result("\n".join(lines_a[12:]), call_id="tu-a2"))
    confirmed2, tp2, off2 = _sub_nudge.scan_transcript_for_reads(
        [str(doc_a), str(doc_b)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=tp,
        tracked_offset=off,
    )
    assert confirmed2 == {str(doc_a)}
    assert tp2 == str(tr)
    assert off2 == b_half1_off

    _append_jsonl(tr, _claude_result("\n".join(lines_b[12:]), call_id="tu-b2"))
    confirmed3, tp3, off3 = _sub_nudge.scan_transcript_for_reads(
        [str(doc_b)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=tp2,
        tracked_offset=off2,
    )
    assert confirmed3 == {str(doc_b)}
    assert tp3 == str(tr)
    assert off3 == tr.stat().st_size


def test_offset_handles_truncation_rotation_partial_utf8_and_window_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = tmp_path / "utf8.md"
    body = "中文规则一: 必须完整阅读所有订阅文件。\n中文规则二: 验证边界条件。\n"
    doc.write_text(body, encoding="utf-8")

    tr = tmp_path / "tr1.jsonl"
    tr.write_text("", encoding="utf-8")
    _append_jsonl(tr, _claude_result("first complete noise line", call_id="tu-1"))
    complete_end = tr.stat().st_size

    full_utf8_line = (
        json.dumps(_claude_result(body, call_id="tu-utf8"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    split_at = next(i for i, b in enumerate(full_utf8_line) if b >= 0x80) + 1
    with open(tr, "ab") as fh:
        fh.write(full_utf8_line[:split_at])

    c1, tp1, off1 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=str(tr),
        tracked_offset=0,
    )
    assert c1 == set()
    assert off1 == complete_end

    with open(tr, "ab") as fh:
        fh.write(full_utf8_line[split_at:])
    c2, tp2, off2 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=tp1,
        tracked_offset=off1,
    )
    assert c2 == {str(doc)}
    assert off2 == tr.stat().st_size

    tr.write_bytes(b"")
    _append_jsonl(tr, _claude_result("post-truncate line", call_id="tu-tr"))
    c3, tp3, off3 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr),
        agent="claude",
        tracked_path=tp2,
        tracked_offset=off2,
    )
    assert c3 == set()
    assert tp3 == str(tr)
    assert off3 == tr.stat().st_size

    tr_rot = tmp_path / "tr2.jsonl"
    _append_jsonl(tr_rot, _claude_result("rotated line", call_id="tu-rot"))
    c4, tp4, off4 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr_rot),
        agent="claude",
        tracked_path=tp3,
        tracked_offset=off3,
    )
    assert c4 == set()
    assert tp4 == str(tr_rot)
    assert off4 == tr_rot.stat().st_size

    tr_win = tmp_path / "window.jsonl"
    tr_win.write_text("", encoding="utf-8")
    for i in range(6):
        _append_jsonl(tr_win, _claude_result(f"pad-{i}-" + "x" * 160, call_id=f"w-{i}"))
    win_complete_end = tr_win.stat().st_size
    with open(tr_win, "ab") as fh:
        fh.write(full_utf8_line[:split_at])

    monkeypatch.setattr(_sub_nudge, "_MAX_SCAN_BYTES", 512)
    cw1, tpw1, offw1 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr_win),
        agent="claude",
        tracked_path=str(tr_win),
        tracked_offset=0,
    )
    assert cw1 == set()
    assert offw1 == win_complete_end

    with open(tr_win, "ab") as fh:
        fh.write(full_utf8_line[split_at:])
    cw2, _, offw2 = _sub_nudge.scan_transcript_for_reads(
        [str(doc)],
        event_transcript_path=str(tr_win),
        agent="claude",
        tracked_path=tpw1,
        tracked_offset=offw1,
    )
    assert cw2 == {str(doc)}
    assert offw2 == tr_win.stat().st_size

    missing = tmp_path / "missing.md"
    tr_skip = tmp_path / "skip.jsonl"
    _append_jsonl(tr_skip, _claude_result("unrelated", call_id="tu-s"))
    cs, _, offs = _sub_nudge.scan_transcript_for_reads(
        [str(missing), str(doc)],
        event_transcript_path=str(tr_skip),
        agent="claude",
        tracked_path=str(tr_skip),
        tracked_offset=0,
    )
    assert cs == set()
    assert offs == 0
