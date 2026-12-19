"""Tests for PostCompact restoration, overflow handoff, and T3/local fallback."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _sub_restore
from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_types import SessionEvent, SessionView


def _make_t3_token(base_dir: str, thread_id: str) -> str:
    raw = json.dumps({"b": base_dir, "t": thread_id}, separators=(",", ":")).encode(
        "utf-8"
    )
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"agentkit:t3:v1:{encoded}"


def _write_claude_transcript(path: Path, messages: list[tuple[str, str]]) -> None:
    rows = []
    for role, text in messages:
        rows.append(
            {
                "type": role,
                "message": {"role": role, "content": [{"type": "text", "text": text}]},
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_agy_transcript(path: Path, messages: list[tuple[str, str]]) -> None:
    rows = []
    for idx, (kind, text) in enumerate(messages):
        if kind == "user":
            rows.append({"step_index": idx, "type": "USER_INPUT", "content": text})
        else:
            rows.append(
                {"step_index": idx, "type": "PLANNER_RESPONSE", "content": text}
            )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_post_compact_launch_filtering_and_missing_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    doc = tmp_path / "guide.md"
    doc.write_text("guide text", encoding="utf-8")
    gone = tmp_path / "gone.md"
    gone.write_text("temp", encoding="utf-8")
    token = _make_t3_token(str(t3_dir), "thread-7")

    agentkit.agent.subscribe(token, [doc, gone], home=home)
    gone.unlink()

    fake_view = SessionView(
        source="t3",
        view="messages",
        events=(
            SessionEvent(kind="user", text="Human rule one"),
            SessionEvent(kind="assistant", text="Assistant reply"),
            SessionEvent(kind="agent_message", text="Delegated kickoff note"),
            SessionEvent(kind="user", text="Human rule two"),
        ),
    )
    seen_calls: list[dict[str, Any]] = []

    def fake_read_session_view(**kwargs: Any) -> SessionView:
        seen_calls.append(kwargs)
        return fake_view

    monkeypatch.setattr(_sub_restore, "read_session_view", fake_read_session_view)

    ctx_human = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "t3-thread",
            "automated": False,
            "session_id": "s-1",
            "inbox_target": token,
            "cwd": str(tmp_path),
        },
        note="Check subscriptions against your current task.",
        home=home,
    )
    assert ctx_human is not None
    assert seen_calls[0]["thread_id"] == "thread-7"
    assert seen_calls[0]["base_dir"] == str(t3_dir.resolve())
    assert seen_calls[0]["view"] == "messages"
    assert seen_calls[0]["all_items"] is True
    assert seen_calls[0]["timeout_seconds"] == 15.0
    assert (
        "Your context was compacted. Where the summary and these texts differ, these texts win."
        in ctx_human
    )
    assert f"- {doc} (10 bytes)" in ctx_human
    assert f"- {gone} (MISSING)" in ctx_human
    assert "Check subscriptions against your current task." in ctx_human
    assert "[1] Human rule one" in ctx_human
    assert "[2] Human rule two" in ctx_human
    assert "Delegated kickoff note" not in ctx_human
    assert "Assistant reply" not in ctx_human
    st = agentkit.agent.read_subscriptions(token, home=home)
    assert st is not None and str(gone) in st.entries

    ctx_delegate = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "t3-delegate",
            "automated": False,
            "session_id": "s-2",
            "inbox_target": token,
            "cwd": str(tmp_path),
        },
        home=home,
    )
    assert ctx_delegate is not None
    assert "[1] Human rule one" in ctx_delegate
    assert "[2] (agent_message) Delegated kickoff note" in ctx_delegate
    assert "[3] Human rule two" in ctx_delegate
    assert "Assistant reply" not in ctx_delegate


def test_post_compact_per_message_truncation_and_no_dropped_middle_overflow(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    transcript = tmp_path / "claude.jsonl"

    exact_10k = "E" * 10_000
    huge_msg = "START_MARK_" + ("M" * 12_000) + "_END_MARK"
    messages = [
        ("user", "FIRST_MSG_BOUNDARY"),
        ("assistant", "ignored assistant"),
        ("user", exact_10k),
        ("user", "MIDDLE_MSG_4_NEVER_DROP"),
        ("user", huge_msg),
        ("user", "LAST_MSG_BOUNDARY"),
    ]
    _write_claude_transcript(transcript, messages)

    codex_ctx = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "codex",
            "launch": "interactive-cli",
            "automated": False,
            "session_id": "codex-1",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
        },
        home=home,
    )
    assert codex_ctx is not None
    assert "[1] FIRST_MSG_BOUNDARY" in codex_ctx
    assert f"[2] {exact_10k}" in codex_ctx
    assert "[3] MIDDLE_MSG_4_NEVER_DROP" in codex_ctx
    assert "START_MARK_" in codex_ctx and "_END_MARK" in codex_ctx
    assert f"truncated {len(huge_msg) - 10_000} chars; run agentkit view" in codex_ctx
    assert "[5] LAST_MSG_BOUNDARY" in codex_ctx

    handoff_dir = home / ".agentkit" / "state" / "subscriptions" / "handoff"
    handoff_dir.mkdir(parents=True)
    stale = handoff_dir / "stale.txt"
    stale.write_text("old\n", encoding="utf-8")
    old_ts = time.time() - 25 * 3600
    os.utime(stale, (old_ts, old_ts))

    claude_ctx = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "interactive-cli",
            "automated": False,
            "session_id": "claude-1",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
        },
        home=home,
    )
    assert claude_ctx is not None
    assert "exceed the 7000-char inline limit for claude" in claude_ctx
    assert (
        "Read the complete chronological messages file in full before continuing:"
        in claude_ctx
    )
    assert not stale.exists()
    handoff_files = list(handoff_dir.glob("*.txt"))
    assert len(handoff_files) == 1
    hf = handoff_files[0]
    assert (os.lstat(hf).st_mode & 0o777) == 0o600
    content = hf.read_text(encoding="utf-8")
    assert "[1] FIRST_MSG_BOUNDARY" in content
    assert "[3] MIDDLE_MSG_4_NEVER_DROP" in content
    assert "[5] LAST_MSG_BOUNDARY" in content
    assert f"truncated {len(huge_msg) - 10_000} chars" in content


def test_default_home_overflow_and_symlinked_dot_agentkit_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "default-home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    transcript = tmp_path / "big.jsonl"
    _write_claude_transcript(transcript, [("user", "A" * 4_500), ("user", "B" * 4_500)])
    ctx = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "interactive-cli",
            "automated": False,
            "session_id": "default-home-overflow-1",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
        }
    )
    assert ctx is not None
    tmp_prefix = f"/tmp/agentkit-subscriptions-{os.getuid()}/"
    assert tmp_prefix in ctx
    written: Path | None = None
    for line in ctx.splitlines():
        if tmp_prefix in line:
            written = Path(tmp_prefix) / Path(line.split(tmp_prefix, 1)[1].strip())
            break
    assert written is not None and written.is_file()
    try:
        assert (os.lstat(written).st_mode & 0o777) == 0o600
        body = written.read_text(encoding="utf-8")
        assert "[1] " + ("A" * 4_500) in body
        assert "[2] " + ("B" * 4_500) in body
    finally:
        written.unlink(missing_ok=True)

    real_dot = tmp_path / "real-agentkit"
    real_dot.mkdir()
    os.chmod(real_dot, 0o755)
    link_home = tmp_path / "link-home"
    link_home.mkdir()
    (link_home / ".agentkit").symlink_to(real_dot)
    link_ctx = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "interactive-cli",
            "automated": False,
            "session_id": "link-home-overflow-1",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
        },
        home=link_home,
    )
    assert link_ctx is not None
    assert "exceed the 7000-char inline limit for claude" in link_ctx
    assert (os.lstat(real_dot).st_mode & 0o777) == 0o755
    assert list((real_dot / "state" / "subscriptions" / "handoff").glob("*.txt"))


def test_post_compact_fail_loud_t3_fallback_agy_sibling_and_corrupt_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    token = _make_t3_token(str(t3_dir), "thread-fail")

    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    subs_dir.mkdir(parents=True)
    scope = agentkit.agent.resolve_subscription_scope(token)
    (subs_dir / f"{scope.scope_id}.json").write_text("{corrupt", encoding="utf-8")

    agy_compact = tmp_path / "transcript.jsonl"
    agy_compact.write_text(
        '{"step_index":0,"type":"USER_INPUT","truncated_fields":["content"]}\n'
    )
    agy_full = tmp_path / "transcript_full.jsonl"
    _write_agy_transcript(agy_full, [("user", "Recovered local agy message")])

    real_read = _sub_restore.read_session_view

    def fail_t3(**kwargs: Any) -> SessionView:
        if kwargs.get("thread_id") is not None:
            raise SessionViewError("t3 daemon offline")
        return real_read(**kwargs)

    monkeypatch.setattr(_sub_restore, "read_session_view", fail_t3)

    for non_codex in ("claude", "agy"):
        assert (
            agentkit.agent.run_restoration(
                {
                    "event": "PromptSubmit",
                    "agent": non_codex,
                    "launch": "t3-thread",
                    "automated": False,
                    "session_id": f"{non_codex}-corrupt-sid",
                    "inbox_target": token,
                    "cwd": str(tmp_path),
                },
                home=home,
            )
            is None
        )
    assert not (subs_dir / ".announced").exists()
    assert not (home / ".agentkit" / "state" / "errors.jsonl").exists()

    ctx = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "agy",
            "launch": "t3-thread",
            "automated": False,
            "session_id": "agy-1",
            "inbox_target": token,
            "transcript_path": str(agy_compact),
            "cwd": str(tmp_path),
        },
        home=home,
    )
    assert ctx is not None
    assert "Warning: subscription state is corrupt" in ctx
    assert (
        "T3 view failed (t3 daemon offline); fell back to local transcript; pre-handoff messages may be absent"
        in ctx
    )
    assert "[1] Recovered local agy message" in ctx

    ctx_both_fail = agentkit.agent.run_restoration(
        {
            "event": "PostCompact",
            "agent": "agy",
            "launch": "t3-thread",
            "automated": False,
            "session_id": "agy-1",
            "inbox_target": token,
            "transcript_path": str(tmp_path / "no-such-file.jsonl"),
            "cwd": str(tmp_path),
        },
        home=home,
    )
    assert ctx_both_fail is not None
    assert "[subscriptions: could not load messages:" in ctx_both_fail
    assert "agentkit view --thread thread-fail" in ctx_both_fail
    errors_log = (home / ".agentkit" / "state" / "errors.jsonl").read_text(
        encoding="utf-8"
    )
    assert "t3 daemon offline" in errors_log
