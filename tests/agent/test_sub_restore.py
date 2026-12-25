"""Tests for SessionStart, Codex PromptSubmit, handoff, and restoration CLI."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agentkit.agent

SRC = Path(__file__).resolve().parents[2] / "src"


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


def test_session_start_lazy_default_seeding_unsubscribe_and_handoff(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    default_doc = home / "default.md"
    default_doc.write_text("always read me\n", encoding="utf-8")
    token = _make_t3_token(str(t3_dir), "thread-1")

    for fresh_launch in ("t3-thread", "t3-delegate"):
        fresh_ev = {
            "event": "SessionStart",
            "agent": "claude",
            "launch": fresh_launch,
            "automated": False,
            "session_id": f"fresh-{fresh_launch}",
            "cwd": str(tmp_path),
        }
        fresh_ctx = agentkit.agent.run_restoration(
            fresh_ev, defaults=[(fresh_launch, "~/default.md")], home=home
        )
        assert fresh_ctx is not None
        assert f"[subscriptions] target=fresh-{fresh_launch}" in fresh_ctx
        assert "Read these subscribed files" not in fresh_ctx
        assert (
            agentkit.agent.run_restoration(
                {**fresh_ev, "event": "PromptSubmit"}, home=home
            )
            is None
        )
        assert (
            agentkit.agent.run_restoration(
                {**fresh_ev, "event": "PromptSubmit", "agent": "agy"}, home=home
            )
            is None
        )
    assert not (home / ".agentkit").exists()

    t3_ev = {
        "event": "SessionStart",
        "agent": "claude",
        "launch": "t3-thread",
        "automated": False,
        "session_id": "claude-sid-1",
        "inbox_target": token,
        "cwd": str(tmp_path),
    }
    ctx1 = agentkit.agent.run_restoration(
        t3_ev, defaults=[("t3-thread", "~/default.md")], home=home
    )
    assert ctx1 is not None
    assert f"[subscriptions] target={token}" in ctx1
    assert "Read these subscribed files in full before doing any work:" in ctx1
    assert f"- {default_doc} ({default_doc.stat().st_size} bytes)" in ctx1
    assert (
        agentkit.agent.run_restoration({**t3_ev, "event": "PromptSubmit"}, home=home)
        is None
    )
    assert not (home / ".agentkit" / "state" / "subscriptions" / ".announced").exists()

    ctx_resume = agentkit.agent.run_restoration(
        t3_ev, defaults=[("t3-thread", "~/default.md")], home=home
    )
    assert ctx_resume is not None
    assert ctx_resume.count("\n") == 0
    assert f"[subscriptions] target={token}" in ctx_resume

    handoff_ev = {**t3_ev, "agent": "agy", "session_id": "agy-sid-2"}
    ctx_handoff = agentkit.agent.run_restoration(
        handoff_ev, defaults=[("t3-thread", "~/default.md")], home=home
    )
    assert ctx_handoff is not None
    assert (
        "Read any subscribed files below that are not already in your context:"
        in ctx_handoff
    )
    assert str(default_doc) in ctx_handoff
    st = agentkit.agent.read_subscriptions(token, home=home)
    assert st is not None and st.last_session_id == "agy-sid-2"

    agentkit.agent.unsubscribe(token, [default_doc], home=home)
    handoff_ev2 = {**t3_ev, "agent": "claude", "session_id": "claude-sid-3"}
    ctx_after_unsub = agentkit.agent.run_restoration(
        handoff_ev2, defaults=[("t3-thread", "~/default.md")], home=home
    )
    assert ctx_after_unsub is not None
    assert ctx_after_unsub.count("\n") == 0
    st2 = agentkit.agent.read_subscriptions(token, home=home)
    assert (
        st2 is not None and st2.entries == () and st2.last_session_id == "claude-sid-3"
    )


def test_codex_t3_deferral_and_prompt_submit_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    doc = home / "worker.md"
    doc.write_text("worker rules\n", encoding="utf-8")
    token = _make_t3_token(str(t3_dir), "thread-codex")

    monkeypatch.setenv("T3CODE_BASE_DIR", str(t3_dir))
    start_ev = {
        "event": "SessionStart",
        "agent": "codex",
        "launch": "t3-delegate",
        "automated": False,
        "session_id": "codex-sid-1",
        "cwd": str(tmp_path),
    }
    assert (
        agentkit.agent.run_restoration(
            start_ev, defaults=[("t3-delegate", "~/worker.md")], home=home
        )
        is None
    )
    assert not (home / ".agentkit").exists()

    monkeypatch.delenv("T3CODE_BASE_DIR", raising=False)
    standalone_ev = {
        **start_ev,
        "session_id": "codex-standalone",
        "launch": "interactive-cli",
    }
    standalone_ctx = agentkit.agent.run_restoration(
        standalone_ev, defaults=[("t3-delegate", "~/worker.md")], home=home
    )
    assert standalone_ctx is not None
    assert "[subscriptions] target=codex-standalone" in standalone_ctx
    assert (
        agentkit.agent.run_restoration(
            {**standalone_ev, "event": "PromptSubmit"}, home=home
        )
        is None
    )

    monkeypatch.setenv("T3CODE_BASE_DIR", str(t3_dir))
    sub_ev = {**start_ev, "session_id": "codex-sub", "launch": "subagent"}
    sub_ctx = agentkit.agent.run_restoration(
        sub_ev, defaults=[("subagent", "~/worker.md")], home=home
    )
    assert sub_ctx is not None and str(doc) in sub_ctx
    assert (
        agentkit.agent.run_restoration({**sub_ev, "event": "PromptSubmit"}, home=home)
        is None
    )

    prompt_ev = {
        "event": "PromptSubmit",
        "agent": "codex",
        "launch": "t3-delegate",
        "automated": False,
        "session_id": "codex-sid-1",
        "inbox_target": token,
        "prompt": "do work",
        "cwd": str(tmp_path),
    }
    turn1 = agentkit.agent.run_restoration(
        prompt_ev, defaults=[("t3-delegate", "~/worker.md")], home=home
    )
    assert turn1 is not None
    assert "Read these subscribed files in full before doing any work:" in turn1
    assert str(doc) in turn1

    assert (
        agentkit.agent.run_restoration(
            prompt_ev, defaults=[("t3-delegate", "~/worker.md")], home=home
        )
        is None
    )

    t3_token2 = _make_t3_token(str(t3_dir), "thread-handoff")
    agentkit.agent.subscribe(t3_token2, [doc], home=home, session_id="claude-prior")
    codex_handoff = {
        **prompt_ev,
        "session_id": "codex-handoff-sid",
        "inbox_target": t3_token2,
    }
    handoff_ctx = agentkit.agent.run_restoration(codex_handoff, home=home)
    assert handoff_ctx is not None
    assert (
        "Read any subscribed files below that are not already in your context:"
        in handoff_ctx
    )
    assert str(doc) in handoff_ctx
    assert agentkit.agent.run_restoration(codex_handoff, home=home) is None

    assert (
        agentkit.agent.run_restoration({**prompt_ev, "event": "PreTool"}, home=home)
        is None
    )


def test_restoration_cli_subprocess_e2e(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = home / "rules.md"
    doc.write_text("strict rules\n", encoding="utf-8")
    transcript = tmp_path / "session.jsonl"
    _write_claude_transcript(transcript, [("user", "Keep this constraint verbatim")])

    env = {**os.environ, "PYTHONPATH": str(SRC)}
    start_ev = json.dumps(
        {
            "event": "SessionStart",
            "agent": "claude",
            "launch": "subagent",
            "automated": False,
            "session_id": "sub-e2e-1",
            "cwd": str(tmp_path),
        }
    )
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "restoration",
            "--default",
            "subagent=~/rules.md",
            "--home",
            str(home),
        ],
        input=start_ev,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    reply1 = json.loads(p1.stdout)
    assert list(reply1.keys()) == ["context"]
    assert str(doc) in reply1["context"]

    compact_ev = json.dumps(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "subagent",
            "automated": False,
            "session_id": "sub-e2e-1",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
        }
    )
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "restoration",
            "--note",
            "Review subscribed docs.",
            "--home",
            str(home),
        ],
        input=compact_ev,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    reply2 = json.loads(p2.stdout)
    assert list(reply2.keys()) == ["context"]
    assert "Keep this constraint verbatim" in reply2["context"]
    assert "Review subscribed docs." in reply2["context"]
    assert str(doc) in reply2["context"]


def test_post_compact_seeding_records_session_id_and_avoids_spurious_handoff(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = home / "guide.md"
    doc.write_text("Always verify every invariant before shipping.\n", encoding="utf-8")

    compact_ev = {
        "event": "PostCompact",
        "agent": "claude",
        "launch": "interactive-cli",
        "automated": False,
        "session_id": "sid-pc-seed",
        "cwd": str(tmp_path),
    }
    ctx_pc = agentkit.agent.run_restoration(
        compact_ev, defaults=[("interactive-cli", "~/guide.md")], home=home
    )
    assert ctx_pc is not None and str(doc) in ctx_pc
    st = agentkit.agent.read_subscriptions("sid-pc-seed", home=home)
    assert st is not None and st.last_session_id == "sid-pc-seed"

    post_ev = {
        **compact_ev,
        "event": "PostTool",
        "tool_class": "shell",
        "command": "ls",
    }
    assert agentkit.agent.run_restoration(post_ev, home=home) is None
    nudge1 = agentkit.agent.run_restoration(post_ev, home=home)
    assert nudge1 is not None and "reminder 1/3" in nudge1

    start_same = {**compact_ev, "event": "SessionStart"}
    ctx_same = agentkit.agent.run_restoration(
        start_same, defaults=[("interactive-cli", "~/guide.md")], home=home
    )
    assert ctx_same is not None
    assert "Read any subscribed files" not in ctx_same
    st_after = agentkit.agent.read_subscriptions("sid-pc-seed", home=home)
    assert st_after is not None and st_after.read_tracker is not None
    assert st_after.read_tracker.nudges == 1


def test_early_returns_bypass_scope_resolution_on_bad_target_or_sid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))

    deferred_codex = {
        "event": "SessionStart",
        "agent": "codex",
        "launch": "t3-thread",
        "automated": False,
        "session_id": "bad:colon:sid",
        "cwd": str(tmp_path),
    }
    assert agentkit.agent.run_restoration(deferred_codex, home=home) is None

    prompt_claude = {
        "event": "PromptSubmit",
        "agent": "claude",
        "launch": "t3-thread",
        "automated": False,
        "session_id": "bad:colon:sid",
        "inbox_target": "not-a-valid-t3-token",
        "cwd": str(tmp_path),
    }
    assert agentkit.agent.run_restoration(prompt_claude, home=home) is None

    from agentkit.agent._sub_store import mark_announced

    mark_announced("announced:sid", home=home)
    prompt_codex_announced = {
        "event": "PromptSubmit",
        "agent": "codex",
        "launch": "t3-thread",
        "automated": False,
        "session_id": "announced:sid",
        "inbox_target": "not-a-valid-t3-token",
        "cwd": str(tmp_path),
    }
    assert agentkit.agent.run_restoration(prompt_codex_announced, home=home) is None


def test_default_spec_strips_surrounding_spaces() -> None:
    from agentkit.agent._sub_cli import _default_spec

    assert _default_spec("interactive-cli= ~/a.md ") == ("interactive-cli", "~/a.md")
