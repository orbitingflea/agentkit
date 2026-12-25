"""Tests for SessionStart, Codex PromptSubmit, handoff, and restoration CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import sub_ev as _ev
from fakes import t3_token as _make_t3_token
from fakes import write_claude_transcript as _write_claude_transcript

import agentkit.agent

SRC = Path(__file__).resolve().parents[2] / "src"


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
        fresh_ev = _ev("claude", f"fresh-{fresh_launch}", tmp_path, launch=fresh_launch)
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

    t3_ev = _ev(
        "claude", "claude-sid-1", tmp_path, launch="t3-thread", inbox_target=token
    )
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
    start_ev = _ev("codex", "codex-sid-1", tmp_path, launch="t3-delegate")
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

    prompt_ev = _ev(
        "codex",
        "codex-sid-1",
        tmp_path,
        event="PromptSubmit",
        launch="t3-delegate",
        inbox_target=token,
        prompt="do work",
    )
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
    start_ev = json.dumps(_ev("claude", "sub-e2e-1", tmp_path, launch="subagent"))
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
        _ev(
            "claude",
            "sub-e2e-1",
            tmp_path,
            transcript,
            event="PostCompact",
            launch="subagent",
        )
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

    compact_ev = _ev("claude", "sid-pc-seed", tmp_path, event="PostCompact")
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

    deferred_codex = _ev("codex", "bad:colon:sid", tmp_path, launch="t3-thread")
    assert agentkit.agent.run_restoration(deferred_codex, home=home) is None

    prompt_claude = _ev(
        "claude",
        "bad:colon:sid",
        tmp_path,
        event="PromptSubmit",
        launch="t3-thread",
        inbox_target="not-a-valid-t3-token",
    )
    assert agentkit.agent.run_restoration(prompt_claude, home=home) is None

    from agentkit.agent._sub_store import mark_announced

    mark_announced("announced:sid", home=home)
    prompt_codex_announced = _ev(
        "codex",
        "announced:sid",
        tmp_path,
        event="PromptSubmit",
        launch="t3-thread",
        inbox_target="not-a-valid-t3-token",
    )
    assert agentkit.agent.run_restoration(prompt_codex_announced, home=home) is None


def test_default_spec_strips_surrounding_spaces() -> None:
    from agentkit.agent._sub_cli import _default_spec

    assert _default_spec("interactive-cli= ~/a.md ") == ("interactive-cli", "~/a.md")
