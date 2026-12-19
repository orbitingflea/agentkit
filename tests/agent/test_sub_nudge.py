"""Tests for content-verified subscription read tracking, PostTool nudges, and sentinels."""

from __future__ import annotations

import fcntl
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _sub_nudge
from agentkit.agent._cli import main

SRC = Path(__file__).resolve().parents[2] / "src"


def _pending_sentinel(home: Path, token: str) -> Path:
    scope = agentkit.agent.resolve_subscription_scope(token)
    return home / ".agentkit" / "state" / "subscriptions" / ".pending" / scope.scope_id


def _append_jsonl(path: Path, row: dict[str, Any], *, newline: bool = True) -> None:
    line = json.dumps(row) + ("\n" if newline else "")
    with open(path, "ab") as fh:
        fh.write(line.encode("utf-8"))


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


def _claude_result(
    content: str, *, is_error: bool = False, call_id: str = "tu-1"
) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "is_error": is_error,
                    "content": content,
                }
            ],
        },
    }


def _make_large_doc(path: Path, tag: str) -> str:
    lines = ["---", f"name: {tag}", "---", "# Heading"]
    for i in range(1, 31):
        lines.append(
            f"Rule {i:02d} for {tag}: verify every requirement before editing code."
        )
    body = "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")
    return body


def test_read_tool_requires_transcript_body_and_tracks_multi_file_progress(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    real_a = tmp_path / "real_a.md"
    body_a = _make_large_doc(real_a, "alpha")
    link_a = home / "a.md"
    link_a.symlink_to(real_a)
    doc_b = home / "b.md"
    body_b = "Beta rule body: test every public contract.\n"
    doc_b.write_text(body_b, encoding="utf-8")

    tr = tmp_path / "claude.jsonl"
    tr.write_text("", encoding="utf-8")
    sid = "sess-read-1"
    start_ev = _ev("claude", sid, tmp_path, tr)
    ctx = agentkit.agent.run_restoration(
        start_ev,
        defaults=[("interactive-cli", "~/a.md"), ("interactive-cli", "~/b.md")],
        home=home,
    )
    assert ctx is not None and str(link_a) in ctx and str(doc_b) in ctx

    sentinel = _pending_sentinel(home, sid)
    assert sentinel.is_file()
    st = os.lstat(sentinel)
    assert (
        stat.S_ISREG(st.st_mode) and st.st_size == 0 and (st.st_mode & 0o777) == 0o600
    )

    _append_jsonl(tr, _claude_result("".join(body_a.splitlines(True)[:5])))
    _append_jsonl(tr, _claude_result(body_a, is_error=True, call_id="tu-err"))
    read_a_ev = {
        **start_ev,
        "event": "PostTool",
        "tool_class": "read",
        "file_path": str(real_a),
    }
    assert agentkit.agent.run_restoration(read_a_ev, home=home) is None
    nudge1 = agentkit.agent.run_restoration(read_a_ev, home=home)
    assert nudge1 is not None and "reminder 1/3" in nudge1
    assert str(link_a) in nudge1 and str(doc_b) in nudge1

    _append_jsonl(tr, _claude_result(body_a, call_id="tu-a"))
    assert agentkit.agent.run_restoration(read_a_ev, home=home) is None
    assert sentinel.is_file()
    state = agentkit.agent.read_subscriptions(sid, home=home)
    assert state is not None and state.read_tracker is not None
    assert state.read_tracker.pending == (str(doc_b),)
    assert state.read_tracker.nudges == 1

    shell_ev = {**start_ev, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(shell_ev, home=home) is None
    nudge2 = agentkit.agent.run_restoration(shell_ev, home=home)
    assert nudge2 is not None and "reminder 2/3" in nudge2
    assert str(doc_b) in nudge2 and str(link_a) not in nudge2

    _append_jsonl(tr, _claude_result(body_b, call_id="tu-b"))
    read_b_ev = {
        **start_ev,
        "event": "PostTool",
        "tool_class": "read",
        "file_path": str(doc_b),
    }
    assert agentkit.agent.run_restoration(read_b_ev, home=home) is None
    assert not sentinel.exists()
    cleared = agentkit.agent.read_subscriptions(sid, home=home)
    assert cleared is not None and cleared.read_tracker is None


def test_full_body_multi_anchor_chunked_reads_and_three_providers(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "rules.md"
    body = _make_large_doc(doc, "strict-policy")
    body_lines = body.splitlines()

    cl_tr = tmp_path / "claude.jsonl"
    cl_tr.write_text("", encoding="utf-8")
    cl_base = _ev("claude", "cl-verify", tmp_path, cl_tr)
    agentkit.agent.run_restoration(
        cl_base, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(
        cl_tr,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-1",
                        "name": "Bash",
                        "input": {"command": f"echo {body!r}"},
                    }
                ],
            },
        },
    )
    _append_jsonl(
        cl_tr,
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": body}},
    )
    _append_jsonl(cl_tr, _claude_result("\n".join(body_lines[:18]), call_id="tu-half1"))
    cl_read = {
        **cl_base,
        "event": "PostTool",
        "tool_class": "read",
        "file_path": str(doc),
    }
    assert agentkit.agent.run_restoration(cl_read, home=home) is None
    nudge1 = agentkit.agent.run_restoration(cl_read, home=home)
    assert nudge1 is not None and "reminder 1/3" in nudge1

    numbered_tail = "\n".join(
        f"    {i}\u2192{ln}" for i, ln in enumerate(body_lines[18:], start=19)
    )
    _append_jsonl(cl_tr, _claude_result(numbered_tail, call_id="tu-half2"))
    assert agentkit.agent.run_restoration(cl_read, home=home) is None
    assert not _pending_sentinel(home, "cl-verify").exists()

    tail_tr = tmp_path / "claude-tail.jsonl"
    tail_tr.write_text("", encoding="utf-8")
    tail_base = _ev("claude", "cl-tail", tmp_path, tail_tr)
    agentkit.agent.run_restoration(
        tail_base, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(tail_tr, _claude_result(numbered_tail, call_id="tu-tail-only"))
    tail_post = {
        **tail_base,
        "event": "PostTool",
        "tool_class": "shell",
        "command": "tail",
    }
    assert agentkit.agent.run_restoration(tail_post, home=home) is None
    nudge_tail = agentkit.agent.run_restoration(tail_post, home=home)
    assert nudge_tail is not None and "reminder 1/3" in nudge_tail

    cx_tr = tmp_path / "codex.jsonl"
    cx_tr.write_text("", encoding="utf-8")
    cx_base = _ev("codex", "cx-verify", tmp_path, cx_tr)
    agentkit.agent.run_restoration(
        cx_base, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(
        cx_tr,
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc-cheat",
                "output": f"Script completed in 0.1s\nOutput:\n{doc} ({len(body)} bytes)\n1",
            },
        },
    )
    _append_jsonl(
        cx_tr,
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc-err",
                "output": f"Process exited with code 1\nOutput:\n{body}",
            },
        },
    )
    cx_post = {**cx_base, "event": "PostTool", "tool_class": "shell", "command": "cat"}
    assert agentkit.agent.run_restoration(cx_post, home=home) is None
    cx_nudge = agentkit.agent.run_restoration(cx_post, home=home)
    assert cx_nudge is not None and "reminder 1/3" in cx_nudge

    _append_jsonl(
        cx_tr,
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc-ok",
                "output": f"Process exited with code 0\nOutput:\n{body}",
            },
        },
    )
    assert agentkit.agent.run_restoration(cx_post, home=home) is None
    assert not _pending_sentinel(home, "cx-verify").exists()

    agy_compact = tmp_path / "transcript.jsonl"
    agy_full = tmp_path / "transcript_full.jsonl"
    agy_compact.write_text(
        json.dumps(
            {
                "step_index": 0,
                "type": "GENERIC",
                "content": body,
                "truncated_fields": ["content"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    agy_full.write_text("", encoding="utf-8")
    agy_base = _ev("agy", "agy-verify", tmp_path, agy_compact)
    agentkit.agent.run_restoration(
        agy_base, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(
        agy_full, {"step_index": 0, "type": "SYSTEM_MESSAGE", "content": body}
    )
    _append_jsonl(
        agy_full,
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "content": body,
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": body}}],
        },
    )
    _append_jsonl(
        agy_full,
        {"step_index": 2, "type": "GENERIC", "status": "FAILED", "content": body},
    )
    _append_jsonl(
        agy_full,
        {
            "step_index": 3,
            "type": "GENERIC",
            "status": "DONE",
            "content": f"Exit code: 0\n\n{body}",
        },
        newline=False,
    )
    agy_post = {**agy_base, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    assert agentkit.agent.run_restoration(agy_post, home=home) is None
    agy_nudge = agentkit.agent.run_restoration(agy_post, home=home)
    assert agy_nudge is not None and "reminder 1/3" in agy_nudge

    with open(agy_full, "ab") as fh:
        fh.write(b"\n")
    assert agentkit.agent.run_restoration(agy_post, home=home) is None
    assert not _pending_sentinel(home, "agy-verify").exists()


def test_scan_runs_lock_free_skips_empty_pending_and_preserves_concurrent_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "guide.md"
    body = _make_large_doc(doc, "lock-free")
    tr = tmp_path / "tr.jsonl"
    tr.write_text("", encoding="utf-8")
    ev = _ev("claude", "sid-lockfree", tmp_path, tr)
    post = {**ev, "event": "PostTool", "tool_class": "shell", "command": "ls"}
    agentkit.agent.run_restoration(
        ev, defaults=[("interactive-cli", str(doc))], home=home
    )
    _append_jsonl(tr, _claude_result(body))

    lock_path = home / ".agentkit" / "state" / "subscriptions" / ".lock"
    real_scan = _sub_nudge.scan_transcript_for_reads
    lock_free_observed: list[bool] = []

    def spy_scan(*args: Any, **kwargs: Any) -> tuple[set[str], str | None, int | None]:
        fd = os.open(lock_path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_free_observed.append(True)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(_sub_nudge, "scan_transcript_for_reads", spy_scan)
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert lock_free_observed == [True]
    assert not _pending_sentinel(home, "sid-lockfree").exists()

    agentkit.agent.run_restoration({**ev, "event": "PostCompact"}, home=home)
    _append_jsonl(tr, _claude_result(body, call_id="tu-pre-race"))

    def racing_scan(
        *args: Any, **kwargs: Any
    ) -> tuple[set[str], str | None, int | None]:
        res = real_scan(*args, **kwargs)
        _append_jsonl(tr, _claude_result("post-compact boundary", call_id="tu-b"))
        agentkit.agent.run_restoration({**ev, "event": "PostCompact"}, home=home)
        return res

    monkeypatch.setattr(_sub_nudge, "scan_transcript_for_reads", racing_scan)
    assert agentkit.agent.run_restoration(post, home=home) is None
    after_race = agentkit.agent.read_subscriptions("sid-lockfree", home=home)
    assert after_race is not None and after_race.read_tracker is not None
    assert after_race.read_tracker.pending == (str(doc),)
    assert _pending_sentinel(home, "sid-lockfree").is_file()

    doc.unlink()
    scan_calls: list[bool] = []

    def fail_if_called(
        *args: Any, **kwargs: Any
    ) -> tuple[set[str], str | None, int | None]:
        scan_calls.append(True)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(_sub_nudge, "scan_transcript_for_reads", fail_if_called)
    assert agentkit.agent.run_restoration(post, home=home) is None
    assert not scan_calls
    assert not _pending_sentinel(home, "sid-lockfree").exists()


def test_post_compact_eof_offset_max_nudges_exhaustion_and_unsubscribe_cleanup(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "policy.md"
    body = _make_large_doc(doc, "compact-policy")
    tr = tmp_path / "claude.jsonl"
    _append_jsonl(tr, _claude_result(body, call_id="pre-compact-read"))

    sid = "sess-compact-nudge"
    agentkit.agent.subscribe(sid, [doc], home=home)
    ev = _ev("claude", sid, tmp_path, tr, event="PostCompact")
    post = {**ev, "event": "PostTool", "tool_class": "shell", "command": "pytest"}
    ctx = agentkit.agent.run_restoration(ev, max_nudges=2, home=home)
    assert ctx is not None and str(doc) in ctx
    sentinel = _pending_sentinel(home, sid)
    assert sentinel.is_file()

    assert agentkit.agent.run_restoration(post, max_nudges=2, home=home) is None
    n1 = agentkit.agent.run_restoration(post, max_nudges=2, home=home)
    assert n1 is not None and "reminder 1/2" in n1 and sentinel.is_file()

    assert agentkit.agent.run_restoration(post, max_nudges=2, home=home) is None
    n2 = agentkit.agent.run_restoration(post, max_nudges=2, home=home)
    assert n2 is not None and "reminder 2/2" in n2 and not sentinel.exists()
    assert agentkit.agent.run_restoration(post, max_nudges=2, home=home) is None

    agentkit.agent.run_restoration(ev, max_nudges=3, home=home)
    assert sentinel.is_file()
    after_unsub = agentkit.agent.unsubscribe(sid, [doc], home=home)
    assert after_unsub is not None and after_unsub.read_tracker is None
    assert not sentinel.exists()


def test_post_tool_cli_max_nudges_flag_and_never_blocks(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = home / "rules.md"
    doc.write_text("Follow every specification detail closely.\n", encoding="utf-8")

    with pytest.raises(SystemExit) as bad_exc:
        main(["restoration", "--max-nudges", "-1"])
    assert bad_exc.value.code == 2

    env = {**os.environ, "PYTHONPATH": str(SRC)}
    start_ev = json.dumps(_ev("claude", "cli-nudge-1", tmp_path))
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "restoration",
            "--default",
            "interactive-cli=~/rules.md",
            "--max-nudges",
            "1",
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

    post_ev = json.dumps(
        _ev(
            "claude",
            "cli-nudge-1",
            tmp_path,
            event="PostTool",
            tool_class="shell",
            command="echo hi",
        )
    )
    cmd = [
        sys.executable,
        "-m",
        "agentkit",
        "restoration",
        "--max-nudges",
        "1",
        "--home",
        str(home),
    ]
    p_grace = subprocess.run(
        cmd, input=post_ev, env=env, capture_output=True, text=True, check=False
    )
    assert p_grace.returncode == 0 and p_grace.stdout == ""
    assert _pending_sentinel(home, "cli-nudge-1").is_file()

    p2 = subprocess.run(
        cmd, input=post_ev, env=env, capture_output=True, text=True, check=False
    )
    assert p2.returncode == 0, p2.stderr
    reply = json.loads(p2.stdout)
    assert list(reply.keys()) == ["context"]
    assert "reminder 1/1" in reply["context"]
    assert not _pending_sentinel(home, "cli-nudge-1").exists()

    p3 = subprocess.run(
        cmd, input=post_ev, env=env, capture_output=True, text=True, check=False
    )
    assert p3.returncode == 0 and p3.stdout == ""
