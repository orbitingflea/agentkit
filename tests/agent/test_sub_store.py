"""Tests for subscription scope addressing, atomic store persistence, hygiene, and CLI."""

from __future__ import annotations

import base64
import concurrent.futures
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._sub_scope import dir_chain, scope_from_event
from agentkit.agent._sub_store import (
    is_announced,
    log_subscription_error,
    mark_announced,
    prune_idle_subscriptions,
    sync_scope_state,
)

SRC = Path(__file__).resolve().parent.parent / "src"


def _make_t3_token(base_dir: str, thread_id: str) -> str:
    raw = json.dumps({"b": base_dir, "t": thread_id}, separators=(",", ":")).encode(
        "utf-8"
    )
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"agentkit:t3:v1:{encoded}"


def test_scope_addressing_matches_hooks_rs_parity(tmp_path: Path) -> None:
    real_base = tmp_path / "real-t3"
    real_base.mkdir()
    link_base = tmp_path / "link-t3"
    link_base.symlink_to(real_base)

    token = _make_t3_token(f"  {link_base}/./  ", "  thread-42  ")
    scope = agentkit.agent.resolve_subscription_scope(token)
    expected_base = str(real_base.resolve())
    expected_hash = hashlib.sha256(
        f"t3\0{expected_base}\0thread-42".encode()
    ).hexdigest()
    assert scope.kind == "t3"
    assert scope.base_dir == expected_base
    assert scope.thread_id == "thread-42"
    assert scope.token == token
    assert scope.scope_id == f"t3-{expected_hash}"

    sid = "sess-abc-123"
    s_scope = agentkit.agent.resolve_subscription_scope(sid)
    expected_s_hash = hashlib.sha256(f"s\0{sid}".encode()).hexdigest()
    assert s_scope.kind == "session"
    assert s_scope.session_id == sid
    assert s_scope.token == sid
    assert s_scope.scope_id == f"s-{expected_s_hash}"

    ev_t3 = {"session_id": sid, "inbox_target": token, "t3_thread_id": "ignored"}
    assert scope_from_event(ev_t3) == scope
    ev_fresh = {"session_id": sid, "t3_thread_id": "thread-42"}
    assert scope_from_event(ev_fresh) == s_scope


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "   ",
        "a\0b",
        "x" * 121,
        "other:prefix",
        "agentkit:t3:v1:",
        "agentkit:t3:v1:!!!",
        "agentkit:t3:v1:a",
        "agentkit:t3:v1:" + base64.urlsafe_b64encode(b"[]").decode().rstrip("="),
        "agentkit:t3:v1:"
        + base64.urlsafe_b64encode(b'{"b":"/x","t":"y","z":1}').decode().rstrip("="),
        "agentkit:t3:v1:"
        + base64.urlsafe_b64encode(b'{"b":"","t":"y"}').decode().rstrip("="),
        "agentkit:t3:v1:"
        + base64.urlsafe_b64encode(b'{"b":"/x","t":"   "}').decode().rstrip("="),
    ],
)
def test_malformed_tokens_fail_loud(bad_token: str) -> None:
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.resolve_subscription_scope(bad_token)


def test_lazy_creation_creates_zero_files_on_read_or_unsub(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "doc.md"
    doc.write_text("hi\n", encoding="utf-8")

    assert agentkit.agent.read_subscriptions("sess-1", home=home) is None
    assert agentkit.agent.unsubscribe("sess-1", [doc], home=home) is None
    assert not (home / ".agentkit").exists()


def test_subscribe_hygiene_dedup_permissions_and_unsubscribe(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    target_dir = tmp_path / "real"
    target_dir.mkdir()
    real_file = target_dir / "guide.md"
    real_file.write_text("rules\n", encoding="utf-8")

    skills_dir = home / ".agents" / "skills" / "demo"
    skills_dir.mkdir(parents=True)
    symlink_file = skills_dir / "SKILL.md"
    symlink_file.symlink_to(real_file)

    extra = tmp_path / "spec.md"
    extra.write_text("spec\n", encoding="utf-8")

    state = agentkit.agent.subscribe(
        "sess-1",
        ["~/.agents/skills/demo/SKILL.md", str(real_file), "./spec.md"],
        home=home,
        cwd=tmp_path,
        session_id="sess-1",
    )
    assert state.version == 1
    assert state.entries == (str(symlink_file), str(extra))
    assert state.last_session_id == "sess-1"
    assert state.updated_at is not None

    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    scope = agentkit.agent.resolve_subscription_scope("sess-1")
    state_file = subs_dir / f"{scope.scope_id}.json"
    assert (os.lstat(subs_dir).st_mode & 0o777) == 0o700
    assert (os.lstat(state_file).st_mode & 0o777) == 0o600

    again = agentkit.agent.subscribe("sess-1", [real_file], home=home)
    assert again.entries == state.entries

    extra.unlink()
    after_unsub = agentkit.agent.unsubscribe("sess-1", [real_file, extra], home=home)
    assert after_unsub is not None
    assert after_unsub.entries == ()
    assert state_file.is_file()

    idempotent = agentkit.agent.unsubscribe("sess-1", [real_file], home=home)
    assert idempotent is not None and idempotent.entries == ()


def test_subscribe_rejects_non_regular_files_atomically(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    good = tmp_path / "good.md"
    good.write_text("ok\n", encoding="utf-8")
    folder = tmp_path / "dir"
    folder.mkdir()
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    dangling = tmp_path / "dangling.md"
    dangling.symlink_to(tmp_path / "missing.md")
    link_to_dir = tmp_path / "link-dir"
    link_to_dir.symlink_to(folder)

    for bad in (tmp_path / "missing.md", folder, fifo, dangling, link_to_dir):
        with pytest.raises(agentkit.agent.ConfigError):
            agentkit.agent.subscribe("sess-2", [good, bad], home=home)
    assert not (home / ".agentkit").exists()


def test_symlinked_state_and_corrupt_json_rejected(tmp_path: Path) -> None:
    home = tmp_path / "home"
    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    subs_dir.mkdir(parents=True)
    scope = agentkit.agent.resolve_subscription_scope("sess-corrupt")
    state_file = subs_dir / f"{scope.scope_id}.json"
    state_file.write_text("{not json", encoding="utf-8")

    with pytest.raises(agentkit.agent.SubscriptionError, match="corrupt"):
        agentkit.agent.read_subscriptions("sess-corrupt", home=home)
    doc = tmp_path / "doc.md"
    doc.write_text("ok\n", encoding="utf-8")
    with pytest.raises(agentkit.agent.SubscriptionError, match="corrupt"):
        agentkit.agent.subscribe("sess-corrupt", [doc], home=home)
    with pytest.raises(agentkit.agent.SubscriptionError, match="corrupt"):
        agentkit.agent.unsubscribe("sess-corrupt", [doc], home=home)

    state_file.unlink()
    state_file.symlink_to(doc)
    with pytest.raises(agentkit.agent.SubscriptionError):
        agentkit.agent.read_subscriptions("sess-corrupt", home=home)

    evil_home = tmp_path / "evil"
    (evil_home / ".agentkit").mkdir(parents=True)
    (evil_home / ".agentkit" / "state").symlink_to(tmp_path)
    with pytest.raises(agentkit.agent.SubscriptionError):
        agentkit.agent.subscribe("sess-sym", [doc], home=evil_home)


def test_pruning_and_announced_sentinels(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "doc.md"
    doc.write_text("ok\n", encoding="utf-8")

    agentkit.agent.subscribe("old-scope", [doc], home=home)
    agentkit.agent.subscribe("fresh-scope", [doc], home=home)
    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    old_id = agentkit.agent.resolve_subscription_scope("old-scope").scope_id
    fresh_id = agentkit.agent.resolve_subscription_scope("fresh-scope").scope_id
    old_file = subs_dir / f"{old_id}.json"
    old_ts = time.time() - 31 * 86400
    os.utime(old_file, (old_ts, old_ts))

    assert prune_idle_subscriptions(home, exclude_scope_id=fresh_id) == 1
    assert not old_file.exists()
    assert (subs_dir / f"{fresh_id}.json").exists()
    assert (subs_dir / ".lock").exists()

    assert not is_announced("sid-a", home=home)
    mark_announced("sid-a", home=home)
    assert is_announced("sid-a", home=home)
    ann_dir = subs_dir / ".announced"
    old_sentinel = next(ann_dir.iterdir())
    assert stat.S_ISREG(os.lstat(old_sentinel).st_mode)
    assert os.lstat(old_sentinel).st_size == 0
    old_ann = time.time() - 8 * 86400
    os.utime(old_sentinel, (old_ann, old_ann))

    mark_announced("sid-b", home=home)
    assert not is_announced("sid-a", home=home)
    assert is_announced("sid-b", home=home)


def test_concurrent_subscribes_preserve_all_entries(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    files = []
    for i in range(12):
        f = tmp_path / f"f-{i}.md"
        f.write_text(f"doc {i}\n", encoding="utf-8")
        files.append(f)

    def worker(path: Path) -> None:
        agentkit.agent.subscribe("shared-scope", [path], home=home)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, files))

    state = agentkit.agent.read_subscriptions("shared-scope", home=home)
    assert state is not None
    assert set(state.entries) == {str(f) for f in files}


def test_cli_subscribe_unsubscribe_subscriptions_and_event_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc_a = tmp_path / "a.md"
    doc_b = tmp_path / "b.md"
    doc_a.write_text("a\n", encoding="utf-8")
    doc_b.write_text("b\n", encoding="utf-8")
    token = _make_t3_token(str(tmp_path), "thr-9")

    assert main(["subscriptions", "--of", token, "--home", str(home), "--json"]) == 0
    empty_json = json.loads(capsys.readouterr().out)
    assert empty_json["entries"] == [] and empty_json["token"] == token
    assert not (home / ".agentkit").exists()

    assert main(["subscribe", "--to", token, "--home", str(home), str(doc_a)]) == 0
    assert capsys.readouterr().out.strip() == str(doc_a)

    event_payload = json.dumps(
        {
            "event": "SessionStart",
            "agent": "claude",
            "launch": "t3-thread",
            "automated": False,
            "session_id": "sid-9",
            "inbox_target": token,
            "cwd": str(tmp_path),
        }
    )
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(event_payload))
    assert main(["subscribe", "--event", "--home", str(home), "b.md"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(doc_a), str(doc_b)]

    monkeypatch.setattr(sys, "stdin", io.StringIO(event_payload))
    assert main(["subscriptions", "--event", "--home", str(home), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["entries"] == [str(doc_a), str(doc_b)]
    assert listed["last_session_id"] == "sid-9"

    assert main(["unsubscribe", "--to", token, "--home", str(home), str(doc_a)]) == 0
    assert capsys.readouterr().out.strip() == str(doc_b)

    assert (
        main(["subscribe", "--to", "bad:token", "--home", str(home), str(doc_a)]) == 1
    )
    assert "invalid opaque target" in capsys.readouterr().err

    env = {**os.environ, "PYTHONPATH": str(SRC)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "subscriptions",
            "--of",
            token,
            "--home",
            str(home),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(doc_b)


def test_t3_base_dir_leading_double_slash_matches_hooks_rs() -> None:
    t1 = _make_t3_token("//nonexistent-t3-dir/sub", "thr-1")
    t2 = _make_t3_token("/nonexistent-t3-dir/sub", "thr-1")
    s1 = agentkit.agent.resolve_subscription_scope(t1)
    s2 = agentkit.agent.resolve_subscription_scope(t2)
    assert s1.base_dir == "/nonexistent-t3-dir/sub"
    assert s1.scope_id == s2.scope_id


@pytest.mark.parametrize(
    "argv",
    [
        ["subscribe", "a.md"],
        ["subscribe", "--to", "sid", "--event", "a.md"],
        ["unsubscribe", "a.md"],
        ["subscriptions"],
        ["subscriptions", "--of", "sid", "--event"],
        ["restoration", "--default", "badspec"],
        ["restoration", "--default", "unknown-launch=/tmp/a.md"],
        ["restoration", "--default", "t3-thread="],
    ],
)
def test_subscription_cli_bad_args_exit_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


def test_subscribe_and_unsubscribe_reject_bare_string_bytes_and_path(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "doc.md"
    doc.write_text("ok\n", encoding="utf-8")
    agentkit.agent.subscribe("sess-str", [doc], home=home)

    bad_inputs: list[Any] = [
        str(doc),
        str(doc).encode(),
        bytearray(str(doc).encode()),
        doc,
    ]
    for bad in bad_inputs:
        with pytest.raises(agentkit.agent.ConfigError, match="sequence of paths"):
            agentkit.agent.subscribe("sess-str", bad, home=home)
        with pytest.raises(agentkit.agent.ConfigError, match="sequence of paths"):
            agentkit.agent.unsubscribe("sess-str", bad, home=home)

    state = agentkit.agent.read_subscriptions("sess-str", home=home)
    assert state is not None and state.entries == (str(doc),)


def test_dir_chain_wraps_mkdir_and_chmod_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(agentkit.agent.SubscriptionError, match="cannot create"):
        dir_chain(blocker, ("state",), create=True)

    base = tmp_path / "base"
    state_dir = base / "state"
    state_dir.mkdir(parents=True)
    os.chmod(state_dir, 0o755)

    def fail_chmod(path: object, mode: int) -> None:
        raise PermissionError("read-only fs")

    monkeypatch.setattr(os, "chmod", fail_chmod)
    with pytest.raises(agentkit.agent.SubscriptionError, match="cannot chmod"):
        dir_chain(base, ("state",), create=True)


def test_dot_agentkit_symlink_allowed_and_mode_preserved(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("ok\n", encoding="utf-8")

    home_mode = tmp_path / "home-mode"
    dot_dir = home_mode / ".agentkit"
    dot_dir.mkdir(parents=True)
    os.chmod(dot_dir, 0o755)
    agentkit.agent.subscribe("sess-mode", [doc], home=home_mode)
    assert (os.lstat(dot_dir).st_mode & 0o777) == 0o755
    assert (os.lstat(dot_dir / "state").st_mode & 0o777) == 0o700
    assert (os.lstat(dot_dir / "state" / "subscriptions").st_mode & 0o777) == 0o700

    real_dot = tmp_path / "real-agentkit"
    real_dot.mkdir()
    os.chmod(real_dot, 0o755)
    home_link = tmp_path / "home-link"
    home_link.mkdir()
    (home_link / ".agentkit").symlink_to(real_dot)

    state = agentkit.agent.subscribe("sess-link", [doc], home=home_link)
    assert state.entries == (str(doc),)
    assert agentkit.agent.read_subscriptions("sess-link", home=home_link) == state
    mark_announced("sid-link", home=home_link)
    assert is_announced("sid-link", home=home_link)
    log_subscription_error("test err", home=home_link, session_id="sid-link")
    assert (real_dot / "state" / "errors.jsonl").is_file()
    assert (os.lstat(real_dot).st_mode & 0o777) == 0o755
    assert (os.lstat(real_dot / "state").st_mode & 0o777) == 0o700


def test_active_reads_and_noops_refresh_mtime_against_pruning(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "doc.md"
    doc.write_text("ok\n", encoding="utf-8")
    other = tmp_path / "other.md"
    other.write_text("other\n", encoding="utf-8")

    agentkit.agent.subscribe("active-scope", [doc], home=home, session_id="sid-1")
    scope = agentkit.agent.resolve_subscription_scope("active-scope")
    state_file = (
        home / ".agentkit" / "state" / "subscriptions" / f"{scope.scope_id}.json"
    )
    old_ts = time.time() - 31 * 86400

    for action in (
        lambda: agentkit.agent.read_subscriptions(scope, home=home),
        lambda: sync_scope_state(
            scope, session_id="sid-1", update_session=False, home=home
        ),
        lambda: sync_scope_state(
            scope, session_id="sid-1", update_session=True, home=home
        ),
        lambda: agentkit.agent.subscribe(scope, [doc], home=home, session_id="sid-1"),
        lambda: agentkit.agent.unsubscribe(scope, [other], home=home),
    ):
        os.utime(state_file, (old_ts, old_ts))
        action()
        assert prune_idle_subscriptions(home) == 0
        assert state_file.is_file()


def test_prune_idle_subscriptions_serializes_with_subs_lock(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc1 = tmp_path / "doc1.md"
    doc2 = tmp_path / "doc2.md"
    doc1.write_text("1\n", encoding="utf-8")
    doc2.write_text("2\n", encoding="utf-8")

    agentkit.agent.subscribe("raced-scope", [doc1], home=home)
    scope = agentkit.agent.resolve_subscription_scope("raced-scope")
    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    state_file = subs_dir / f"{scope.scope_id}.json"
    old_ts = time.time() - 31 * 86400
    os.utime(state_file, (old_ts, old_ts))

    lock_fd = os.open(subs_dir / ".lock", os.O_RDWR)
    pruned: list[int] = []
    started = threading.Event()
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        def run_prune() -> None:
            started.set()
            pruned.append(prune_idle_subscriptions(home))

        t = threading.Thread(target=run_prune)
        t.start()
        assert started.wait(timeout=2.0)
        time.sleep(0.05)
        assert t.is_alive()

        fresh = subs_dir / ".fresh.tmp"
        fresh.write_text(state_file.read_text(encoding="utf-8"), encoding="utf-8")
        os.replace(fresh, state_file)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    t.join(timeout=5.0)
    assert not t.is_alive()
    assert pruned == [0]
    assert state_file.is_file()
