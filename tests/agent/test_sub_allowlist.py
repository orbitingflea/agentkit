"""Tests for named subscription allowlists, sync intersection, and CLI wiring."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agentkit.agent
from agentkit.agent._cli import main

SRC = Path(__file__).resolve().parent.parent / "src"


def _make_t3_token(base_dir: str, thread_id: str) -> str:
    raw = json.dumps({"b": base_dir, "t": thread_id}, separators=(",", ":")).encode()
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"agentkit:t3:v1:{encoded}"


def test_allowlist_persisted_v1_compat_intersection_and_name_resolution(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    guide_real = real_dir / "guide.md"
    guide_real.write_text("guide rules\n", encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text("spec rules\n", encoding="utf-8")
    unlisted = tmp_path / "unlisted.md"
    unlisted.write_text("extra\n", encoding="utf-8")

    link_dir = home / "catalog"
    link_dir.mkdir()
    guide_link = link_dir / "guide.md"
    guide_link.symlink_to(guide_real)

    token = _make_t3_token(str(tmp_path), "thr-allow")
    scope = agentkit.agent.resolve_subscription_scope(token)
    state_file = (
        home / ".agentkit" / "state" / "subscriptions" / f"{scope.scope_id}.json"
    )

    state_file.parent.mkdir(parents=True)
    legacy_v1 = {
        "version": 1,
        "entries": [str(guide_real), str(unlisted)],
        "last_session_id": "sid-old",
        "updated_at": "2026-12-10T00:00:00Z",
    }
    state_file.write_text(json.dumps(legacy_v1) + "\n", encoding="utf-8")

    loaded_legacy = agentkit.agent.read_subscriptions(token, home=home)
    assert loaded_legacy is not None
    assert loaded_legacy.allowlist is None
    assert loaded_legacy.entries == (str(guide_real), str(unlisted))

    ev = {
        "event": "SessionStart",
        "agent": "claude",
        "launch": "t3-thread",
        "automated": False,
        "session_id": "sid-new",
        "inbox_target": token,
        "cwd": str(tmp_path),
    }
    ctx = agentkit.agent.run_restoration(
        ev,
        allowlist=[("spec", str(spec)), ("guide", "~/catalog/guide.md")],
        home=home,
    )
    assert ctx is not None
    assert "allowed: guide, spec" in ctx
    assert "<name|path>..." in ctx
    assert str(guide_real) in ctx
    assert str(unlisted) not in ctx

    synced = agentkit.agent.read_subscriptions(token, home=home)
    assert synced is not None
    assert synced.version == 1
    assert synced.entries == (str(guide_real),)
    assert synced.allowlist == (("guide", str(guide_link)), ("spec", str(spec)))

    raw_json = json.loads(state_file.read_text(encoding="utf-8"))
    assert raw_json["version"] == 1
    assert raw_json["allowlist"] == {"guide": str(guide_link), "spec": str(spec)}

    sub_by_name = agentkit.agent.subscribe(token, ["spec"], home=home)
    assert sub_by_name.entries == (str(guide_real), str(spec))

    sub_by_real = agentkit.agent.subscribe(token, [guide_real], home=home)
    assert sub_by_real.entries == (str(guide_real), str(spec))

    with pytest.raises(agentkit.agent.ConfigError) as err:
        agentkit.agent.subscribe(token, ["not-allowed"], home=home)
    msg = str(err.value)
    assert "guide=" in msg and "spec=" in msg

    with pytest.raises(agentkit.agent.ConfigError) as err_path:
        agentkit.agent.subscribe(token, [unlisted], home=home)
    assert "guide=" in str(err_path.value) and "spec=" in str(err_path.value)

    with pytest.raises(agentkit.agent.ConfigError) as err_unsub:
        agentkit.agent.unsubscribe(token, ["bogus"], home=home)
    assert "guide=" in str(err_unsub.value) and "spec=" in str(err_unsub.value)

    after_unsub_name = agentkit.agent.unsubscribe(token, ["spec"], home=home)
    assert after_unsub_name is not None
    assert after_unsub_name.entries == (str(guide_real),)

    after_unsub_path = agentkit.agent.unsubscribe(token, [guide_link], home=home)
    assert after_unsub_path is not None
    assert after_unsub_path.entries == ()

    compact_ctx = agentkit.agent.run_restoration(
        {**ev, "event": "PostCompact"},
        home=home,
    )
    assert compact_ctx is not None
    assert "allowed: guide, spec" in compact_ctx
    still_set = agentkit.agent.read_subscriptions(token, home=home)
    assert still_set is not None and still_set.allowlist == (
        ("guide", str(guide_link)),
        ("spec", str(spec)),
    )


def test_allowlist_persists_on_empty_defaults_and_stays_unrestricted_when_unset(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc_a = tmp_path / "a.md"
    doc_b = tmp_path / "b.md"
    doc_a.write_text("a\n", encoding="utf-8")
    doc_b.write_text("b\n", encoding="utf-8")

    ev_restricted = {
        "event": "SessionStart",
        "agent": "claude",
        "launch": "interactive-cli",
        "automated": False,
        "session_id": "sid-restricted",
        "cwd": str(tmp_path),
    }
    ctx = agentkit.agent.run_restoration(
        ev_restricted,
        defaults=[("interactive-cli", str(doc_b))],
        allowlist={"alpha": doc_a},
        home=home,
    )
    assert ctx is not None
    assert "allowed: alpha" in ctx
    assert "Read these subscribed files" not in ctx
    st = agentkit.agent.read_subscriptions("sid-restricted", home=home)
    assert (
        st is not None and st.entries == () and st.allowlist == (("alpha", str(doc_a)),)
    )

    with pytest.raises(agentkit.agent.ConfigError, match="alpha="):
        agentkit.agent.subscribe("sid-restricted", [doc_b], home=home)
    st2 = agentkit.agent.subscribe("sid-restricted", ["alpha"], home=home)
    assert st2.entries == (str(doc_a),)

    ev_open = {**ev_restricted, "session_id": "sid-open"}
    ctx_open = agentkit.agent.run_restoration(ev_open, home=home)
    assert ctx_open is not None
    assert "allowed:" not in ctx_open
    assert "<path>..." in ctx_open
    open_st = agentkit.agent.subscribe("sid-open", [doc_b], home=home)
    assert open_st.entries == (str(doc_b),) and open_st.allowlist is None


def test_allowlist_cli_flags_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc_a = tmp_path / "a.md"
    doc_b = tmp_path / "b.md"
    doc_a.write_text("alpha body\n", encoding="utf-8")
    doc_b.write_text("beta body\n", encoding="utf-8")

    for bad in ("no-equals", "=path.md", "bad/name=a.md", "bad name=a.md", "name="):
        with pytest.raises(SystemExit) as exc:
            main(["restoration", "--allow", bad])
        assert exc.value.code == 2

    ev = json.dumps(
        {
            "event": "SessionStart",
            "agent": "claude",
            "launch": "interactive-cli",
            "automated": False,
            "session_id": "cli-allow-1",
            "cwd": str(tmp_path),
        }
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "restoration",
            "--allow",
            f"alpha={doc_a}",
            "--allow",
            f"beta={doc_b}",
            "--home",
            str(home),
        ],
        input=ev,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    reply = json.loads(proc.stdout)
    assert "allowed: alpha, beta" in reply["context"]

    assert main(["subscribe", "--to", "cli-allow-1", "--home", str(home), "alpha"]) == 0
    assert capsys.readouterr().out.strip() == str(doc_a)

    assert (
        main(["subscriptions", "--of", "cli-allow-1", "--home", str(home), "--json"])
        == 0
    )
    listed = json.loads(capsys.readouterr().out)
    assert listed["entries"] == [str(doc_a)]
    assert listed["allowlist"] == {"alpha": str(doc_a), "beta": str(doc_b)}

    assert (
        main(["subscribe", "--to", "cli-allow-1", "--home", str(home), "unknown"]) == 1
    )
    assert "alpha=" in capsys.readouterr().err


def test_explicit_empty_allowlist_denies_all_and_replaces_existing(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = tmp_path / "doc.md"
    doc.write_text("strict rule body\n", encoding="utf-8")

    ev_empty = {
        "event": "SessionStart",
        "agent": "claude",
        "launch": "interactive-cli",
        "automated": False,
        "session_id": "sid-empty-allow",
        "cwd": str(tmp_path),
    }
    ctx = agentkit.agent.run_restoration(
        ev_empty,
        defaults=[("interactive-cli", str(doc))],
        allowlist={},
        home=home,
    )
    assert ctx is not None
    assert "<name|path>..." in ctx
    assert "allowed: (none)" in ctx
    assert "Read these subscribed files" not in ctx
    st = agentkit.agent.read_subscriptions("sid-empty-allow", home=home)
    assert st is not None and st.allowlist == () and st.entries == ()
    with pytest.raises(agentkit.agent.ConfigError, match=r"allowed: \(none\)"):
        agentkit.agent.subscribe("sid-empty-allow", [doc], home=home)

    ev_replace = {**ev_empty, "session_id": "sid-replace-allow"}
    agentkit.agent.run_restoration(
        ev_replace,
        defaults=[("interactive-cli", str(doc))],
        allowlist={"doc": doc},
        home=home,
    )
    before = agentkit.agent.read_subscriptions("sid-replace-allow", home=home)
    assert before is not None and before.entries == (str(doc),)

    ctx_cleared = agentkit.agent.run_restoration(ev_replace, allowlist=(), home=home)
    assert ctx_cleared is not None and "allowed: (none)" in ctx_cleared
    after = agentkit.agent.read_subscriptions("sid-replace-allow", home=home)
    assert after is not None and after.allowlist == () and after.entries == ()
    assert after.read_tracker is None
    with pytest.raises(agentkit.agent.ConfigError, match=r"allowed: \(none\)"):
        agentkit.agent.subscribe("sid-replace-allow", [doc], home=home)
