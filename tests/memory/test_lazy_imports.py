"""Regression tests for lazy `agentkit.memory` re-exports and deferred CLI/hook imports."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest

import agentkit.memory
from agentkit.memory import Pool, SessionContext, append_item, init_v3_pool

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"

_FORBIDDEN_FAST_MODULES = (
    "agentkit.agent._limits",
    "agentkit.agent._mounts",
    "agentkit.agent._platform",
    "agentkit.agent._proc",
    "agentkit.agent._session_reader",
    "agentkit.agent._types",
    "agentkit.agent._view",
    "agentkit.agent._view_archive",
    "agentkit.agent._view_archive_config",
    "agentkit.agent._view_archive_t3",
    "agentkit.agent._view_decode",
    "agentkit.agent._view_render",
    "agentkit.agent._view_types",
    "agentkit.memory._compactor",
    "agentkit.memory._compactor_context",
    "agentkit.memory._compactor_due",
    "agentkit.memory._compactor_mcp",
    "agentkit.memory._compactor_plan",
    "agentkit.memory._compactor_wake",
    "agentkit.memory._drain",
    "agentkit.memory._extract",
    "agentkit.memory._extract_io",
    "agentkit.memory._extract_validate",
    "agentkit.memory._git_commit",
    "agentkit.memory._lint",
    "agentkit.memory._move",
    "agentkit.memory._ops",
    "agentkit.memory._pool_server",
    "agentkit.memory._pool_sync",
    "agentkit.memory._publish",
    "agentkit.memory._publish_gates",
    "agentkit.memory._source",
    "agentkit.memory._spawn",
    "agentkit.memory._stats",
    "agentkit.memory._sync_git",
    "agentkit.memory._sync_merge",
    "agentkit.memory._write",
    "agentkit.memory._write_lint",
    "http.client",
    "logging",
    "sqlite3",
    "subprocess",
    "urllib.request",
)


def _run_probe(code: str, *, home: Path, stdin: str | None = None) -> list[str]:
    env = {
        **os.environ,
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
        "PYTHONPATH": str(SRC),
    }
    env.pop("AGENT_LAUNCH_HOOK", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def _make_host_and_item(
    tmp_path: Path, *, synced_url: str | None = None
) -> tuple[Path, Path, str]:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    item_id, _ = append_item(
        synced,
        Pool.SYNCED,
        host_tag="aa",
        keywords="lazy, imports, fast-path",
        summary="Lazy memory CLI import regression fixture",
        sources=("repo:README.md#L1-L1#sha:000000000000",),
        body="Regression fixture body for memory read fast path.",
        state_dir=state,
        auto_commit=False,
    )
    url_line = f'synced_url = "{synced_url}"\n' if synced_url else ""
    host = tmp_path / "host.toml"
    host.write_text(
        f"""\
[host]
id = "test-host"
tag = "aa"

[paths]
synced = "{synced}"
local = "{local}"
state_dir = "{state}"
{url_line}
[profiles.default]
runner = "claude"
model = "claude-haiku-5-5"
effort = "medium"

[extractor]
profile = "default"
nudge_on_stop = true
""",
        encoding="utf-8",
    )
    return host, state, item_id


def test_memory_public_exports_dir_from_import_and_cached_identity(
    tmp_path: Path,
) -> None:
    expected = set(agentkit.memory.__all__)
    assert expected <= set(dir(agentkit.memory))
    assert "DEFAULT_TRANSCRIPT_ROOTS" not in agentkit.memory.__all__
    assert "DEFAULT_TRANSCRIPT_ROOTS" in dir(agentkit.memory)

    missing = "nonexistent_memory_symbol_for_test"
    with pytest.raises(AttributeError):
        getattr(agentkit.memory, missing)

    probe = """
import json
import agentkit.memory as pkg

all_names = list(pkg.__all__)
dir_names = set(dir(pkg))
assert set(all_names) <= dir_names
assert "DEFAULT_TRANSCRIPT_ROOTS" not in all_names
assert "DEFAULT_TRANSCRIPT_ROOTS" in dir_names

ns = {}
for name in (*all_names, "DEFAULT_TRANSCRIPT_ROOTS"):
    exec(f"from agentkit.memory import {name}", ns)
    first = getattr(pkg, name)
    second = getattr(pkg, name)
    assert ns[name] is first
    assert first is second
    assert name in pkg.__dict__
print(json.dumps(all_names))
"""
    resolved = _run_probe(probe, home=tmp_path)
    assert resolved == list(agentkit.memory.__all__)


def test_session_context_get_type_hints_resolves_session_target() -> None:
    from agentkit.memory._session import ReadResult

    hints = typing.get_type_hints(SessionContext)
    assert set(hints) == {"injected", "target", "read", "delivered"}
    assert hints["target"] is not None

    read_hints = typing.get_type_hints(ReadResult)
    assert "conflicts" in read_hints


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_memory_lazy_exports_reject_unknown_attribute_statically(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "bad_memory_attr.py"
    bad.write_text(
        "import agentkit.memory\nx = agentkit.memory.no_such_symbol\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            "pyrefly",
            "check",
            "--preset",
            "default",
            "--python-interpreter-path",
            sys.executable,
            "--search-path",
            str(SRC),
            str(bad),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "missing-attribute" in proc.stdout + proc.stderr


def test_memory_help_skips_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    probe = """
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        rc = main(["memory", "--help"])
    except SystemExit as exc:
        rc = exc.code
assert rc == 0
assert "usage: agentkit memory" in buf.getvalue()
print(json.dumps(sorted(sys.modules)))
"""
    loaded = set(_run_probe(probe, home=home))
    forbidden = (
        *_FORBIDDEN_FAST_MODULES,
        "agentkit.memory._cli_ops",
        "agentkit.memory._config",
        "agentkit.memory._hooks",
        "agentkit.memory._session",
        "agentkit.memory._store",
        "agentkit.memory._types",
    )
    unexpected = sorted(mod for mod in forbidden if mod in loaded)
    assert not unexpected, unexpected


def test_memory_hook_prompt_submit_and_noop_skip_heavy_imports(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    host, state, item_id = _make_host_and_item(tmp_path)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text('{"type":"user","message":"hello"}\n', encoding="utf-8")

    from agentkit.memory._session_state import _locked_session
    from agentkit.memory._store import load_item, pool_items_dir

    item = load_item(
        pool_items_dir(tmp_path / "synced", Pool.SYNCED) / f"{item_id}.md",
        pool=Pool.SYNCED,
    )
    with _locked_session(state, "sid-prompt-read") as st:
        st.read[item_id] = {"sha256": item.revision.sha256, "read_seq": 1}
        st.read_seq = 1

    noop_ev = json.dumps({"event": "PreToolUse", "session_id": "sid-noop"})
    prompt_ev = json.dumps(
        {
            "event": "PromptSubmit",
            "session_id": "sid-prompt",
            "launch": "interactive-cli",
            "transcript_path": str(transcript),
            "prompt": "hello",
        }
    )
    prompt_read_ev = json.dumps(
        {
            "event": "PromptSubmit",
            "session_id": "sid-prompt-read",
            "launch": "interactive-cli",
            "transcript_path": str(transcript),
            "prompt": "hello",
        }
    )
    prompt_t3_ev = json.dumps(
        {
            "event": "PromptSubmit",
            "session_id": "sid-prompt-t3",
            "launch": "t3-thread",
            "t3_thread_id": "thr-lazy-1",
            "prompt": "hello",
        }
    )

    prompt_forbidden = (
        "agentkit.agent._sub_scope",
        "agentkit.memory._conflicts",
        "agentkit.memory._delivery",
        "agentkit.memory._delivery_state",
        "agentkit.memory._replay",
        "agentkit.memory._routing",
        "agentkit.memory._selector_format",
        "agentkit.memory._selector_snapshot",
        "hmac",
        "secrets",
    )

    for label, payload, extra_forbidden in (
        (
            "noop",
            noop_ev,
            (
                "agentkit.agent._sub_restore",
                *prompt_forbidden,
                "agentkit.memory._bookmarks",
                "agentkit.memory._session_lifecycle",
                "agentkit.memory._store",
            ),
        ),
        ("prompt", prompt_ev, prompt_forbidden),
        ("prompt_read", prompt_read_ev, prompt_forbidden),
        ("prompt_t3", prompt_t3_ev, prompt_forbidden),
    ):
        probe = f"""
import io, json, sys
from agentkit.cli import main

sys.stdin = io.StringIO(sys.stdin.read())
rc = main(["memory", "hook", "agentkit", "--host", {str(host)!r}, "--no-spawn"])
assert rc == 0
print(json.dumps(sorted(sys.modules)))
"""
        loaded = set(_run_probe(probe, home=home, stdin=payload))
        unexpected = sorted(
            mod for mod in (*_FORBIDDEN_FAST_MODULES, *extra_forbidden) if mod in loaded
        )
        assert not unexpected, f"{label}: {unexpected}"

    assert list((state / "bookmarks").glob("*.json")), "expected PromptSubmit bookmark"


def test_pool_items_dir_hoisted_per_active_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._selector_snapshot as snap_mod
    import agentkit.memory._session_lifecycle as lc_mod
    from agentkit.memory import StoreLayout
    from agentkit.memory._session_state import _locked_session
    from agentkit.memory._store import load_item, pool_items_dir

    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    synced_ids: list[str] = []
    for i in range(4):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            host_tag="aa",
            keywords=f"k{i}",
            summary=f"Synced item {i}",
            sources=("repo:README.md#L1-L1#sha:000000000000",),
            body=f"Body {i}",
            state_dir=state,
            auto_commit=False,
        )
        synced_ids.append(iid)

    idir = pool_items_dir(synced, Pool.SYNCED)
    with _locked_session(state, "sid-hoist") as st:
        for idx, iid in enumerate(synced_ids, start=1):
            it = load_item(idir / f"{iid}.md", pool=Pool.SYNCED)
            st.read[iid] = {"sha256": it.revision.sha256, "read_seq": idx}
        st.read_seq = len(synced_ids)

    lc_calls: list[Pool] = []

    def _lc_spy(root: Path, pool: Pool) -> Path:
        lc_calls.append(pool)
        return pool_items_dir(root, pool)

    monkeypatch.setattr(lc_mod, "pool_items_dir", _lc_spy)

    empty_freshness = lc_mod.check_read_freshness(
        synced, local, session="sid-empty", state_dir=state
    )
    assert not empty_freshness.has_changes
    assert lc_calls == []

    freshness = lc_mod.check_read_freshness(
        synced, local, session="sid-hoist", state_dir=state
    )
    assert not freshness.has_changes
    assert lc_calls == [Pool.SYNCED]

    snap_calls: list[Pool] = []

    def _snap_spy(root: Path, pool: Pool) -> Path:
        snap_calls.append(pool)
        return pool_items_dir(root, pool)

    monkeypatch.setattr(snap_mod, "pool_items_dir", _snap_spy)

    snap = snap_mod.load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    assert set(snap.items) == set(synced_ids)
    assert snap_calls == [Pool.SYNCED]


def test_memory_list_skips_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    host, _, item_id = _make_host_and_item(tmp_path)
    synced = tmp_path / "synced"
    for label, cli_args in (
        ("host", ["memory", "list", "--host", str(host)]),
        ("synced", ["memory", "list", "--synced", str(synced)]),
    ):
        probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main({cli_args!r})
assert rc == 0
assert {item_id!r} in buf.getvalue()
print(json.dumps(sorted(sys.modules)))
"""
        loaded = set(_run_probe(probe, home=home))
        extra_forbidden = (
            "agentkit.agent._sub_restore",
            "agentkit.agent._sub_scope",
            "agentkit.memory._selector_parse",
        )
        unexpected = sorted(
            mod for mod in (*_FORBIDDEN_FAST_MODULES, *extra_forbidden) if mod in loaded
        )
        assert not unexpected, f"{label}: {unexpected}"


def test_memory_read_skips_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    host, _, item_id = _make_host_and_item(tmp_path, synced_url="http://127.0.0.1:8766")
    synced = tmp_path / "synced"
    for label, cli_args in (
        (
            "host",
            ["memory", "read", item_id, "--host", str(host), "--no-log", "--json"],
        ),
        (
            "synced",
            ["memory", "read", item_id, "--synced", str(synced), "--no-log", "--json"],
        ),
    ):
        probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main({cli_args!r})
assert rc == 0
payload = json.loads(buf.getvalue())
assert payload["id"] == {item_id!r}
assert "Regression fixture body" in payload["body"]
print(json.dumps(sorted(sys.modules)))
"""
        loaded = set(_run_probe(probe, home=home))
        extra_forbidden = (
            "agentkit.agent._sub_restore",
            "agentkit.agent._sub_scope",
        )
        unexpected = sorted(
            mod for mod in (*_FORBIDDEN_FAST_MODULES, *extra_forbidden) if mod in loaded
        )
        assert not unexpected, f"{label}: {unexpected}"


def test_memory_stats_lint_and_idle_drain_skip_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    _, state, _ = _make_host_and_item(tmp_path)
    synced = tmp_path / "synced"
    empty_state = tmp_path / "empty_state"

    common_forbidden = (
        "agentkit._store_access._client",
        "agentkit._store_access._sessions",
        "agentkit._store_access._transcript",
        "agentkit.agent._view",
        "agentkit.agent._view_logical",
        "agentkit.memory._compactor",
        "agentkit.memory._compactor_context",
        "agentkit.memory._compactor_plan",
        "agentkit.memory._compactor_wake",
        "http.client",
        "sqlite3",
    )
    cases = (
        (
            "stats",
            ["memory", "stats", "--synced", str(synced), "--state-dir", str(state)],
            common_forbidden,
        ),
        (
            "lint",
            ["memory", "lint", "--synced", str(synced), "--state-dir", str(state)],
            common_forbidden,
        ),
        (
            "drain-idle",
            ["memory", "drain", "--all", "--state-dir", str(empty_state)],
            (
                *common_forbidden,
                "agentkit.memory._extract",
                "agentkit.memory._extract_io",
                "agentkit.memory._pool_sync",
                "agentkit.memory._sync_git",
            ),
        ),
    )
    for label, cli_args, forbidden in cases:
        probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main({cli_args!r})
assert rc == 0
print(json.dumps(sorted(sys.modules)))
"""
        loaded = set(_run_probe(probe, home=home))
        unexpected = sorted(mod for mod in forbidden if mod in loaded)
        assert not unexpected, f"{label}: {unexpected}"


def test_memory_configured_host_idle_drain_skips_heavy_imports(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    host, _, _ = _make_host_and_item(tmp_path)
    host.write_text(
        host.read_text(encoding="utf-8") + "\n[compactor]\nenabled = false\n",
        encoding="utf-8",
    )
    git_cfg = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    for pool_dir in (tmp_path / "synced", tmp_path / "local"):
        if not (pool_dir / ".git").exists():
            subprocess.run(["git", "init", "-q"], cwd=pool_dir, check=True)
        subprocess.run(["git", "add", "v3"], cwd=pool_dir, check=True)
        subprocess.run(
            ["git", *git_cfg, "commit", "-qm", "init"], cwd=pool_dir, check=True
        )

    probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main(["memory", "drain", "--all", "--host", {str(host)!r}, "--json"])
assert rc == 0
payload = json.loads(buf.getvalue())
assert "warnings" not in payload, payload
print(json.dumps(sorted(sys.modules)))
"""
    loaded = set(_run_probe(probe, home=home))
    forbidden = (
        "agentkit._store_access._client",
        "agentkit._store_access._sessions",
        "agentkit._store_access._transcript",
        "agentkit.agent._view",
        "agentkit.agent._view_logical",
        "agentkit.memory._compactor",
        "agentkit.memory._compactor_context",
        "agentkit.memory._compactor_plan",
        "agentkit.memory._compactor_wake",
        "agentkit.memory._conflicts",
        "agentkit.memory._extract",
        "agentkit.memory._extract_io",
        "agentkit.memory._extract_validate",
        "agentkit.memory._lint",
        "agentkit.memory._ops",
        "agentkit.memory._pool_sync",
        "agentkit.memory._publish",
        "agentkit.memory._publish_gates",
        "agentkit.memory._routing",
        "agentkit.memory._runners",
        "agentkit.memory._selector_format",
        "agentkit.memory._session",
        "agentkit.memory._source",
        "agentkit.memory._sync_git",
        "agentkit.memory._transcript_window",
        "agentkit.memory._write_lint",
        "http.client",
        "sqlite3",
    )
    unexpected = sorted(mod for mod in forbidden if mod in loaded)
    assert not unexpected, unexpected
