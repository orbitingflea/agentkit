"""Tests for shared-pool copy safety, URL resolution, and read-only enforcement."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    OrganizerResult,
    Pool,
    ValidationError,
    append_item,
    commit_v3_snapshot,
    extract_session,
    init_v3_pool,
    list_catalog,
    run_compactor,
    sync_synced_pool,
)
from agentkit.memory._bookmarks import iter_bookmarks
from agentkit.memory._cli import main as cli_main
from agentkit.memory._cli_ops import _resolve_store_args
from agentkit.memory._journal import committed_tx_path
from agentkit.memory._pool_sync import sync_shared_pool
from agentkit.store import issue_token, serve, write_client_config
from tests.memory.test_shared_pool import _SHARED, Machines, _session, _start


@pytest.fixture
def pool_machines(tmp_path: Path) -> Iterator[Machines]:
    tokens = tmp_path / "tokens.json"
    token = issue_token(tokens, "remote")
    store = serve(data_dir=tmp_path / "data", tokens_path=tokens, port=0)
    store_url = f"http://127.0.0.1:{store.server_address[1]}"
    write_client_config(tmp_path / "_store.json", store_url, token)
    made = Machines(tmp_path, token, store_url)
    _start(store, made.threads)
    init_v3_pool(tmp_path / "host" / "shared", Pool.SYNCED)
    init_v3_pool(tmp_path / "host" / "local", Pool.LOCAL)
    init_v3_pool(tmp_path / "remote" / "local", Pool.LOCAL)
    made.start()
    assert made.sync() == []
    try:
        yield made
    finally:
        made.stop()
        store.shutdown()
        store.server_close()
        for thread in made.threads:
            thread.join()


def _run_git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_copy_sync_fails_on_symlink_without_leaving_unapplicable_journal(
    pool_machines: Machines,
) -> None:
    host, remote = pool_machines.paths("host"), pool_machines.paths("remote")
    assert host.layout.synced is not None and remote.layout.synced is not None
    first_id, _ = append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        host_tag="a1",
        keywords="fact",
        summary=_SHARED,
        sources=["repo:facts.md#L1#sha:0123456789ab"],
        body=_SHARED,
        auto_commit=False,
    )
    assert pool_machines.sync() == []

    outside = pool_machines.root / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    symlink_card = remote.layout.synced / "v3" / "items" / f"{first_id}.md"
    symlink_card.unlink()
    symlink_card.symlink_to(outside)

    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        host_tag="a1",
        keywords="fact",
        summary="Second fact.",
        sources=["repo:facts.md#L2#sha:0123456789ab"],
        body="Second fact.",
        auto_commit=False,
    )
    (warning,) = pool_machines.sync()
    assert "symlink" in warning
    assert not committed_tx_path(remote.state_dir, Pool.SYNCED).exists()

    symlink_card.unlink()
    assert pool_machines.sync() == []
    assert len(list_catalog(remote.layout, state_dir=remote.state_dir).entries) == 2


def test_copy_without_synced_url_refuses_extract_and_warns_on_sync(
    pool_machines: Machines,
) -> None:
    cfg = pool_machines.config("remote")
    no_url_paths = replace(cfg.paths, synced_url=None)
    no_url_cfg = replace(cfg, paths=no_url_paths)

    (warning,) = sync_shared_pool(no_url_paths, no_url_paths.state_dir).warnings
    assert "without paths.synced_url" in warning

    sid = _session(42)
    transcript = (
        pool_machines.root / "remote" / ".claude" / "projects" / "p" / f"{sid}.jsonl"
    )
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": _SHARED}})
        + "\n",
        encoding="utf-8",
    )

    def _run(_req: Any) -> OrganizerResult:
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "fact",
                        "summary": _SHARED,
                        "body": _SHARED,
                        "evidence": [
                            {"line_start": 1, "line_end": 1, "quote": _SHARED}
                        ],
                        "revises": [],
                    }
                ]
            )
        )

    out = extract_session(
        no_url_paths.layout.synced,
        no_url_paths.layout.local,
        targets=[FileSessionTarget.from_input(transcript)],
        config=no_url_cfg,
        state_dir=no_url_paths.state_dir,
        runner_override={"fake": _run},
        auto_commit=False,
    )
    assert out.status == "runner_failed" and out.error_kind == "store_error"
    assert "without paths.synced_url" in out.error_message
    assert pool_machines.waiting() == []
    ((_, _, bm),) = iter_bookmarks(no_url_paths.state_dir)
    assert (
        bm.cursor.to_dict().get("byte_offset", 0) == 0 and bm.extracted_summaries == []
    )


def test_cli_init_preserves_synced_url_when_synced_flag_matches_config(
    pool_machines: Machines,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = pool_machines.root / "cli_init"
    folder.mkdir()
    shared_dir, shared2, other = folder / "shared", folder / "shared2", folder / "other"
    config = folder / "host.toml"
    config.write_text(
        f'[host]\nid = "c"\ntag = "c4"\n[paths]\nsynced = "{shared_dir}"\n'
        f'synced_url = "{pool_machines.pool_url}"\nlocal = "{folder}/local"\n'
        f'state_dir = "{folder}/state"\n',
        encoding="utf-8",
    )
    assert cli_main(["init", "--host", str(config), "--synced", str(shared_dir)]) == 0
    assert (shared_dir / ".read-only-copy").is_file()

    config2 = folder / "host2.toml"
    config2.write_text(
        f'[host]\nid = "c2"\ntag = "c5"\n[paths]\nsynced = "{shared2}"\n'
        f'synced_url = "{pool_machines.pool_url}"\nstate_dir = "{folder}/state2"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "agentkit.memory._cli_ops.default_host_config_path", lambda: config2
    )
    resolved = _resolve_store_args(
        argparse.Namespace(
            host=None, synced=shared2, local=None, state_dir=folder / "custom-st"
        )
    )
    assert resolved.synced_url == pool_machines.pool_url
    assert cli_main(["init", "--synced", str(shared2)]) == 0
    assert (shared2 / ".read-only-copy").is_file()

    assert cli_main(["init", "--host", str(config), "--synced", str(other)]) == 0
    assert (other / "v3" / "store.toml").is_file() and not (
        other / ".read-only-copy"
    ).exists()

    monkeypatch.setattr(
        "agentkit.memory._cli_ops.default_host_config_path",
        lambda: folder / "none.toml",
    )
    capsys.readouterr()
    assert cli_main(["init", "--synced", str(shared_dir)]) != 0
    assert "read-only copy" in capsys.readouterr().err


def test_git_sync_commit_init_and_compactor_refuse_read_only_copy(
    pool_machines: Machines,
) -> None:
    remote = pool_machines.paths("remote")
    assert remote.layout.synced is not None
    copy_root = remote.layout.synced
    bare = pool_machines.root / "upstream.git"
    _run_git(pool_machines.root, "init", "--bare", str(bare))
    _run_git(copy_root, "init")
    _run_git(copy_root, "config", "user.name", "test")
    _run_git(copy_root, "config", "user.email", "test@example.com")
    _run_git(copy_root, "add", "v3")
    _run_git(copy_root, "commit", "-m", "initial")
    branch = _run_git(copy_root, "rev-parse", "--abbrev-ref", "HEAD")
    _run_git(copy_root, "remote", "add", "origin", str(bare))
    _run_git(copy_root, "push", "-u", "origin", branch)
    head_before = _run_git(copy_root, "rev-parse", "HEAD")

    with pytest.raises(ValidationError, match="read-only copy"):
        sync_synced_pool(copy_root, state_dir=remote.state_dir, auto_push=True)
    with pytest.raises(ValidationError, match="read-only copy"):
        commit_v3_snapshot(copy_root, Pool.SYNCED, state_dir=remote.state_dir)
    with pytest.raises(ValidationError, match="read-only copy"):
        init_v3_pool(copy_root, Pool.SYNCED)
    with pytest.raises(ValidationError, match="read-only copy"):
        run_compactor(
            copy_root,
            None,
            pool=Pool.SYNCED,
            config=pool_machines.config("remote"),
            state_dir=remote.state_dir,
            auto_push=True,
        )
    assert _run_git(copy_root, "rev-parse", "HEAD") == head_before
