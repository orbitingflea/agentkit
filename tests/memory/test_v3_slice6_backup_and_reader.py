"""Tests for Slice 6 legacy v2 reader and source anchoring."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agentkit.memory import Pool
from agentkit.memory._source import parse_source_ref
from tools.rebuild_v3.v2_reader import (
    anchor_legacy_source,
    extract_legacy_id_refs,
    load_all_v2_items,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_v2_repo(repo: Path) -> None:
    subprocess.run(
        ["git", "init", "-q", str(repo)], stdin=subprocess.DEVNULL, check=True
    )
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester@localhost")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v2 seed")


def _write_v2_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "alpha, beta",
    summary: str = "Legacy summary line",
    sources: list[str] | None = None,
    body: str = "Legacy item body with durable facts.",
) -> Path:
    items_dir = pool_root / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    srcs = sources or ["session:2026-11-27#1"]
    src_lines = "\n".join(f'  - "{s}"' for s in srcs)
    path = items_dir / f"{item_id}.md"
    path.write_text(
        f'---\nid: {item_id}\nkeywords: "{keywords}"\nsummary: "{summary}"\n'
        f"sources:\n{src_lines}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return path


def test_load_v2_items_and_git_recorded_dates(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    _write_v2_item(
        synced, "s-010", body="Second numerically; references s-002 and l-001."
    )
    _write_v2_item(synced, "s-002", body="First numerically.")
    _write_v2_item(local, "l-001", body="Local host preference.")
    _init_v2_repo(synced)

    items = load_all_v2_items(synced, local)
    assert [i.id for i in items] == ["s-002", "s-010", "l-001"]
    assert items[0].git_recorded_at is not None
    assert items[0].git_recorded_at.endswith("Z")
    assert items[2].git_recorded_at is None

    s_refs, l_refs = extract_legacy_id_refs(items[1].body)
    assert s_refs == {"s-002"}
    assert l_refs == {"l-001"}


def test_anchor_legacy_source_variants(tmp_path: Path) -> None:
    tr_root = tmp_path / "transcripts"
    tr_root.mkdir()
    tr_file = tr_root / "sess-abc123.jsonl"
    tr_file.write_text(
        '{"ts":"2026-11-18T10:00:00Z","text":"Always isolate SQLite tmp paths"}\n'
        '{"ts":"2026-11-18T10:01:00Z","text":"Confirmed in pytest xdist run"}\n',
        encoding="utf-8",
    )
    anchored_sess, verified_date, is_anc = anchor_legacy_source(
        "session:sess-abc123#L1-L2",
        pool=Pool.SYNCED,
        transcript_roots=(tr_root,),
    )
    assert is_anc is True
    assert verified_date == "2026-11-18"
    parsed_s = parse_source_ref(anchored_sess)
    assert parsed_s.kind == "session"
    assert not parsed_s.is_legacy

    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    (repo_root / "docs" / "guide.md").write_text(
        "line1\nline2\nline3\n", encoding="utf-8"
    )
    anchored_repo, repo_date, is_repo_anc = anchor_legacy_source(
        "docs/guide.md#L1-L2",
        pool=Pool.SYNCED,
        repo_root=repo_root,
    )
    assert is_repo_anc is True
    assert repo_date is None
    assert anchored_repo.startswith("repo:docs/guide.md#L1-L2#sha:")

    unres, unres_date, is_unres = anchor_legacy_source(
        "session:2026-11-27#1",
        pool=Pool.SYNCED,
        transcript_roots=(tr_root,),
    )
    assert is_unres is False
    assert unres_date is None
    assert unres == "legacy:session:2026-11-27#1"

    home_src, _, is_home = anchor_legacy_source(
        "/home/alice/private/notes.md",
        pool=Pool.SYNCED,
    )
    assert is_home is False
    assert "/home/" not in home_src
    assert home_src.startswith("legacy:redacted-local-source#sha:")

    local_home, _, _ = anchor_legacy_source(
        "/home/alice/private/notes.md",
        pool=Pool.LOCAL,
    )
    assert local_home == "legacy:/home/alice/private/notes.md"

    (repo_root / "my notes.md").write_text("line one\nline two\n", encoding="utf-8")
    for bad_repo_ref in ("my notes.md", "my notes.md#L1"):
        wrapped_bad, bad_date, bad_anc = anchor_legacy_source(
            bad_repo_ref,
            pool=Pool.SYNCED,
            repo_root=repo_root,
        )
        assert bad_anc is False
        assert bad_date is None
        assert wrapped_bad == f"legacy:{bad_repo_ref}"
        assert parse_source_ref(wrapped_bad).is_legacy
