from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import file_locator as _locator
from fake_t3 import serve_t3
from fakes import write_text as _write

from agentkit._source_hash import file_header_hash8, parse_source_locator
from agentkit.agent import (
    FileSessionTarget,
    iter_native_transcripts,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._session_stream_file import (
    find_transcript_candidates,
    iter_transcript_paths,
)
from agentkit.memory import DEFAULT_TRANSCRIPT_ROOTS, resolve_source
from agentkit.memory._config import default_transcript_roots

UID = "aaaa1111-1111-4111-8111-111111111111"
UID_SUB = "bbbb2222-2222-4222-8222-222222222222"


def test_default_transcript_roots_cover_cli_and_container_providers() -> None:
    expected = {
        "~/.claude/projects",
        "~/.codex/sessions",
        "~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
        "~/.agent-containers/*/claude/projects",
        "~/.agent-containers/*/codex/sessions",
        "~/.agent-containers/*/gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
    }
    assert expected <= set(DEFAULT_TRANSCRIPT_ROOTS)


@pytest.mark.parametrize("bracket_tag", ["plain", "x[0]"])
def test_default_roots_resolve_containers_and_antigravity_without_chunk_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bracket_tag: str
) -> None:
    home = tmp_path / f"home-{bracket_tag}"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    claude_main = _write(
        home
        / ".agent-containers"
        / "c-claude"
        / "claude"
        / "projects"
        / "proj-a"
        / f"{UID}.jsonl",
        '{"type":"user","message":{"role":"user","content":"claude-hdr"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"claude-rule"}}\n',
    )
    claude_sub = _write(
        home
        / ".agent-containers"
        / "c-claude"
        / "claude"
        / "projects"
        / "proj-a"
        / UID
        / "subagents"
        / "agent-s1.jsonl",
        '{"type":"user","message":{"role":"user","content":"sub-hdr"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"sub-rule"}}\n',
    )
    codex_file = _write(
        home
        / ".agent-containers"
        / "c-codex"
        / "codex"
        / "sessions"
        / "2026"
        / "12"
        / "20"
        / f"rollout-2026-12-20-{UID_SUB}.jsonl",
        '{"type":"response_item","payload":{"type":"message","role":"user","content":"codex-hdr"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"codex-rule"}}\n',
    )

    agy_header = '{"type":"USER_INPUT","content":"' + ("A" * 4096) + '"}\n'
    agy_full_text = agy_header + '{"type":"PLANNER_RESPONSE","content":"full-rule"}\n'
    agy_logs = (
        home
        / ".agent-containers"
        / "c-agy"
        / "gemini"
        / "antigravity-cli"
        / "brain"
        / UID
        / ".system_generated"
        / "logs"
    )
    agy_full = _write(agy_logs / "transcript_full.jsonl", agy_full_text)
    _write(
        agy_logs / "chunks" / "transcript_full" / "00000000.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"chunk-diverged"}\n',
    )
    _write(
        agy_logs / "transcript.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"compact-diverged"}\n',
    )
    _write(
        home / ".agent-containers" / "c-claude" / "claude" / "debug" / "noise.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"debug-noise"}\n',
    )

    cli_agy_text = (
        '{"type":"USER_INPUT","content":"cli-hdr"}\n'
        '{"type":"PLANNER_RESPONSE","content":"cli-agy-rule"}\n'
    )
    cli_agy = _write(
        home
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / UID_SUB
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
        cli_agy_text,
    )

    roots = default_transcript_roots()
    for path, sid in (
        (claude_main, UID),
        (claude_sub, UID),
        (codex_file, UID_SUB),
        (agy_full, UID),
        (cli_agy, UID_SUB),
    ):
        batch = FileSessionTarget.from_input(path).read()
        assert batch is not None
        excerpt = batch.source_excerpt(2, 2)
        assert excerpt is not None
        loc = batch.source_locator(2, 2, excerpt, session_id=sid)
        res = resolve_source(loc, transcript_roots=roots)
        assert res.verified is True
        assert res.resolved_path == str(path)
        assert res.excerpt == excerpt

    file_loc = _locator(agy_full_text, 2, session_id=None)
    res_file = resolve_source(file_loc, transcript_roots=roots)
    assert res_file.verified is True
    assert res_file.resolved_path == str(agy_full)


def test_wildcard_rejects_intermediate_symlinks_while_explicit_symlink_root_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = _write(
        tmp_path / "outside" / "claude" / "projects" / "p" / f"{UID}.jsonl",
        '{"role":"user","content":"outside-hdr"}\n'
        '{"role":"assistant","content":"outside-secret"}\n',
    )
    containers = tmp_path / ".agent-containers"
    containers.mkdir()
    (containers / "evil-link").symlink_to(tmp_path / "outside")
    monkeypatch.setenv("HOME", str(tmp_path))

    outside_loc = _locator(outside.read_text(encoding="utf-8"), 2, session_id=UID)
    res_blocked = resolve_source(
        outside_loc, transcript_roots=default_transcript_roots()
    )
    assert res_blocked.verified is False
    assert res_blocked.reason == "source_not_found"

    explicit_dir = tmp_path / "real-root"
    explicit_file = _write(
        explicit_dir / f"{UID_SUB}.jsonl",
        '{"role":"user","content":"sym-root-hdr"}\n'
        '{"role":"assistant","content":"sym-root-rule"}\n',
    )
    sym_root = tmp_path / "linked-root"
    sym_root.symlink_to(explicit_dir)

    explicit_loc = _locator(
        explicit_file.read_text(encoding="utf-8"), 2, session_id=UID_SUB
    )
    res_explicit = resolve_source(explicit_loc, transcript_roots=(sym_root,))
    assert res_explicit.verified is True
    assert res_explicit.excerpt == '{"role":"assistant","content":"sym-root-rule"}'

    orig_stat = os.stat

    def _deny_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path) == str(tmp_path / "denied-root"):
            raise PermissionError("denied")
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr("agentkit.agent._session_stream_file.os.stat", _deny_stat)
    res_with_denied = resolve_source(
        explicit_loc, transcript_roots=(tmp_path / "denied-root", sym_root)
    )
    assert res_with_denied.verified is True


def test_wildcard_root_follows_a_link_that_it_names(tmp_path: Path) -> None:
    text = '{"role":"user","content":"hdr"}\n{"role":"assistant","content":"rule"}\n'
    transcript = _write(tmp_path / "disk" / UID / "transcript_full.jsonl", text)
    (tmp_path / "brain").symlink_to(tmp_path / "disk")
    root = tmp_path / "brain" / "*" / transcript.name
    assert list(iter_transcript_paths([root])) == [
        tmp_path / "brain" / UID / transcript.name
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_scan_continues_past_a_folder_without_access(tmp_path: Path) -> None:
    locked = _write(tmp_path / "a-locked" / "x.jsonl", "{}\n").parent
    found = _write(tmp_path / "b" / "x.jsonl", "{}\n")
    locked.chmod(0o400)
    try:
        assert found in list(iter_transcript_paths([tmp_path]))
        assert list(iter_transcript_paths([tmp_path / "*" / "x.jsonl"])) == [found]
        assert list(iter_transcript_paths([locked / "*"])) == []
    finally:
        locked.chmod(0o700)


def test_only_a_file_in_its_project_folder_is_a_claude_session(tmp_path: Path) -> None:
    projects = tmp_path / ".claude" / "projects"
    main = _write(projects / "p" / f"{UID}.jsonl", "{}\n")
    for folder in ("tool-results", "subagents"):
        _write(projects / "p" / UID / folder / f"{UID_SUB}.jsonl", "{}\n")
    _write(projects / f"{UID_SUB}.jsonl", "{}\n")
    assert list(iter_native_transcripts([projects])) == [("claude", UID, main)]


def test_a_linked_projects_folder_can_have_another_name(tmp_path: Path) -> None:
    history = tmp_path / "disk" / "claude" / "history"
    main = _write(history / "p" / f"{UID}.jsonl", "{}\n")
    nested = history / "p" / UID / "tool-results" / f"{UID_SUB}.jsonl"
    _write(nested, "{}\n")
    assert list(iter_native_transcripts([main])) == [("claude", UID, main)]
    assert list(iter_native_transcripts([nested])) == []


def test_linked_claude_projects_under_unrelated_projects_or_uuid_volume(
    tmp_path: Path,
) -> None:
    under_projects = tmp_path / "data" / "projects" / "claude" / "history"
    main_under_projects = _write(under_projects / "p" / f"{UID}.jsonl", "{}\n")
    nested_under_projects = _write(
        under_projects / "p" / UID / "subagents" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([main_under_projects])) == [
        ("claude", UID, main_under_projects)
    ]
    assert list(iter_native_transcripts([nested_under_projects])) == []

    vol_uuid = "cccc3333-3333-4333-8333-333333333333"
    under_uuid = tmp_path / "media" / "user" / vol_uuid / "claude" / "history"
    main_under_uuid = _write(under_uuid / "p" / f"{UID}.jsonl", "{}\n")
    nested_under_uuid = _write(
        under_uuid / "p" / UID / "tool-results" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([main_under_uuid])) == [
        ("claude", UID, main_under_uuid)
    ]
    assert list(iter_native_transcripts([nested_under_uuid])) == []

    nested_projects = tmp_path / "claude" / vol_uuid / "projects"
    main_nested_projects = _write(nested_projects / "p" / f"{UID}.jsonl", "{}\n")
    stray_nested_projects = _write(nested_projects / f"{UID_SUB}.jsonl", "{}\n")
    deep_nested_projects = _write(
        nested_projects / "p" / "notes" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([nested_projects])) == [
        ("claude", UID, main_nested_projects)
    ]
    assert (
        list(iter_native_transcripts([stray_nested_projects, deep_nested_projects]))
        == []
    )


def test_range_over_an_unfinished_item_with_more_pages_is_unfinalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = {
        "thread": {"threadId": "thr-long"},
        "items": [
            {
                "position": position,
                "itemId": f"i-{position}",
                "kind": "assistant",
                "text": f"Part {position}.",
                "status": "completed",
                "finalized": position == 0,
            }
            for position in range(2)
        ],
        "hasMore": True,
    }
    serve_t3(
        monkeypatch,
        lambda _cmd: ProcOutcome(0, json.dumps(page).encode(), b"", False, False),
    )
    resolved = resolve_session_source_excerpt(
        parse_source_locator("t3:thr-long#pos:0-5#sha:000000000000")
    )
    assert resolved.found is False
    assert resolved.reason == "source_unfinalized"


def test_find_transcript_candidates_defers_realpath_and_dedups_overlapping_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_root = tmp_path / "real"
    for idx in range(5):
        _write(
            real_root / f"noise-{idx}.jsonl",
            f'{{"role":"user","content":"noise-{idx}"}}\n'
            f'{{"role":"assistant","content":"other-{idx}"}}\n',
        )
    target_text = (
        '{"role":"user","content":"target-hdr"}\n'
        '{"role":"assistant","content":"target-rule"}\n'
    )
    target = _write(real_root / "sub" / f"{UID}.jsonl", target_text)
    target_hash = file_header_hash8(target)

    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root)
    roots = (linked_root, real_root, real_root / "sub")

    realpath_calls: list[Path] = []
    orig_realpath = os.path.realpath

    def _track_realpath(path: Any, *args: Any, **kwargs: Any) -> str:
        realpath_calls.append(Path(os.fspath(path)))
        return orig_realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", _track_realpath)
    candidates = find_transcript_candidates(roots, target_hash)
    assert candidates == [linked_root / "sub" / f"{UID}.jsonl"]
    assert all(path.name == f"{UID}.jsonl" for path in realpath_calls)
    assert len(realpath_calls) == 3

    loc = _locator(target_text, 2, session_id=UID)
    resolved = resolve_session_source_excerpt(
        parse_source_locator(loc), transcript_roots=roots
    )
    assert resolved.found is True
    assert resolved.resolved_path == str(linked_root / "sub" / f"{UID}.jsonl")
    assert resolved.excerpt == '{"role":"assistant","content":"target-rule"}'


def test_find_transcript_candidates_keeps_hardlinks_skips_file_symlinks_and_flags_ambiguous(
    tmp_path: Path,
) -> None:
    hard_root = tmp_path / "hard"
    text = (
        '{"role":"user","content":"hard-hdr"}\n'
        '{"role":"assistant","content":"hard-rule"}\n'
    )
    primary = _write(hard_root / "a" / f"{UID}.jsonl", text)
    mirror_dir = hard_root / "b"
    mirror_dir.mkdir(parents=True)
    hardlink = mirror_dir / f"{UID}-copy.jsonl"
    os.link(primary, hardlink)
    sym_dir = hard_root / "c"
    sym_dir.mkdir(parents=True)
    (sym_dir / f"{UID}-sym.jsonl").symlink_to(primary)

    h8 = file_header_hash8(primary)
    assert find_transcript_candidates((hard_root,), h8) == [primary, hardlink]
    loc = _locator(text, 2, session_id=UID)
    resolved = resolve_session_source_excerpt(
        parse_source_locator(loc), transcript_roots=(hard_root,)
    )
    assert resolved.found is True
    assert resolved.excerpt == '{"role":"assistant","content":"hard-rule"}'

    ambig_root = tmp_path / "ambig"
    pad_header = "H" * 4096 + "\n"
    first = _write(ambig_root / "one.jsonl", pad_header + "alpha-line\n")
    _write(ambig_root / "two.jsonl", pad_header + "beta-line\n")
    ambig_sym = tmp_path / "ambig-sym"
    ambig_sym.symlink_to(ambig_root)

    ambig_h8 = file_header_hash8(first)
    assert find_transcript_candidates((ambig_sym, ambig_root), ambig_h8) == [
        ambig_sym / "one.jsonl",
        ambig_sym / "two.jsonl",
    ]
    ambig_loc = _locator(pad_header + "alpha-line\n", 2, session_id=UID_SUB)
    ambig = resolve_session_source_excerpt(
        parse_source_locator(ambig_loc), transcript_roots=(ambig_sym, ambig_root)
    )
    assert ambig.found is False
    assert ambig.reason == "ambiguous_source"


def test_find_transcript_candidates_handles_unreadable_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_root = tmp_path / "real"
    text = (
        '{"role":"user","content":"alias-hdr"}\n'
        '{"role":"assistant","content":"alias-rule"}\n'
    )
    target = _write(real_root / f"{UID}.jsonl", text)
    unreadable = _write(real_root / "unreadable.jsonl", "unreadable\n")
    alias_root = tmp_path / "alias"
    alias_root.symlink_to(real_root)
    target_hash = file_header_hash8(target)

    orig_hash = file_header_hash8

    def _flaky_hash(path: Path) -> str:
        if path.name == unreadable.name or path == alias_root / target.name:
            raise PermissionError(path)
        return orig_hash(path)

    monkeypatch.setattr(
        "agentkit.agent._session_stream_file.file_header_hash8", _flaky_hash
    )
    assert find_transcript_candidates((alias_root, real_root), target_hash) == [target]


def test_wildcard_relative_leading_star_avoids_dot_prefix_and_near_path_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "b" / "sub" / "x.jsonl", "{}\n")
    _write(tmp_path / "a" / "sub" / "y.jsonl", "{}\n")
    _write(tmp_path / "top.jsonl", "{}\n")
    (tmp_path / "sym-dir").symlink_to(tmp_path / "a")
    (tmp_path / "sym-file.jsonl").symlink_to(tmp_path / "top.jsonl")
    monkeypatch.chdir(tmp_path)

    seen_lstat: list[str] = []
    orig_lstat = os.lstat

    def _record_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        seen_lstat.append(os.fspath(path))
        return orig_lstat(path, *args, **kwargs)

    monkeypatch.setattr("agentkit.agent._session_stream_file.os.lstat", _record_lstat)

    top_hits = list(iter_transcript_paths([Path("*")]))
    assert top_hits == [
        Path("a/sub/y.jsonl"),
        Path("b/sub/x.jsonl"),
        Path("top.jsonl"),
    ]
    assert all(isinstance(p, Path) for p in top_hits)
    assert list(iter_transcript_paths([Path("*/sub")])) == [
        Path("a/sub/y.jsonl"),
        Path("b/sub/x.jsonl"),
    ]
    assert seen_lstat and not any(
        p.startswith(f".{os.sep}") or p == "." for p in seen_lstat
    )

    # Near PATH_MAX: a leading "./" would push the relative path over the OS limit.
    path_max = os.pathconf(".", "PC_PATH_MAX") if hasattr(os, "pathconf") else 4096
    name_max = os.pathconf(".", "PC_NAME_MAX") if hasattr(os, "pathconf") else 255
    seg_len = min(200, name_max)
    leaf = "t.jsonl"
    parts = ["d0"]
    remaining = path_max - 1 - len(parts[0]) - 1 - len(leaf)
    while remaining > seg_len + 1:
        parts.append(f"s{len(parts):02d}" + ("x" * (seg_len - 3)))
        remaining -= seg_len + 1
    if remaining > 1:
        parts.append("z" * (remaining - 1))
    rel_file = Path(*parts) / leaf
    assert len(os.fspath(rel_file)) == path_max - 1
    rel_file.parent.mkdir(parents=True)
    rel_file.write_text("{}\n", encoding="utf-8")
    try:
        with pytest.raises(OSError):
            orig_lstat(f".{os.sep}{os.fspath(rel_file)}")
        pattern = Path("*", *parts[1:], leaf)
        assert list(iter_transcript_paths([pattern])) == [rel_file]
    finally:
        rel_file.unlink(missing_ok=True)


def test_wildcard_nested_stars_symlinks_missing_roots_and_ordering_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "z-root" / "b" / "leaf.jsonl", "{}\n")
    _write(tmp_path / "a-root" / "b" / "leaf.jsonl", "{}\n")
    _write(tmp_path / "a-root" / "a" / "leaf.jsonl", "{}\n")
    _write(tmp_path / "a-root" / "a" / "other.jsonl", "{}\n")
    (tmp_path / "a-root" / "sym-mid").symlink_to(tmp_path / "a-root" / "b")
    (tmp_path / "a-root" / "a" / "sym-leaf.jsonl").symlink_to(
        tmp_path / "a-root" / "a" / "leaf.jsonl"
    )
    (tmp_path / "a-root" / "broken").symlink_to(tmp_path / "does-not-exist")
    (tmp_path / "link-root").symlink_to(tmp_path / "a-root")
    monkeypatch.chdir(tmp_path)

    cases: list[tuple[str, list[str]]] = [
        (
            "*/*/leaf.jsonl",
            ["a-root/a/leaf.jsonl", "a-root/b/leaf.jsonl", "z-root/b/leaf.jsonl"],
        ),
        (
            "a-root/*/*",
            [
                "a-root/a/leaf.jsonl",
                "a-root/a/other.jsonl",
                "a-root/b/leaf.jsonl",
            ],
        ),
        (
            "link-root/*/leaf.jsonl",
            ["link-root/a/leaf.jsonl", "link-root/b/leaf.jsonl"],
        ),
        (
            "link-root/*/*",
            [
                "link-root/a/leaf.jsonl",
                "link-root/a/other.jsonl",
                "link-root/b/leaf.jsonl",
            ],
        ),
        ("*/a/sym-leaf.jsonl", []),
        ("missing-root/*/leaf.jsonl", []),
        ("a-root/*/missing.jsonl", []),
    ]
    for base in (Path(), tmp_path):
        for rel_pat, expected_rels in cases:
            got = list(iter_transcript_paths([base / rel_pat]))
            expected = [base / rel for rel in expected_rels]
            assert got == expected, f"mismatch for {base / rel_pat}"
            assert all(isinstance(p, Path) for p in got)
