from __future__ import annotations

import gzip
import json
import tracemalloc
from hashlib import sha256
from pathlib import Path

import pytest

from agentkit._source_hash import (
    format_file_source_locator,
    header_hash8_bytes,
    parse_source_locator,
)
from agentkit.agent import (
    ResolvedSessionExcerpt,
    SessionViewError,
    resolve_session_source_excerpt,
)
from agentkit.agent._view_archive import (
    resolve_archive_config,
    resolve_archived_for_session_id,
)
from agentkit.memory import (
    RECEIPT_LOG_ENV_VAR,
    Pool,
    append_item,
    init_v3_pool,
    load_receipts,
    resolve_source,
)
from agentkit.memory._cli import main as memory_cli_main

UID_CLAUDE = "aaaa1111-1111-4111-8111-111111111111"
UID_CODEX = "bbbb2222-2222-4222-8222-222222222222"
UID_AGY = "cccc3333-3333-4333-8333-333333333333"
STAMP = "2026-12-01T00:00:00Z"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _locator(raw: str, line: int, *, session_id: str | None) -> str:
    h8 = header_hash8_bytes(raw.encode("utf-8"))
    return format_file_source_locator(
        h8, line, line, raw.splitlines()[line - 1], session_id=session_id
    )


def _resolve(
    loc: str,
    *,
    transcript_roots: tuple[Path, ...] = (),
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> ResolvedSessionExcerpt:
    return resolve_session_source_excerpt(
        parse_source_locator(loc),
        transcript_roots=transcript_roots,
        archive_dir=archive_dir,
        archive_index=archive_index,
    )


def _write_archive_config(home: Path, archive_cfg: dict[str, object]) -> None:
    _write(
        home / ".agentkit" / "config.json",
        json.dumps({"transcriptArchive": archive_cfg}),
    )


def _write_pack1(
    packs: Path,
    index: Path,
    provider: str,
    uid: str,
    origin: Path,
    rel: str,
    text: str,
    *,
    stamp: str = STAMP,
    kind: str = "primary",
) -> Path:
    packs.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    digest = sha256(raw).hexdigest()
    frame = gzip.compress(raw)
    gz_name = sha256(frame).hexdigest() + ".gz"
    (packs / gz_name).write_bytes(frame)
    src = [provider, uid, str(origin), rel, stamp, 1, len(raw), digest, kind]
    manifest = (
        json.dumps([src, [[gz_name, 0, len(frame), len(frame)]]], separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    batch = packs / (sha256(manifest).hexdigest() + ".batch")
    batch.write_bytes(manifest)
    with index.open("a", encoding="utf-8") as fh:
        fh.write(
            f"store:trial/sessions/{batch.name}\t{provider}\t{uid}\towner\tverified"
            f"\t{rel}\t{len(raw)}\t{stamp}\tpack1\t{digest}\n"
        )
    return packs / gz_name


def test_unpacked_archive_dir_resolves_all_providers_and_issues_receipt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, arch = tmp_path / "home", tmp_path / "archive"
    monkeypatch.setenv("HOME", str(home))
    _write_archive_config(home, {"dir": str(arch)})

    claude_text = (
        '{"type":"user","message":{"role":"user","content":"claude-hdr"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"claude-archived"}}\n'
    )
    codex_text = (
        '{"type":"response_item","payload":{"type":"message","role":"user","content":"codex-hdr"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"codex-archived"}}\n'
    )
    agy_hdr = '{"type":"USER_INPUT","content":"' + ("A" * 4096) + '"}\n'
    agy_text = agy_hdr + '{"type":"PLANNER_RESPONSE","content":"agy-archived"}\n'

    claude_path = _write(
        arch / "claude" / "2026-12-01" / UID_CLAUDE / f"{UID_CLAUDE}.jsonl", claude_text
    )
    codex_path = _write(
        arch
        / "codex"
        / "2026-12-01"
        / UID_CODEX
        / f"rollout-2026-12-01-{UID_CODEX}.jsonl",
        codex_text,
    )
    agy_path = _write(
        arch / "antigravity" / "2026-12-01" / UID_AGY / "transcript_full.jsonl",
        agy_text,
    )
    _write(
        arch / "antigravity" / "2026-12-01" / UID_AGY / "transcript.jsonl",
        agy_hdr + '{"type":"PLANNER_RESPONSE","content":"compact-diverged"}\n',
    )

    for uid, text, path in (
        (UID_CLAUDE, claude_text, claude_path),
        (UID_CODEX, codex_text, codex_path),
        (UID_AGY, agy_text, agy_path),
    ):
        loc = _locator(text, 2, session_id=uid)
        direct = _resolve(loc, archive_dir=arch)
        assert direct.found and direct.excerpt == text.splitlines()[1]
        assert direct.resolved_path == f"archive:{path}"

        verified = resolve_source(loc, transcript_roots=())
        assert verified.verified and verified.excerpt == text.splitlines()[1]
        assert verified.resolved_path == f"archive:{path}"

    synced, state, receipt_log = (
        tmp_path / "synced",
        tmp_path / "state",
        tmp_path / "receipts.jsonl",
    )
    init_v3_pool(synced, Pool.SYNCED)
    item_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="archive, native",
        summary="Archived native session rule.",
        sources=[_locator(claude_text, 2, session_id=UID_CLAUDE)],
        body="Body grounded in archived transcript.",
        as_of="2026-12-21",
        auto_commit=False,
    )
    monkeypatch.setenv(RECEIPT_LOG_ENV_VAR, str(receipt_log))
    rc = memory_cli_main(
        [
            "source",
            "show",
            item_id,
            "--synced",
            str(synced),
            "--state-dir",
            str(state),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] and payload["sources"][0]["verified"]
    assert payload["sources"][0]["resolved_path"] == f"archive:{claude_path}"
    receipts = load_receipts(receipt_log)
    assert len(receipts) == 1 and receipts[0].item_id == item_id


def test_indexed_unpacked_and_pack1_archive_fallback_with_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, arch = tmp_path / "home", tmp_path / "direct"
    packs, cache, index = tmp_path / "packs", tmp_path / "cache", tmp_path / "index.tsv"
    monkeypatch.setenv("HOME", str(home))
    _write_archive_config(
        home,
        {
            "dir": str(arch),
            "index": str(index),
            "packDir": str(packs),
            "cacheDir": str(cache),
        },
    )

    v1_text = '{"role":"user","content":"hdr"}\n{"role":"assistant","content":"old"}\n'
    v2_text = '{"role":"user","content":"hdr"}\n{"role":"assistant","content":"new"}\n'
    v1_key, v2_key = (
        f"claude/2026-12-01/{UID_CLAUDE}__v1",
        f"claude/2026-12-01/{UID_CLAUDE}__v2",
    )
    _write(arch / v1_key / f"{UID_CLAUDE}.jsonl", v1_text)
    v2_path = _write(arch / v2_key / f"{UID_CLAUDE}.jsonl", v2_text)
    index.write_text(
        f"store:{v1_key}\tclaude\t{UID_CLAUDE}\towner\tverified\t{UID_CLAUDE}.jsonl\t{len(v1_text)}\t2026-12-01T00:00:00Z\n"
        f"store:{v2_key}\tclaude\t{UID_CLAUDE}\towner\tverified\t{UID_CLAUDE}.jsonl\t{len(v2_text)}\t2026-12-02T00:00:00Z\n",
        encoding="utf-8",
    )

    res_unpacked = resolve_source(
        _locator(v2_text, 2, session_id=UID_CLAUDE), transcript_roots=()
    )
    assert res_unpacked.verified and res_unpacked.excerpt == v2_text.splitlines()[1]
    assert res_unpacked.resolved_path == f"archive:{v2_path}"

    codex_origin = Path(f"/home/demo/.codex/sessions/rollout-{UID_CODEX}.jsonl")
    codex_text = '{"role":"user","content":"codex-pack-hdr"}\n{"role":"assistant","content":"codex-pack-rule"}\n'
    _write_pack1(
        packs, index, "codex", UID_CODEX, codex_origin, codex_origin.name, codex_text
    )

    agy_origin = Path(
        f"/home/demo/.gemini/antigravity-cli/brain/{UID_AGY}/.system_generated/logs/transcript_full.jsonl"
    )
    agy_text = '{"type":"USER_INPUT","content":"agy-pack-hdr"}\n{"type":"PLANNER_RESPONSE","content":"agy-pack-rule"}\n'
    _write_pack1(
        packs,
        index,
        "antigravity",
        UID_AGY,
        agy_origin,
        f"{UID_AGY}/.system_generated/logs/transcript_full.jsonl",
        agy_text,
    )

    sub_uid = "dddd4444-4444-4444-8444-444444444444"
    parent_origin = Path(f"/home/demo/.claude/projects/p/{sub_uid}.jsonl")
    child_origin = Path(
        f"/home/demo/.claude/projects/p/{sub_uid}/subagents/agent-1.jsonl"
    )
    parent_text = '{"role":"user","content":"parent-hdr"}\n{"role":"assistant","content":"parent-rule"}\n'
    child_text = '{"role":"user","content":"child-hdr"}\n{"role":"assistant","content":"child-rule"}\n'
    _write_pack1(
        packs, index, "claude", sub_uid, parent_origin, parent_origin.name, parent_text
    )
    _write_pack1(
        packs,
        index,
        "claude",
        sub_uid,
        child_origin,
        f"{sub_uid}/subagents/agent-1.jsonl",
        child_text,
        kind="child",
        stamp="2026-12-02T00:00:00Z",
    )

    for uid, text, origin in (
        (UID_CODEX, codex_text, codex_origin),
        (UID_AGY, agy_text, agy_origin),
        (sub_uid, parent_text, parent_origin),
    ):
        res = resolve_source(_locator(text, 2, session_id=uid), transcript_roots=())
        assert res.verified and res.excerpt == text.splitlines()[1]
        assert res.resolved_path == f"archive:{origin}"

    assert (cache / "pack1").is_dir()

    bad_sha = _locator(codex_text, 2, session_id=UID_CODEX)[:-12] + "000000000000"
    assert resolve_source(bad_sha, transcript_roots=()).reason == "digest_mismatch"
    assert (
        resolve_source(
            _locator(child_text, 2, session_id=sub_uid), transcript_roots=()
        ).reason
        == "source_not_found"
    )


def test_archive_internal_symlink_allowed_and_escape_rejected(tmp_path: Path) -> None:
    arch = tmp_path / "archive"
    inside_text = (
        '{"role":"user","content":"in-hdr"}\n{"role":"assistant","content":"in-rule"}\n'
    )
    inside_real = _write(arch / "blobs" / "real.jsonl", inside_text)
    inside_link = arch / "claude" / "2026-12-01" / UID_CLAUDE / f"{UID_CLAUDE}.jsonl"
    inside_link.parent.mkdir(parents=True)
    inside_link.symlink_to(inside_real)

    res_in = _resolve(_locator(inside_text, 2, session_id=UID_CLAUDE), archive_dir=arch)
    assert res_in.found and res_in.excerpt == inside_text.splitlines()[1]

    outside_text = '{"role":"user","content":"out-hdr"}\n{"role":"assistant","content":"out-secret"}\n'
    outside_real = _write(tmp_path / "outside.jsonl", outside_text)
    escape_link = arch / "claude" / "2026-12-01" / UID_CODEX / f"{UID_CODEX}.jsonl"
    escape_link.parent.mkdir(parents=True)
    escape_link.symlink_to(outside_real)

    res_out = _resolve(
        _locator(outside_text, 2, session_id=UID_CODEX), archive_dir=arch
    )
    assert not res_out.found and res_out.reason == "source_not_found"


def test_live_precedence_hash_guard_file_kind_and_bounds(tmp_path: Path) -> None:
    live_root, arch = tmp_path / "live", tmp_path / "archive"
    text = '{"role":"user","content":"same-hdr"}\n{"role":"assistant","content":"live-copy"}\n'
    live_file = _write(live_root / f"{UID_CLAUDE}.jsonl", text)
    _write(
        arch / "claude" / "2026-12-01" / UID_CLAUDE / f"{UID_CLAUDE}.jsonl",
        text + '{"role":"assistant","content":"extra-archive-line"}\n',
    )

    live_hit = _resolve(
        _locator(text, 2, session_id=UID_CLAUDE),
        transcript_roots=(live_root,),
        archive_dir=tmp_path / "missing-archive-dir",
    )
    assert live_hit.found and live_hit.resolved_path == str(live_file)

    h8 = header_hash8_bytes(text.encode("utf-8"))
    oob_live = _resolve(
        format_file_source_locator(h8, 3, 3, "l3", session_id=UID_CLAUDE),
        transcript_roots=(live_root,),
        archive_dir=arch,
    )
    assert not oob_live.found and oob_live.reason == "line_range_out_of_bounds"

    file_miss = _resolve(_locator(text, 2, session_id=None), archive_dir=arch)
    assert not file_miss.found and file_miss.reason == "source_not_found"

    hash_miss = _resolve(
        format_file_source_locator("deadbeef", 2, 2, "x", session_id=UID_CLAUDE),
        archive_dir=arch,
    )
    assert not hash_miss.found and hash_miss.reason == "source_not_found"

    oob_arch = _resolve(
        format_file_source_locator(h8, 9, 9, "l9", session_id=UID_CLAUDE),
        archive_dir=arch,
    )
    assert not oob_arch.found and oob_arch.reason == "line_range_out_of_bounds"


def test_archive_errors_return_source_not_found_and_preserve_direct_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    text = '{"role":"user","content":"err-hdr"}\n{"role":"assistant","content":"err-line"}\n'
    loc = parse_source_locator(_locator(text, 2, session_id=UID_CLAUDE))

    assert (
        resolve_session_source_excerpt(
            loc, archive_index=tmp_path / "missing.tsv"
        ).reason
        == "source_not_found"
    )
    assert (
        resolve_session_source_excerpt(loc, archive_dir="bad\x00path").reason
        == "source_not_found"
    )

    ambig_arch = tmp_path / "ambig"
    _write(
        ambig_arch / "claude" / "2026-12-01" / UID_CLAUDE / f"{UID_CLAUDE}.jsonl", text
    )
    _write(
        ambig_arch
        / "codex"
        / "2026-12-01"
        / UID_CLAUDE
        / f"rollout-2026-12-01-{UID_CLAUDE}.jsonl",
        text,
    )
    assert (
        resolve_session_source_excerpt(loc, archive_dir=ambig_arch).reason
        == "source_not_found"
    )
    with pytest.raises(SessionViewError, match="matched multiple providers"):
        resolve_archived_for_session_id(
            UID_CLAUDE, resolve_archive_config(archive_dir=ambig_arch)
        )

    packs, index = tmp_path / "packs", tmp_path / "pack_index.tsv"
    origin = Path(f"/home/demo/.claude/projects/p/{UID_CLAUDE}.jsonl")
    gz_file = _write_pack1(
        packs, index, "claude", UID_CLAUDE, origin, origin.name, text
    )
    _write_archive_config(home, {"index": str(index)})
    assert resolve_session_source_excerpt(loc).reason == "source_not_found"

    _write_archive_config(home, {"index": str(index), "packDir": str(packs)})
    gz_file.unlink()
    assert resolve_session_source_excerpt(loc).reason == "source_not_found"

    _write_archive_config(home, {"index": "~no_such_archive_user_xyz/index.tsv"})
    assert resolve_session_source_excerpt(loc).reason == "source_not_found"
    assert (
        resolve_session_source_excerpt(
            loc, archive_index="~no_such_archive_user_xyz/index.tsv"
        ).reason
        == "source_not_found"
    )


def test_live_lookup_streams_candidates_without_retaining_all_buffers(
    tmp_path: Path,
) -> None:
    body = (
        '{"role":"user","content":"shared-hdr"}\n{"role":"assistant","content":"ok"}\n'
        + ("x" * 262_144 + "\n")
    )
    for idx in range(8):
        _write(tmp_path / f"copy-{idx}.jsonl", body)
    loc = parse_source_locator(_locator(body, 2, session_id=UID_CLAUDE))
    tracemalloc.start()
    try:
        res = resolve_session_source_excerpt(loc, transcript_roots=(tmp_path,))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res.found and res.excerpt == '{"role":"assistant","content":"ok"}'
    assert peak < 4 * len(body)
