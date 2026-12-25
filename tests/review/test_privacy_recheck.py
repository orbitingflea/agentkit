"""Tests for hash-bound privacy-recheck lifecycle, no-reroll invariants, and hidden CLI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from run_reader import read_run

from agentkit.agent import SecretScrubber
from agentkit.review import (
    Attachment,
    ConfigError,
    InputError,
    PathTarget,
    RefusalError,
    SeatResult,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._cli import EXIT_OK, EXIT_USAGE_OR_ERROR, _parser, main
from agentkit.review._store import (
    PrivacyVerdict,
    read_privacy_verdict_by_id,
    save_privacy_verdict,
)
from agentkit.review._workflow.privacy import format_recheck_hint
from agentkit.review._workflow.privacy_snapshot import (
    _SNAPSHOT_SENTINEL,
    _SNAPSHOT_TTL_SECONDS,
    _prune_stale_snapshots,
    delete_recheck_snapshot,
    load_recheck_snapshot,
)


def _write_host(
    hcw: Any,
    name: str = "host.toml",
    *,
    runs_db: Path | None = None,
    extra_toml: str = "",
    runners: dict[str, tuple[Path, str]] | None = None,
) -> Path:
    return hcw(
        name,
        runs_database=runs_db,
        profiles={
            "fast": ("fake", "m-fast"),
            "strong": ("fake", "m-strong"),
            "alt": ("fake", "m-alt"),
        },
        panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
        runners=runners,
        extra_toml=extra_toml,
    )


def test_hash_bound_recheck_pass_stamp_and_invalidation(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    note = payload / "pr.md"
    note.write_text("Original PR body\n", encoding="utf-8")
    priv_md = tmp_path / "priv.md"
    priv_md.write_text("RULE_V1\n", encoding="utf-8")
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'rules = ["priv.md"]\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )

    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "leak", "reason": "false positive on word"},
            "strong": {"choice": "clean", "reason": "verified false positive"},
        }
    )
    atts = {"title": Attachment("feat: demo", inspect=True)}

    r1 = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert r1.status == "ok" and r1.choice == "leak"
    assert r1.verdict_id is not None and r1.verdict_stage == "fast"
    assert r1.recheck_hint is not None
    assert f"agentkit review privacy-recheck {r1.verdict_id}" in r1.recheck_hint
    assert len(runner.requests) == 1
    snap_dir = runs_db.parent / "privacy-recheck" / r1.verdict_id
    assert snap_dir.is_dir()

    r1_again = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert r1_again.choice == "leak" and r1_again.verdict_id == r1.verdict_id
    assert r1_again.recheck_hint == r1.recheck_hint
    assert len(runner.requests) == 1

    re = privacy_recheck(
        verdict_id=r1.verdict_id,
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert re.status == "ok" and re.choice == "clean"
    assert re.verdict_id == r1.verdict_id and re.verdict_stage == "recheck"
    assert re.recheck_hint is None
    assert [req.seat.name for req in runner.requests] == ["fast", "strong"]
    assert not snap_dir.exists()

    r2 = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert r2.status == "ok" and r2.choice == "clean"
    assert r2.verdict_stage == "recheck" and r2.recheck_hint is None
    assert len(runner.requests) == 2

    note.write_text("Original PR body!\n", encoding="utf-8")
    r3 = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert r3.choice == "leak" and r3.verdict_id != r1.verdict_id
    assert len(runner.requests) == 3

    note.write_text("Original PR body\n", encoding="utf-8")
    r4 = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/other",
        runner_override=runner.override(),
    )
    assert r4.choice == "leak" and r4.verdict_id != r1.verdict_id
    assert len(runner.requests) == 4

    priv_md.write_text("RULE_V2\n", encoding="utf-8")
    r5 = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert r5.choice == "leak" and r5.verdict_id != r1.verdict_id
    assert len(runner.requests) == 5

    assert r5.verdict_id is not None
    re_target = privacy_recheck(
        PathTarget(payload),
        host_config=host_toml,
        attachments=atts,
        repo_slug="acme/app",
        runner_override=runner.override(),
    )
    assert re_target.status == "ok" and re_target.choice == "clean"
    assert (
        re_target.verdict_id == r5.verdict_id and re_target.verdict_stage == "recheck"
    )
    assert re_target.recheck_hint is None
    assert len(runner.requests) == 6


def test_recheck_final_rejection_cannot_reroll_and_transient_error_keeps_retryable(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    folder = tmp_path / "doc"
    folder.mkdir()
    (folder / "a.txt").write_text("sensitive text\n", encoding="utf-8")
    runs_db = tmp_path / "runs.sqlite"
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )

    calls: list[str] = []

    def strong_reply(req: Any) -> Any:
        calls.append(req.seat.name)
        if len(calls) == 1:
            return SeatResult(error_kind="setup_failed", error_message="offline")
        return {"choice": "leak", "reason": "confirmed real leak"}

    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "leak", "reason": "looks private"},
            "strong": strong_reply,
        }
    )

    r1 = privacy_check(
        PathTarget(folder), host_config=host_toml, runner_override=runner.override()
    )
    assert r1.choice == "leak" and r1.verdict_id is not None

    re_fail = privacy_recheck(
        verdict_id=r1.verdict_id,
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert re_fail.status == "failed"
    stored_mid = read_privacy_verdict_by_id(runs_db, r1.verdict_id)
    assert stored_mid is not None and stored_mid.stage == "fast"

    re_final = privacy_recheck(
        verdict_id=r1.verdict_id,
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert re_final.status == "ok" and re_final.choice == "leak"
    assert re_final.verdict_stage == "recheck" and re_final.recheck_hint is None
    assert not (runs_db.parent / "privacy-recheck" / r1.verdict_id).exists()
    count_after_final = len(runner.requests)

    for again in (
        privacy_recheck(
            verdict_id=r1.verdict_id,
            host_config=host_toml,
            runner_override=runner.override(),
        ),
        privacy_recheck(
            PathTarget(folder),
            host_config=host_toml,
            runner_override=runner.override(),
        ),
        privacy_check(
            PathTarget(folder),
            host_config=host_toml,
            runner_override=runner.override(),
        ),
    ):
        assert again.choice == "leak"
        assert again.verdict_stage == "recheck"
        assert again.recheck_hint is None
    assert len(runner.requests) == count_after_final


def test_recheck_refuses_tampering_rule_drift_missing_block_and_harness_secret_snapshot(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    priv_md = tmp_path / "priv.md"
    priv_md.write_text("R1\n", encoding="utf-8")
    runs_db = tmp_path / "runs.sqlite"
    auth_file = tmp_path / "creds.json"
    secret = "sk-harness-secret-token-987654321"
    auth_file.write_text(json.dumps({"token": secret}), encoding="utf-8")
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml=(
            f'[harnesses.claude]\nauth_files = ["{auth_file}"]\n'
            "[privacy_check]\n"
            'rules = ["priv.md"]\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )

    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "leak", "reason": "blocked"},
            "strong": {"choice": "clean", "reason": "ok"},
        }
    )

    with pytest.raises(RefusalError, match="no blocked privacy-check verdict"):
        privacy_recheck(
            git_repo.target(),
            host_config=host_toml,
            runner_override=runner.override(),
        )
    with pytest.raises(RefusalError, match="unknown privacy verdict"):
        privacy_recheck(
            verdict_id="deadbeef00000000",
            host_config=host_toml,
            runner_override=runner.override(),
        )

    leaked_dir = tmp_path / "leaked"
    leaked_dir.mkdir()
    (leaked_dir / "leak.txt").write_text(f"token = {secret}\n", encoding="utf-8")
    r_sec = privacy_check(
        PathTarget(leaked_dir),
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert r_sec.verdict_id is not None
    assert r_sec.recheck_hint is None
    assert not (runs_db.parent / "privacy-recheck" / r_sec.verdict_id).exists()
    assert secret.encode("utf-8") not in runs_db.read_bytes()
    with pytest.raises(InputError, match="unavailable"):
        privacy_recheck(
            verdict_id=r_sec.verdict_id,
            host_config=host_toml,
            runner_override=runner.override(),
        )

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "f.txt").write_text("v1\n", encoding="utf-8")
    r_plain = privacy_check(
        PathTarget(plain),
        host_config=host_toml,
        runner_override=runner.override(),
    )
    assert r_plain.verdict_id is not None
    snap_file = (
        runs_db.parent / "privacy-recheck" / r_plain.verdict_id / "code" / "f.txt"
    )
    snap_file.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RefusalError, match="input changed"):
        privacy_recheck(
            verdict_id=r_plain.verdict_id,
            host_config=host_toml,
            runner_override=runner.override(),
        )

    priv_md.write_text("R2\n", encoding="utf-8")
    with pytest.raises(RefusalError, match="privacy rules changed"):
        privacy_recheck(
            verdict_id=r_plain.verdict_id,
            host_config=host_toml,
            runner_override=runner.override(),
        )

    no_db = _write_host(
        host_config_writer,
        "no_db.toml",
        runs_db=None,
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )
    with pytest.raises(ConfigError, match="runs_database"):
        privacy_recheck(verdict_id="abc", host_config=no_db)

    no_recheck = _write_host(
        host_config_writer,
        "no_recheck.toml",
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\n',
    )
    with pytest.raises(ConfigError, match="recheck_classifier"):
        privacy_recheck(verdict_id="abc", host_config=no_recheck)


def test_cli_hides_privacy_recheck_from_help_and_runs_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    help_text = _parser().format_help()
    assert "privacy-recheck" not in help_text

    repo = git_repo.seed_sample()
    runs_db = tmp_path / "runs.sqlite"
    plug = host_config_writer.write_plugin(
        "priv_cli_plug.py",
        "def run(req):\n"
        "    if req.seat.name == 'fast':\n"
        "        if 'clean_mode' in req.prompt:\n"
        '            return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n'
        '        return SeatResult(reply=\'{"choice": "leak", "reason": "fast flagged"}\')\n'
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "strong cleared"}\')',
    )
    host = _write_host(
        host_config_writer,
        runs_db=runs_db,
        runners={"fake": (plug, "run")},
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )

    capsys.readouterr()
    rc_clean = main(
        [
            "privacy-check",
            "--repo",
            str(repo),
            "--base",
            "main",
            "--head",
            "feat",
            "--repo-slug",
            "acme/clean_mode",
            "--host",
            str(host),
        ]
    )
    assert rc_clean == EXIT_OK
    cap = capsys.readouterr()
    out_clean = json.loads(cap.out)
    assert out_clean["choice"] == "clean"
    assert "recheck_hint" not in out_clean
    assert "privacy-recheck" not in cap.err

    rc_blk = main(
        [
            "privacy-check",
            "--repo",
            str(repo),
            "--base",
            "main",
            "--head",
            "feat",
            "--repo-slug",
            "acme/blocked_repo",
            "--host",
            str(host),
        ]
    )
    assert rc_blk == EXIT_OK
    cap = capsys.readouterr()
    out_blk = json.loads(cap.out)
    vid = out_blk["verdict_id"]
    assert out_blk["choice"] == "leak" and out_blk["verdict_stage"] == "fast"
    assert (
        f"agentkit review privacy-recheck {vid} --host {host}"
        in out_blk["recheck_hint"]
    )
    assert f"agentkit review privacy-recheck {vid} --host {host}" in cap.err
    assert "--host" not in format_recheck_hint(vid)

    saved_blk = read_run(runs_db, out_blk["run_id"])
    assert saved_blk is not None
    assert saved_blk.outcome["verdict_id"] == vid
    assert saved_blk.outcome["verdict_stage"] == "fast"
    assert saved_blk.outcome["recheck_hint"] == out_blk["recheck_hint"]

    rc_re = main(["privacy-recheck", vid, "--host", str(host)])
    assert rc_re == EXIT_OK
    cap = capsys.readouterr()
    out_re = json.loads(cap.out)
    assert out_re["choice"] == "clean" and out_re["verdict_stage"] == "recheck"
    assert "recheck_hint" not in out_re
    assert "privacy-recheck" not in cap.err
    saved_re = read_run(runs_db, out_re["run_id"])
    assert saved_re is not None
    assert saved_re.outcome["verdict_id"] == vid
    assert saved_re.outcome["verdict_stage"] == "recheck"
    assert "recheck_hint" not in saved_re.outcome

    for bad in (
        ["privacy-recheck", vid, "--path", str(tmp_path), "--host", str(host)],
        ["privacy-recheck", vid, "--repo-slug", "acme/x", "--host", str(host)],
        ["privacy-recheck", "--host", str(host)],
    ):
        assert main(bad) == EXIT_USAGE_OR_ERROR
        capsys.readouterr()


def test_snapshot_safety_ttl_single_file_and_no_recheck_retention(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    single = tmp_path / "note.txt"
    single.write_text("single file content\n", encoding="utf-8")
    att_file = tmp_path / "extra.txt"
    att_file.write_text("file attachment\n", encoding="utf-8")
    att_dir = tmp_path / "refdir"
    att_dir.mkdir()
    (att_dir / "ref.txt").write_text("dir attachment\n", encoding="utf-8")

    runs_db = tmp_path / "state" / "runs.sqlite"
    no_recheck_host = _write_host(
        host_config_writer,
        "no_recheck.toml",
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\n',
    )
    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "leak", "reason": "blocked"},
            "strong": {"choice": "clean", "reason": "cleared"},
        }
    )
    r_norec = privacy_check(
        PathTarget(single),
        host_config=no_recheck_host,
        runner_override=runner.override(),
    )
    assert r_norec.choice == "leak" and r_norec.recheck_hint is None
    assert not (runs_db.parent / "privacy-recheck").exists()

    recheck_host = _write_host(
        host_config_writer,
        "recheck.toml",
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )
    atts = {"extra": att_file, "ref": att_dir}
    r_single = privacy_check(
        PathTarget(single),
        host_config=recheck_host,
        attachments=atts,
        runner_override=runner.override(),
    )
    assert r_single.verdict_id is not None and r_single.recheck_hint is not None
    re_single = privacy_recheck(
        verdict_id=r_single.verdict_id,
        host_config=recheck_host,
        runner_override=runner.override(),
    )
    assert re_single.status == "ok" and re_single.choice == "clean"
    assert not (runs_db.parent / "privacy-recheck" / r_single.verdict_id).exists()

    # Over-cap (>4 MiB) payload skips snapshot and omits broken recheck_hint.
    big = tmp_path / "big.bin"
    big.write_bytes(b"a" * (4 * 1024 * 1024 + 16))
    r_big = privacy_check(
        PathTarget(big),
        host_config=recheck_host,
        runner_override=runner.override(),
    )
    assert r_big.choice == "leak" and r_big.verdict_id is not None
    assert r_big.recheck_hint is None
    assert not (runs_db.parent / "privacy-recheck" / r_big.verdict_id).exists()

    # TTL expiry removes snapshot on load and clears recheck_hint on cached check.
    ttl_file = tmp_path / "ttl.txt"
    ttl_file.write_text("ttl payload\n", encoding="utf-8")
    r_ttl = privacy_check(
        PathTarget(ttl_file),
        host_config=recheck_host,
        runner_override=runner.override(),
    )
    assert r_ttl.verdict_id is not None and r_ttl.recheck_hint is not None
    snap_dir = runs_db.parent / "privacy-recheck" / r_ttl.verdict_id
    assert (snap_dir / _SNAPSHOT_SENTINEL).is_file()
    old_ts = time.time() - _SNAPSHOT_TTL_SECONDS - 60
    os.utime(snap_dir, (old_ts, old_ts))
    assert load_recheck_snapshot(runs_db, r_ttl.verdict_id) is None
    assert not snap_dir.exists()
    r_ttl_cached = privacy_check(
        PathTarget(ttl_file),
        host_config=recheck_host,
        runner_override=runner.override(),
    )
    assert r_ttl_cached.choice == "leak" and r_ttl_cached.recheck_hint is None

    # Prune/delete ignore unrelated dirs and refuse symlinked snapshot roots.
    snap_root = runs_db.parent / "privacy-recheck"
    unrelated = snap_root / "keep-me"
    unrelated.mkdir(parents=True, exist_ok=True)
    os.utime(unrelated, (old_ts, old_ts))
    hex_unowned = snap_root / "abcdef0123456789"
    hex_unowned.mkdir()
    os.utime(hex_unowned, (old_ts, old_ts))
    stale_tmp = snap_root / ".tmp-abcdef0123456789-12345678"
    stale_tmp.mkdir()
    (stale_tmp / _SNAPSHOT_SENTINEL).write_bytes(b"")
    os.utime(stale_tmp, (old_ts, old_ts))
    _prune_stale_snapshots(snap_root)
    delete_recheck_snapshot(runs_db, "abcdef0123456789")
    assert unrelated.is_dir() and hex_unowned.is_dir()
    assert not stale_tmp.exists()

    outside = tmp_path / "outside"
    outside_sub = outside / "abcdef0123456789"
    outside_sub.mkdir(parents=True)
    (outside_sub / _SNAPSHOT_SENTINEL).write_bytes(b"")
    os.utime(outside_sub, (old_ts, old_ts))
    sym_db = tmp_path / "sym_state" / "runs.sqlite"
    sym_db.parent.mkdir()
    (sym_db.parent / "privacy-recheck").symlink_to(outside)
    _prune_stale_snapshots(sym_db.parent / "privacy-recheck")
    assert outside_sub.is_dir()


def test_seat_change_invalidates_verdict_db_fails_closed_and_race_is_consistent(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text("check me\n", encoding="utf-8")
    runs_db = tmp_path / "runs.sqlite"
    host_fast = _write_host(
        host_config_writer,
        "h1.toml",
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )
    host_alt = _write_host(
        host_config_writer,
        "h2.toml",
        runs_db=runs_db,
        extra_toml='[privacy_check]\nclassifier = "alt"\nrecheck_classifier = "strong"\n',
    )
    runner = scripted_runner(
        by_seat={
            "fast": {"choice": "leak", "reason": "fast flagged"},
            "alt": {"choice": "clean", "reason": "alt cleared"},
        }
    )
    r1 = privacy_check(
        PathTarget(doc), host_config=host_fast, runner_override=runner.override()
    )
    assert r1.choice == "leak" and r1.verdict_id is not None
    r2 = privacy_check(
        PathTarget(doc), host_config=host_alt, runner_override=runner.override()
    )
    assert r2.choice == "clean" and r2.verdict_id != r1.verdict_id
    assert [req.seat.name for req in runner.requests] == ["fast", "alt"]

    # Concurrent recheck race: losing racer returns winning verdict without its own ballots.
    def racing_strong(_req: Any) -> Any:
        existing = read_privacy_verdict_by_id(runs_db, r1.verdict_id or "")
        assert existing is not None
        save_privacy_verdict(
            runs_db,
            PrivacyVerdict(
                payload_hash=existing.payload_hash,
                rules_digest=existing.rules_digest,
                repo_slug=existing.repo_slug,
                verdict_id=existing.verdict_id,
                stage="recheck",
                choice="leak",
                reason="winning racer confirmed leak",
                run_id="winner_run_id",
                created_at=existing.created_at,
                updated_at="2026-12-13T00:00:01Z",
            ),
            SecretScrubber(),
        )
        return {"choice": "clean", "reason": "losing racer thought clean"}

    race_runner = scripted_runner(by_seat={"strong": racing_strong})
    re_res = privacy_recheck(
        verdict_id=r1.verdict_id,
        host_config=host_fast,
        runner_override=race_runner.override(),
    )
    assert re_res.run_id == "winner_run_id"
    assert re_res.choice == "leak" and re_res.reason == "winning racer confirmed leak"
    assert dict(re_res.ballots) == {}

    # Broken/corrupt runs_database fails closed instead of treating as cache miss.
    bad_db = tmp_path / "corrupt.sqlite"
    bad_db.write_bytes(b"not a sqlite database")
    host_bad_db = _write_host(
        host_config_writer,
        "bad_db.toml",
        runs_db=bad_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\n',
    )
    with pytest.raises(ConfigError, match="runs_database"):
        privacy_check(
            PathTarget(doc), host_config=host_bad_db, runner_override=runner.override()
        )
    dir_db = tmp_path / "dir_db"
    dir_db.mkdir()
    host_dir_db = _write_host(
        host_config_writer,
        "dir_db.toml",
        runs_db=dir_db,
        extra_toml='[privacy_check]\nclassifier = "fast"\n',
    )
    with pytest.raises(ConfigError, match="runs_database"):
        privacy_check(
            PathTarget(doc), host_config=host_dir_db, runner_override=runner.override()
        )
