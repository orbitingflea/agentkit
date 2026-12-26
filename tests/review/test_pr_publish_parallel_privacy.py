"""Targeted SQLite-backed regression tests for parallel initial privacy checks in publish_pr_findings."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentkit.agent import SecretScrubber
from agentkit.review import (
    Finding,
    GitTarget,
    JudgedFinding,
    PathTarget,
    ReviewResult,
    SeatRequest,
    SeatResult,
    Vote,
)
from agentkit.review._config import load_host_config
from agentkit.review._pr.format import finding_fingerprint
from agentkit.review._pr.models import PrRef
from agentkit.review._pr.publish import publish_pr_findings
from agentkit.review._store import (
    PrivacyVerdict,
    PrPublication,
    now_utc_iso,
    read_pr_publication,
    save_pr_publication,
    save_privacy_verdict,
)
from agentkit.review._workspace import freeze_workspace, resolve_inputs
from tests.review.test_pr_autopublish import FakeGitHubClient, _make_pr, _seed_pr_repo


def _make_review_result(
    specs: list[tuple[str, str, str]],
) -> ReviewResult:
    findings = tuple(
        JudgedFinding(
            finding=Finding(id=f"I{idx + 1:02d}", location=loc, problem=prob),
            duplicates=(),
            votes=(Vote("voter", verdict, "checked"),),
            verdict=verdict,
            blocking=verdict == "important",
        )
        for idx, (loc, prob, verdict) in enumerate(specs)
    )
    return ReviewResult(
        run_id="review-run-1",
        command="code-review",
        input_id="review-input-1",
        status="ok",
        findings=findings,
        dropped=(),
        step_failures=(),
        call_ids=(),
    )


def _read_finding_text(req: SeatRequest) -> str:
    code_key = next((k for k in req.mounts if str(k) == "/code"), None)
    code_dir = req.mounts[code_key] if code_key is not None else None
    if code_dir is not None and (code_dir / "finding.md").is_file():
        return (code_dir / "finding.md").read_text(encoding="utf-8")
    return req.prompt


def _write_publish_host(
    host_config_writer: Any,
    tmp_path: Path,
    *,
    max_parallel: int = 4,
    profiles: dict[str, tuple[str, str]] | None = None,
    privacy_toml: str = '[privacy_check]\nmode = "inline"\nclassifier = "priv"\n',
    extra_toml: str = "",
) -> tuple[Path, Path]:
    runs_db = tmp_path / "runs.sqlite"
    staging = tmp_path / "staging"
    staging.mkdir(exist_ok=True)
    prof = profiles or {
        "priv": ("fake", "m-priv"),
        "redactor": ("fake", "m-redact"),
    }
    host_path = host_config_writer(
        "host.toml",
        runs_database=runs_db,
        limits={"staging_dir": staging, "max_parallel": max_parallel},
        profiles=prof,
        panel={"classifier": next(iter(prof))},
        retries=(),
        extra_toml=privacy_toml + '[pr_publish]\nredactor = "redactor"\n' + extra_toml,
    )
    return host_path, runs_db


def test_parallel_precheck_bounds_total_concurrency_across_multi_seat_panel(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _write_publish_host(
        host_config_writer,
        tmp_path,
        max_parallel=3,
        profiles={
            "priv_a": ("fake", "m-priv-a"),
            "priv_b": ("fake", "m-priv-b"),
            "redactor": ("fake", "m-redact"),
        },
        privacy_toml=(
            '[privacy_check]\nmode = "inline"\nclassifiers = ["priv_a", "priv_b"]\n'
        ),
    )
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(repo_path=git_repo.path, pr_states=[meta], viewer="alice")
    review_res = _make_review_result(
        [
            (f"app.py:{i + 2}", f"Distinct multi-seat finding {i + 1}.", "important")
            for i in range(6)
        ]
    )

    lock = threading.Lock()
    active = 0
    peak_active = 0
    total_calls = 0
    first_wave = threading.Barrier(3, timeout=5.0)
    wave_released = False

    def _run_seat(req: SeatRequest) -> SeatResult:
        nonlocal active, peak_active, total_calls, wave_released
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            total_calls += 1
            join_wave = not wave_released and total_calls <= 3
        try:
            if join_wave:
                first_wave.wait()
                with lock:
                    wave_released = True
            else:
                time.sleep(0.02)
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        finally:
            with lock:
                active -= 1

    _, publications, summary, extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 6
    assert len(publications) == 6
    assert total_calls == 12
    assert len(extra_calls) == 12
    # Parallel across findings/seats (reached 3), never exceeding max_parallel=3
    # (even though outer_workers=3 x inner_seats=2 would be 6 if unbounded).
    assert peak_active == 3

    con = sqlite3.connect(str(runs_db))
    try:
        assert con.execute("SELECT COUNT(*) FROM pr_publication").fetchone()[0] == 6
        assert con.execute("SELECT COUNT(*) FROM privacy_verdict").fetchone()[0] == 6
    finally:
        con.close()


def test_duplicate_initial_payloads_deduplicated_without_races(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _write_publish_host(host_config_writer, tmp_path)
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(repo_path=git_repo.path, pr_states=[meta], viewer="alice")
    # app.py:2 and other.py:2 are both inline diff lines with identical verdict + problem,
    # so they have distinct finding_fingerprints but identical initial privacy_payloads.
    review_res = _make_review_result(
        [
            ("app.py:2", "Missing null check before dereference.", "important"),
            ("other.py:2", "Missing null check before dereference.", "important"),
            ("app.py:3", "Unchecked return code on write.", "important"),
            ("app.py:4", "Stale cache entry after mutation.", "nit"),
        ]
    )

    lock = threading.Lock()
    checked_payloads: list[str] = []
    barrier = threading.Barrier(3, timeout=5.0)

    def _run_seat(req: SeatRequest) -> SeatResult:
        text = _read_finding_text(req)
        with lock:
            checked_payloads.append(text)
        barrier.wait()
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    _, publications, summary, extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 4
    assert len(publications) == 4
    assert len(gh.review_comments) == 4
    # Exactly 3 unique initial privacy payloads checked concurrently; zero duplicates.
    assert len(checked_payloads) == 3
    assert len(extra_calls) == 3

    con = sqlite3.connect(str(runs_db))
    try:
        assert con.execute("SELECT COUNT(*) FROM pr_publication").fetchone()[0] == 4
        assert con.execute("SELECT COUNT(*) FROM privacy_verdict").fetchone()[0] == 3
    finally:
        con.close()


def test_mid_publish_duplicate_read_pr_publication_prevents_double_post(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _write_publish_host(host_config_writer, tmp_path)
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    review_res = _make_review_result(
        [
            ("app.py:2", "First finding to publish.", "important"),
            ("app.py:3", "Second finding published concurrently.", "important"),
            ("other.py:2", "Third finding to publish.", "nit"),
        ]
    )
    concurrent_url = "https://github.com/alice/demo/pull/12#discussion_r9999"

    class _ConcurrentPublishGitHub(FakeGitHubClient):
        def create_review_comment(self, ref: PrRef, **kw: Any) -> tuple[str, str]:
            if kw.get("path") == "app.py" and kw.get("line") == 2:
                fkey = finding_fingerprint(
                    "app.py:3", "Second finding published concurrently."
                )
                now = now_utc_iso()
                save_pr_publication(
                    runs_db,
                    PrPublication(
                        repo_slug=ref.repo_slug,
                        pr_number=ref.number,
                        finding_key=fkey,
                        status="published",
                        kind="review_comment",
                        verdict="important",
                        location="app.py:3",
                        problem="Second finding published concurrently.",
                        published_body="**Important:** Second finding published concurrently.",
                        remote_id="9999",
                        remote_url=concurrent_url,
                        redacted=True,
                        privacy_reason="",
                        error="",
                        run_id="other-publisher",
                        head_sha=head_sha,
                        created_at=now,
                        updated_at=now,
                    ),
                    SecretScrubber([]),
                )
            return super().create_review_comment(ref, **kw)

    gh = _ConcurrentPublishGitHub(
        repo_path=git_repo.path, pr_states=[meta], viewer="alice"
    )

    def _run_seat(req: SeatRequest) -> SeatResult:
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    _, publications, summary, extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 2
    assert summary.skipped_duplicate_count == 1
    assert len(gh.review_comments) == 2
    assert [c["line"] for c in gh.review_comments] == [2, 2]
    assert [c["path"] for c in gh.review_comments] == ["app.py", "other.py"]

    second_item = publications["I02"]
    assert second_item.status == "skipped_duplicate"
    assert second_item.url == concurrent_url
    assert second_item.redacted is True
    assert len(extra_calls) == 3


def test_overlapping_stronger_recheck_invalidates_prefetched_fast_approval(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _write_publish_host(host_config_writer, tmp_path)
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    review_res = _make_review_result(
        [
            ("app.py:2", "First clean finding.", "important"),
            ("app.py:3", "Second finding with INTERNAL_TOKEN_XYZ.", "important"),
        ]
    )

    def _supersede_second_verdict() -> None:
        con = sqlite3.connect(str(runs_db))
        try:
            rows = con.execute(
                "SELECT payload_hash, rules_digest, repo_slug, verdict_id, stage, "
                "choice, reason, run_id, created_at, updated_at FROM privacy_verdict"
            ).fetchall()
            run_rows = con.execute(
                "SELECT input_id, diff_zlib FROM review_run WHERE command = 'privacy-check'"
            ).fetchall()
        finally:
            con.close()
        assert len(rows) == 2
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "finding.md"
            p.write_text(
                "**Important:** Second finding with INTERNAL_TOKEN_XYZ.",
                encoding="utf-8",
            )
            with freeze_workspace(
                resolve_inputs(PathTarget(path=p), {}),
                staging_dir=host.limits.staging_dir,
                max_bytes=host.limits.max_bytes,
                defer_git_code=True,
            ) as ws:
                target_hash = ws.input_id

        target_row = next(r for r in rows if r[0] == target_hash)
        fast_verdict = PrivacyVerdict(*target_row)
        assert fast_verdict.stage == "fast" and fast_verdict.choice == "clean"
        stronger = replace(
            fast_verdict,
            stage="recheck",
            choice="leak",
            reason="stronger recheck caught internal token",
            run_id="stronger-recheck-run",
            updated_at=now_utc_iso(),
        )
        stored = save_privacy_verdict(runs_db, stronger, SecretScrubber([]))
        assert stored.stage == "recheck" and stored.choice == "leak"
        assert len(run_rows) == 2

    class _RecheckDuringPublishGitHub(FakeGitHubClient):
        def create_review_comment(self, ref: PrRef, **kw: Any) -> tuple[str, str]:
            if kw.get("line") == 2:
                _supersede_second_verdict()
            return super().create_review_comment(ref, **kw)

    gh = _RecheckDuringPublishGitHub(
        repo_path=git_repo.path, pr_states=[meta], viewer="alice"
    )
    redact_reasons: list[str] = []

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "priv":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        if req.seat.name == "redactor":
            att_reason = next(
                p
                for k, p in req.mounts.items()
                if str(k).endswith("/privacy_reason.txt")
            )
            redact_reasons.append(att_reason.read_text(encoding="utf-8"))
            return SeatResult(
                reply=json.dumps(
                    {
                        "location": "app.py:3",
                        "problem": "Second finding with token removed.",
                    }
                )
            )
        raise AssertionError(req.seat.name)

    _, publications, summary, _extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 2
    assert redact_reasons == ["stronger recheck caught internal token"]
    assert publications["I02"].redacted is True
    assert all("INTERNAL_TOKEN_XYZ" not in c["body"] for c in gh.review_comments)
    assert any("token removed" in c["body"] for c in gh.review_comments)


def test_mid_publish_policy_change_invalidates_prefetched_approval(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    rules_file = tmp_path / "org_privacy.md"
    rules_file.write_text("Rule v1: allow internal codenames.\n", encoding="utf-8")
    host_path, runs_db = _write_publish_host(
        host_config_writer,
        tmp_path,
        privacy_toml=(
            '[privacy_check]\nmode = "inline"\nclassifier = "priv"\n'
            f'rules = ["{rules_file.name}"]\n'
        ),
    )
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    review_res = _make_review_result(
        [
            ("app.py:2", "First finding.", "important"),
            ("app.py:3", "Second finding mentioning CODENAME_V2.", "important"),
        ]
    )

    class _PolicyChangeGitHub(FakeGitHubClient):
        def create_review_comment(self, ref: PrRef, **kw: Any) -> tuple[str, str]:
            if kw.get("line") == 2:
                rules_file.write_text("Rule v2: block CODENAME_V2.\n", encoding="utf-8")
            return super().create_review_comment(ref, **kw)

    gh = _PolicyChangeGitHub(repo_path=git_repo.path, pr_states=[meta], viewer="alice")

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "priv":
            finding_text = _read_finding_text(req)
            if (
                "Rule v2: block CODENAME_V2" in req.prompt
                and "CODENAME_V2" in finding_text
            ):
                return SeatResult(
                    reply='{"choice": "leak", "reason": "blocked by v2 policy"}'
                )
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        if req.seat.name == "redactor":
            return SeatResult(
                reply=json.dumps(
                    {
                        "location": "app.py:3",
                        "problem": "Second finding without codename.",
                    }
                )
            )
        raise AssertionError(req.seat.name)

    _, publications, summary, _extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 2
    assert publications["I02"].redacted is True
    assert all("CODENAME_V2" not in c["body"] for c in gh.review_comments)
    stored = read_pr_publication(
        runs_db,
        meta.repo_slug,
        meta.number,
        finding_fingerprint("app.py:3", "Second finding mentioning CODENAME_V2."),
    )
    assert stored is not None and stored.redacted is True


def test_inline_fallback_redaction_and_deterministic_call_ids_order(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _write_publish_host(host_config_writer, tmp_path)
    host = load_host_config(host_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta],
        viewer="alice",
        fail_inline_paths={"other.py"},
    )
    review_res = _make_review_result(
        [
            ("app.py:2", "F1 clean inline finding.", "important"),
            ("other.py:2", "F2 inline 422 fallback finding.", "nit"),
            ("app.py:3", "F3 SECRET_LEAK needs redaction.", "important"),
            ("app.py:4", "F4 clean last finding.", "nit"),
        ]
    )

    lock = threading.Lock()
    active = 0
    peak_active = 0
    call_labels: dict[str, str] = {}
    barrier = threading.Barrier(4, timeout=5.0)
    precheck_started = 0

    # Deliberately complete initial pre-checks in REVERSE finding order (F4 -> F3 -> F2 -> F1)
    # to prove call_ids ordering is deterministic regardless of thread completion order.
    delays = {"F1": 0.09, "F2": 0.06, "F3": 0.03, "F4": 0.0}

    def _run_seat(req: SeatRequest) -> SeatResult:
        nonlocal active, peak_active, precheck_started
        if req.seat.name == "priv":
            text = _read_finding_text(req)
            if "F2 inline 422 fallback finding." in text and "`other.py:2`" in text:
                with lock:
                    call_labels[req.call_id] = "F2_fallback_priv"
                return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
            if "F3 sanitized finding." in text:
                with lock:
                    call_labels[req.call_id] = "F3_redacted_priv"
                return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

            tag = next(t for t in ("F1", "F2", "F3", "F4") if t in text)
            with lock:
                active += 1
                peak_active = max(peak_active, active)
                precheck_started += 1
                call_labels[req.call_id] = f"{tag}_init_priv"
            try:
                barrier.wait()
                time.sleep(delays[tag])
                if tag == "F3":
                    return SeatResult(
                        reply='{"choice": "leak", "reason": "contains secret"}'
                    )
                return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
            finally:
                with lock:
                    active -= 1

        if req.seat.name == "redactor":
            with lock:
                call_labels[req.call_id] = "F3_redact"
            return SeatResult(
                reply=json.dumps(
                    {
                        "location": "app.py:3",
                        "problem": "F3 sanitized finding.",
                    }
                )
            )
        raise AssertionError(req.seat.name)

    _, publications, summary, extra_calls, db_errors = publish_pr_findings(
        meta,
        review_res,
        target=GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        pr_diff_base=base_sha,
        host=host,
        host_config=host_path,
        github=gh,
        scrubber=SecretScrubber([]),
        runner_override={"fake": _run_seat},
    )

    assert db_errors == ()
    assert summary.status == "published"
    assert summary.published_count == 4
    assert peak_active == 4

    assert publications["I01"].kind == "review_comment"
    assert publications["I02"].kind == "issue_comment"
    assert publications["I03"].kind == "review_comment"
    assert publications["I03"].redacted is True
    assert publications["I04"].kind == "review_comment"

    assert len(gh.review_comments) == 3
    assert len(gh.issue_comments) == 1
    assert "`other.py:2`" in gh.issue_comments[0]["body"]
    assert all("SECRET_LEAK" not in c["body"] for c in gh.review_comments)

    # Exact deterministic sequential call_ids order despite reversed completion order!
    assert [call_labels[cid] for cid in extra_calls] == [
        "F1_init_priv",
        "F2_init_priv",
        "F2_fallback_priv",
        "F3_init_priv",
        "F3_redact",
        "F3_redacted_priv",
        "F4_init_priv",
    ]

    con = sqlite3.connect(str(runs_db))
    try:
        rows = con.execute(
            "SELECT location, status, kind, redacted FROM pr_publication ORDER BY location"
        ).fetchall()
    finally:
        con.close()
    assert rows == [
        ("app.py:2", "published", "review_comment", 0),
        ("app.py:3", "published", "review_comment", 1),
        ("app.py:4", "published", "review_comment", 0),
        ("other.py:2", "published", "issue_comment", 0),
    ]


def test_concurrent_fresh_runs_database_wal_init_no_lock_errors(
    tmp_path: Path,
) -> None:
    runs_db = tmp_path / "fresh_runs.sqlite"
    barrier = threading.Barrier(8, timeout=5.0)

    def _worker(idx: int) -> None:
        barrier.wait()
        now = now_utc_iso()
        verdict = PrivacyVerdict(
            payload_hash=f"hash-{idx:02d}",
            rules_digest="digest-1",
            repo_slug="alice/demo",
            verdict_id=f"vid{idx:013d}",
            stage="fast",
            choice="clean",
            reason="ok",
            run_id=f"run-{idx}",
            created_at=now,
            updated_at=now,
        )
        save_privacy_verdict(runs_db, verdict, SecretScrubber([]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i) for i in range(8)]
        for fut in futs:
            fut.result()

    con = sqlite3.connect(str(runs_db))
    try:
        assert con.execute("SELECT COUNT(*) FROM privacy_verdict").fetchone()[0] == 8
    finally:
        con.close()
