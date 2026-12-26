"""End-to-end offline tests for PR-first `agentkit review pr` and deterministic auto-publishing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import ConfigError, InputError, SeatRequest, SeatResult, pr_review
from agentkit.review._cli import (
    EXIT_OK,
    EXIT_PARTIAL,
    EXIT_USAGE_OR_ERROR,
    main,
)
from agentkit.review._pr.format import finding_fingerprint
from agentkit.review._pr.models import (
    InlineCommentUnsupportedError,
    PrivacyGateBlockedError,
    PrMetadata,
    PrRef,
    PrState,
    serialize_pr_outcome,
)
from agentkit.review._pr.redact import PRIVACY_REDACTION_PROMPT
from agentkit.review._store import (
    PrPublication,
    now_utc_iso,
    read_pr_publication,
    save_pr_publication,
)
from tests.review.conftest import ScriptedRunner

_finding_lines = ScriptedRunner.finding_lines


@dataclass
class FakeGitHubClient:
    """In-memory fake GitHubClient for deterministic offline PR review tests."""

    repo_path: Path
    pr_states: list[PrMetadata]
    viewer: str | None = "alice"
    fail_inline_paths: set[str] = field(default_factory=set)
    privacy_block_substrings: set[str] = field(default_factory=set)
    review_comments: list[dict[str, Any]] = field(default_factory=list)
    issue_comments: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    get_pr_calls: int = 0

    def viewer_login(self) -> str | None:
        return self.viewer

    def get_pr(self, ref: PrRef) -> PrMetadata:
        idx = min(self.get_pr_calls, len(self.pr_states) - 1)
        self.get_pr_calls += 1
        meta = self.pr_states[idx]
        assert meta.repo_slug == ref.repo_slug and meta.number == ref.number
        return meta

    def create_review_comment(
        self,
        ref: PrRef,
        *,
        commit_id: str,
        path: str,
        line: int,
        body: str,
        start_line: int | None = None,
    ) -> tuple[str, str]:
        for needle in self.privacy_block_substrings:
            if needle in body:
                raise PrivacyGateBlockedError(f"egress blocked: {needle}")
        if path in self.fail_inline_paths:
            raise InlineCommentUnsupportedError("422 line not in diff")
        cid = str(100 + len(self.review_comments))
        url = f"https://github.com/{ref.repo_slug}/pull/{ref.number}#discussion_r{cid}"
        self.review_comments.append(
            {
                "commit_id": commit_id,
                "path": path,
                "line": line,
                "start_line": start_line,
                "body": body,
                "url": url,
            }
        )
        return cid, url

    def create_issue_comment(self, ref: PrRef, *, body: str) -> tuple[str, str]:
        for needle in self.privacy_block_substrings:
            if needle in body:
                raise PrivacyGateBlockedError(f"egress blocked: {needle}")
        cid = str(200 + len(self.issue_comments))
        url = f"https://github.com/{ref.repo_slug}/pull/{ref.number}#issuecomment-{cid}"
        self.issue_comments.append({"body": body, "url": url})
        return cid, url

    def create_issue(
        self,
        ref: PrRef,
        *,
        title: str,
        body: str,
        labels: tuple[str, ...] = (),
    ) -> tuple[str, str]:
        combined = f"{title}\n{body}"
        for needle in self.privacy_block_substrings:
            if needle in combined:
                raise PrivacyGateBlockedError(f"egress blocked: {needle}")
        num = str(300 + len(self.issues))
        url = f"https://github.com/{ref.repo_slug}/issues/{num}"
        self.issues.append(
            {"title": title, "body": body, "labels": list(labels), "url": url}
        )
        return num, url

    def ensure_pr_repo(
        self,
        pr: PrMetadata,
        *,
        dest_dir: Path,
        local_repo: Path | None = None,
        extra_revs: tuple[str, ...] = (),
    ) -> Path:
        return self.repo_path


def _seed_pr_repo(git_repo: Any) -> tuple[str, str]:
    base_sha = git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": (
                '[code_review]\nrules = ["rules.md"]\nvote_quantile = 0\n'
                'verdicts = ["not_real", "pre_existing", "nit", "important"]\n'
                'blocking = ["important"]\ndrop_verdict = "not_real"\n'
                'pass_reminder = "Review passed"\n'
            ),
            "app.py": "\n".join(f"line_{i} = {i}" for i in range(1, 31)) + "\n",
            "other.py": "x = 1\ny = 2\n",
        },
    )
    git_repo.branch("feat")
    lines = [f"line_{i} = {i}" for i in range(1, 31)]
    lines[1] = "line_2 = 999  # changed"
    head_sha = git_repo.commit(
        "change",
        files={
            "app.py": "\n".join(lines) + "\n",
            "other.py": "x = 1\ny = 3\n",
        },
    )
    return base_sha, head_sha


def _make_pr(
    base_sha: str,
    head_sha: str,
    *,
    repo_slug: str = "alice/demo",
    number: int = 12,
    state: PrState = "open",
) -> PrMetadata:
    return PrMetadata(
        repo_slug=repo_slug,
        number=number,
        url=f"https://github.com/{repo_slug}/pull/{number}",
        title="Tighten validation",
        body="Updates line_2 and other.py.",
        state=state,
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
        author="alice",
    )


def _host_with_pr_publish(
    host_config_writer: Any,
    tmp_path: Path,
    *,
    name: str = "host.toml",
    runs_database: Path | bool | None = None,
    extra_toml: str = "",
) -> tuple[Path, Path]:
    runs_db = tmp_path / "runs.sqlite"
    host_path = host_config_writer(
        name,
        runs_database=runs_db if runs_database is None else runs_database,
        profiles={
            "finder": ("fake", "m-find"),
            "voter": ("fake", "m-vote"),
            "priv": ("fake", "m-priv"),
            "redactor": ("fake", "m-redact"),
        },
        panel={
            "finders": ["finder"],
            "voters": ["voter"],
            "classifier": "priv",
        },
        retries=(),
        extra_toml=(
            '[privacy_check]\nclassifier = "priv"\n'
            '[pr_publish]\nredactor = "redactor"\n' + extra_toml
        ),
    )
    return host_path, runs_db


def test_open_pr_inline_fallback_and_idempotency(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, _runs_db = _host_with_pr_publish(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta, meta, meta, meta],
        viewer="alice",
        fail_inline_paths={"other.py"},
    )

    seen_prompts: list[str] = []

    def _run_seat(req: SeatRequest) -> SeatResult:
        seen_prompts.append(req.prompt)
        if req.seat.name == "finder":
            return SeatResult(
                reply=json.dumps(
                    {
                        "issues": [
                            {
                                "location": "app.py:2",
                                "problem": "Hardcoded magic value.",
                            },
                            {"location": "app.py:25", "problem": "Unchanged line bug."},
                            {
                                "location": "other.py:2",
                                "problem": "Inline 422 fallback bug.",
                            },
                            {"location": "app.py:1", "problem": "False alarm."},
                        ]
                    }
                )
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            votes = []
            for item in items:
                verdict = (
                    "not_real"
                    if "False alarm" in item["problem"]
                    else "important" if "magic" in item["problem"] else "nit"
                )
                votes.append(
                    {"id": item["id"], "verdict": verdict, "reason": "checked"}
                )
            return SeatResult(reply=json.dumps({"votes": votes}))
        if req.seat.name == "priv":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        raise AssertionError(f"unexpected seat {req.seat.name}")

    res = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res.status == "ok"
    assert len(res.findings) == 3
    assert len(res.dropped) == 1
    assert res.publish.eligible is True
    assert res.publish.policy_reason == "repo_owned"
    assert res.publish.status == "published"
    assert res.publish.published_count == 3
    assert res.publish.skipped_duplicate_count == 0
    assert "Published 3 finding(s) as PR comments" in res.publish.message

    # PR context was auto-attached to the finder prompt.
    assert any('"/attachments/pr.md"' in p for p in seen_prompts)

    # 1 inline comment (app.py:2), 2 fallback PR comments (app.py:25 out of hunk + other.py:2 422).
    assert len(gh.review_comments) == 1
    assert gh.review_comments[0]["path"] == "app.py"
    assert gh.review_comments[0]["line"] == 2
    assert gh.review_comments[0]["body"] == "**Important:** Hardcoded magic value."
    assert len(gh.issue_comments) == 2
    bodies = {c["body"] for c in gh.issue_comments}
    assert "**Nit** (`app.py:25`): Unchanged line bug." in bodies
    assert "**Nit** (`other.py:2`): Inline 422 fallback bug." in bodies

    serialized = serialize_pr_outcome(res)
    assert "reminder" not in serialized
    assert serialized["dropped_count"] == 1

    # Re-running the same PR is completely idempotent: zero new GitHub comments posted.
    res2 = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res2.status == "ok"
    assert res2.publish.status == "nothing_to_publish"
    assert res2.publish.published_count == 0
    assert res2.publish.skipped_duplicate_count == 3
    assert len(gh.review_comments) == 1
    assert len(gh.issue_comments) == 2


def test_merged_pr_creates_issues_and_skips_premerge_published_nits(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, _runs_db = _host_with_pr_publish(host_config_writer, tmp_path)
    # Initial state is open when review starts, then transitions to merged before publish!
    open_meta = _make_pr(base_sha, head_sha, state="open")
    merged_meta = _make_pr(base_sha, head_sha, state="merged")
    gh = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[open_meta, merged_meta, merged_meta, merged_meta],
        viewer="alice",
    )

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            return SeatResult(
                reply=json.dumps(
                    {
                        "issues": [
                            {
                                "location": "app.py:2",
                                "problem": "Race condition in init.",
                            }
                        ]
                    }
                )
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {
                                "id": items[0]["id"],
                                "verdict": "important",
                                "reason": "real bug",
                            }
                        ]
                    }
                )
            )
        if req.seat.name == "priv":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        raise AssertionError(req.seat.name)

    res = pr_review(
        open_meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res.status == "ok"
    assert res.pr.state == "merged"
    assert res.publish.pr_state == "merged"
    assert res.publish.published_count == 1
    assert len(gh.review_comments) == 0
    assert len(gh.issues) == 1
    issue = gh.issues[0]
    assert issue["labels"] == ["important"]
    assert "**Source PR:** #12" in issue["body"]
    assert "Race condition in init." in issue["body"]
    assert "app.py: Race condition in init" == issue["title"]

    # Pre-merge published nit on another PR stays on the PR and is NOT re-filed as an
    # issue when the PR later merges and is re-reviewed.
    open_pr2 = _make_pr(base_sha, head_sha, number=13, state="open")
    merged_pr2 = _make_pr(base_sha, head_sha, number=13, state="merged")
    gh2 = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[open_pr2, open_pr2, merged_pr2, merged_pr2],
        viewer="alice",
    )
    res_pre = pr_review(
        open_pr2.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh2,
    )
    assert res_pre.publish.published_count == 1
    assert len(gh2.review_comments) == 1
    assert len(gh2.issues) == 0

    res_post = pr_review(
        merged_pr2.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh2,
    )
    assert res_post.pr.state == "merged"
    assert res_post.publish.published_count == 0
    assert res_post.publish.skipped_duplicate_count == 1
    assert len(gh2.issues) == 0


def test_closed_unmerged_and_external_and_denied_repos_skip_publish(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, _ = _host_with_pr_publish(
        host_config_writer,
        tmp_path,
        extra_toml='deny_repos = ["alice/blocked-repo"]\n',
    )

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            return SeatResult(
                reply='{"issues": [{"location": "app.py:2", "problem": "Bug found."}]}'
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {"id": items[0]["id"], "verdict": "nit", "reason": "nit"}
                        ]
                    }
                )
            )
        raise AssertionError(
            f"privacy/redact should not run when skipped: {req.seat.name}"
        )

    # 1. Closed without merge -> skipped_closed
    closed_meta = _make_pr(base_sha, head_sha, state="closed")
    gh_closed = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[closed_meta, closed_meta], viewer="alice"
    )
    res_closed = pr_review(
        closed_meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh_closed,
    )
    assert res_closed.status == "ok"
    assert res_closed.publish.status == "skipped_closed"
    assert len(res_closed.findings) == 1
    assert not gh_closed.review_comments and not gh_closed.issues

    # 2. External repo -> skipped_external with clear agent guidance
    ext_meta = _make_pr(base_sha, head_sha, repo_slug="upstream/lib", state="open")
    gh_ext = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[ext_meta], viewer="alice"
    )
    res_ext = pr_review(
        ext_meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh_ext,
    )
    assert res_ext.status == "ok"
    assert res_ext.publish.eligible is False
    assert res_ext.publish.status == "skipped_external"
    assert "external repository" in res_ext.publish.message
    assert "Found 1 issue(s)" in res_ext.publish.message
    assert not gh_ext.review_comments and not gh_ext.issues

    # 3. Denylisted owned repo -> skipped_denied
    denied_meta = _make_pr(
        base_sha, head_sha, repo_slug="alice/blocked-repo", state="open"
    )
    gh_denied = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[denied_meta], viewer="alice"
    )
    res_denied = pr_review(
        denied_meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh_denied,
    )
    assert res_denied.status == "ok"
    assert res_denied.publish.eligible is False
    assert res_denied.publish.status == "skipped_denied"
    assert "denylist" in res_denied.publish.message


def test_partial_publish_with_one_shot_verbatim_redaction(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _host_with_pr_publish(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta, meta],
        viewer="alice",
        privacy_block_substrings={"EGRESS_SECRET"},
    )

    redact_prompts: list[str] = []
    redact_reasons: list[str] = []

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            return SeatResult(
                reply=json.dumps(
                    {
                        "issues": [
                            {
                                "location": "app.py:2",
                                "problem": "Clean issue one.",
                            },
                            {
                                "location": "app.py:3",
                                "problem": "Mentions PRIVATE_HOST_A in parser.",
                            },
                            {
                                "location": "app.py:4",
                                "problem": "Mentions STUBBORN_SECRET in handler.",
                            },
                            {
                                "location": "other.py:2",
                                "problem": "Mentions EGRESS_SECRET on wire.",
                            },
                        ]
                    }
                )
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {"id": item["id"], "verdict": "important", "reason": "ok"}
                            for item in items
                        ]
                    }
                )
            )
        if req.seat.name == "priv":
            # Read the staged finding file under /code mount.
            code_host = req.mounts[next(k for k in req.mounts if str(k) == "/code")]
            content = (code_host / "finding.md").read_text(encoding="utf-8")
            if "PRIVATE_HOST_A" in content:
                return SeatResult(
                    reply='{"choice": "leak", "reason": "mentions internal host"}'
                )
            if "STUBBORN_SECRET" in content:
                return SeatResult(
                    reply='{"choice": "leak", "reason": "mentions secret token"}'
                )
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        if req.seat.name == "redactor":
            redact_prompts.append(req.prompt)
            att_finding = next(
                p for k, p in req.mounts.items() if str(k).endswith("/finding.json")
            )
            att_reason = next(
                p
                for k, p in req.mounts.items()
                if str(k).endswith("/privacy_reason.txt")
            )
            finding_obj = json.loads(att_finding.read_text(encoding="utf-8"))
            redact_reasons.append(att_reason.read_text(encoding="utf-8"))
            prob = finding_obj["problem"]
            if "PRIVATE_HOST_A" in prob:
                return SeatResult(
                    reply=json.dumps(
                        {
                            "location": finding_obj["location"],
                            "problem": "Sanitized parser issue.",
                        }
                    )
                )
            if "EGRESS_SECRET" in prob:
                return SeatResult(
                    reply=json.dumps(
                        {
                            "location": finding_obj["location"],
                            "problem": "Sanitized wire issue.",
                        }
                    )
                )
            # Stubborn finding fails to remove the secret -> must NOT retry a 2nd time!
            return SeatResult(
                reply=json.dumps(
                    {
                        "location": finding_obj["location"],
                        "problem": "Still has STUBBORN_SECRET in handler.",
                    }
                )
            )
        raise AssertionError(req.seat.name)

    res = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    # 3 published (1 clean + 2 redacted), 1 blocked_privacy recorded locally -> status partial.
    assert res.status == "partial"
    assert res.publish.status == "partial"
    assert res.publish.published_count == 3
    assert res.publish.blocked_privacy_count == 1
    assert res.publish.failed_count == 0
    assert len(gh.review_comments) == 3

    # Exact verbatim redaction prompt was used, strictly 1 shot per blocked finding (3 total).
    assert len(redact_prompts) == 3
    for prompt in redact_prompts:
        assert prompt.startswith(PRIVACY_REDACTION_PROMPT)
        assert '"/attachments/finding.json"' in prompt
        assert '"/attachments/privacy_reason.txt"' in prompt
    assert any("mentions internal host" in r for r in redact_reasons)
    assert any("egress blocked: EGRESS_SECRET" in r for r in redact_reasons)

    # Verify the still-blocked finding was recorded locally in runs.sqlite.
    blocked_finding = next(
        jf for jf in res.findings if "STUBBORN_SECRET" in jf.finding.problem
    )
    pub_item = res.publications[blocked_finding.finding.id]
    assert pub_item.status == "blocked_privacy"
    assert pub_item.redacted is True
    assert pub_item.url is None

    from agentkit.review._pr.format import finding_fingerprint

    fkey = finding_fingerprint(
        blocked_finding.finding.location, blocked_finding.finding.problem
    )
    stored = read_pr_publication(runs_db, meta.repo_slug, meta.number, fkey)
    assert stored is not None
    assert stored.status == "blocked_privacy"
    assert stored.redacted is True
    assert "mentions secret token" in stored.privacy_reason


def test_since_incremental_review_and_cli_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    _base_sha, mid_sha = _seed_pr_repo(git_repo)
    # Advance main independently so base_sha != merge_base(base_sha, mid_sha).
    git_repo.checkout("main")
    new_base_sha = git_repo.commit("main_ahead", files={"README.md": "hi\n"})
    git_repo.checkout("feat")
    head_sha = git_repo.commit("second_pr_commit", files={"other.py": "x = 1\ny = 9\n"})

    meta = _make_pr(new_base_sha, head_sha, state="open")
    gh = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta, meta],
        viewer="alice",
    )

    plugin = host_config_writer.write_plugin(
        "pr_cli_plug.py",
        "import json\n"
        "def run(req):\n"
        "    if 'Report only problems' in req.prompt:\n"
        '        return SeatResult(reply=\'{"issues": [{"location": "other.py:2", "problem": "Delta bug."}]}\')\n'
        "    if 'Return one JSON object giving one ballot' in req.prompt:\n"
        "        items = [json.loads(l) for l in req.prompt.splitlines() if l.startswith('{\"id\":')]\n"
        '        return SeatResult(reply=json.dumps({"votes": [{"id": i["id"], "verdict": "nit", "reason": "ok"} for i in items]}))\n'
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n',
    )
    host_path = host_config_writer(
        "cli_host.toml",
        runs_database=tmp_path / "cli_runs.sqlite",
        profiles={"one": ("plug", "m1")},
        panel={"finders": ["one"], "voters": ["one"], "classifier": "one"},
        runners={"plug": (plugin, "run")},
        retries=(),
    )

    monkeypatch.setattr("agentkit.review._pr.run.GhCliGitHubClient", lambda: gh)
    rc = main(
        [
            "pr",
            meta.url,
            "--since",
            mid_sha,
            "--repo",
            str(git_repo.path),
            "--host",
            str(host_path),
        ]
    )
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "pr"
    assert out["reminder"] == "Review passed"
    assert out["pr"]["reviewed_base"] == mid_sha
    assert out["pr"]["reviewed_head"] == head_sha
    assert out["publish"]["published_count"] == 1
    assert len(gh.review_comments) == 1

    # Usage validation errors on `agentkit review pr` return EXIT_USAGE_OR_ERROR.
    assert main(["pr", "", "--host", str(host_path)]) == EXIT_USAGE_OR_ERROR
    assert (
        main(["pr", meta.url, "--since", "", "--host", str(host_path)])
        == EXIT_USAGE_OR_ERROR
    )
    capsys.readouterr()

    # Verify CLI returns EXIT_PARTIAL when a finding is blocked by privacy.
    block_plug = host_config_writer.write_plugin(
        "block_plug.py",
        "import json\n"
        "def run(req):\n"
        "    if 'Report only problems' in req.prompt:\n"
        '        return SeatResult(reply=\'{"issues": [{"location": "other.py:2", "problem": "Blocked."}]}\')\n'
        "    if 'Return one JSON object giving one ballot' in req.prompt:\n"
        "        items = [json.loads(l) for l in req.prompt.splitlines() if l.startswith('{\"id\":')]\n"
        '        return SeatResult(reply=json.dumps({"votes": [{"id": i["id"], "verdict": "nit", "reason": "ok"} for i in items]}))\n'
        "    if 'Allowed choices' in req.prompt:\n"
        '        return SeatResult(reply=\'{"choice": "leak", "reason": "still private"}\')\n'
        '    return SeatResult(reply=\'{"location": "other.py:2", "problem": "Still blocked."}\')\n',
    )
    block_host = host_config_writer(
        "block_host.toml",
        runs_database=tmp_path / "block_runs.sqlite",
        profiles={"one": ("plug", "m1")},
        panel={"finders": ["one"], "voters": ["one"], "classifier": "one"},
        runners={"plug": (block_plug, "run")},
        retries=(),
    )
    gh_block = FakeGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta, meta],
        viewer="alice",
    )
    monkeypatch.setattr("agentkit.review._pr.run.GhCliGitHubClient", lambda: gh_block)
    rc_partial = main(
        [
            "pr",
            meta.url,
            "--repo",
            str(git_repo.path),
            "--host",
            str(block_host),
        ]
    )
    assert rc_partial == EXIT_PARTIAL
    out_partial = json.loads(capsys.readouterr().out)
    assert "reminder" not in out_partial
    assert out_partial["publish"]["blocked_privacy_count"] == 1
    assert not gh_block.review_comments


def test_retry_reuses_cached_review_and_recovers_failed_publish(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, _runs_db = _host_with_pr_publish(
        host_config_writer,
        tmp_path,
        extra_toml='[code_review]\nfail_reminder = "Fix blocking issues"\n',
    )
    meta = _make_pr(base_sha, head_sha, state="open")

    finder_calls = 0

    def _run_seat(req: SeatRequest) -> SeatResult:
        nonlocal finder_calls
        if req.seat.name == "finder":
            finder_calls += 1
            return SeatResult(
                reply=json.dumps(
                    {
                        "issues": [
                            {
                                "location": "app.py:2",
                                "problem": f"Wording variant {finder_calls}.",
                            },
                            {
                                "location": "other.py:2",
                                "problem": f"Second finding {finder_calls}.",
                            },
                        ]
                    }
                )
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {"id": i["id"], "verdict": "important", "reason": "ok"}
                            for i in items
                        ]
                    }
                )
            )
        if req.seat.name == "priv":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        raise AssertionError(req.seat.name)

    # First run: fail the second comment post transiently -> partial.
    class _FlakyGitHubClient(FakeGitHubClient):
        fail_once: bool = True

        def create_review_comment(self, ref: PrRef, **kw: Any) -> tuple[str, str]:
            if kw.get("path") == "other.py" and self.fail_once:
                self.fail_once = False
                raise InputError("transient 502")
            return super().create_review_comment(ref, **kw)

    gh = _FlakyGitHubClient(
        repo_path=git_repo.path,
        pr_states=[meta, meta, meta, meta],
        viewer="alice",
    )
    res1 = pr_review(
        "Alice/Demo#12",
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res1.status == "partial"
    assert "reminder" not in serialize_pr_outcome(res1)
    assert res1.publish.published_count == 1
    assert res1.publish.failed_count == 1
    assert finder_calls == 1

    # Retry reuses the saved ok review (0 new finder calls), skips the first finding,
    # and publishes only the previously failed finding without duplicating.
    res2 = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert finder_calls == 1
    assert res2.status == "ok"
    assert serialize_pr_outcome(res2)["reminder"] == "Fix blocking issues"
    assert res2.publish.published_count == 1
    assert res2.publish.skipped_duplicate_count == 1
    assert len(gh.review_comments) == 2

    with pytest.raises(InputError, match="invalid PR number"):
        pr_review("alice/demo#0", host_config=host_path, github_client=gh)


def test_stale_head_refresh_error_privacy_error_and_redaction_failure(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, _runs_db = _host_with_pr_publish(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")

    def _review_seats(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            return SeatResult(
                reply=json.dumps(
                    {
                        "issues": [
                            {"location": "app.py:2", "problem": "Issue A."},
                            {"location": "other.py:2", "problem": "Issue B."},
                        ]
                    }
                )
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {"id": i["id"], "verdict": "important", "reason": "ok"}
                            for i in items
                        ]
                    }
                )
            )
        raise AssertionError(req.seat.name)

    # 1. Head changes during review -> skipped_stale, zero posts.
    moved_meta = _make_pr(base_sha, "e" * 40, state="open")
    gh_stale = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[meta, moved_meta], viewer="alice"
    )
    res_stale = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _review_seats},
        github_client=gh_stale,
    )
    assert res_stale.status == "ok"
    assert res_stale.publish.status == "skipped_stale"
    assert not gh_stale.review_comments

    # 2. Transient error on live get_pr preserves completed review findings.
    class _FailSecondGetPr(FakeGitHubClient):
        def get_pr(self, ref: PrRef) -> PrMetadata:
            if self.get_pr_calls >= 1:
                raise InputError("network timeout")
            return super().get_pr(ref)

    gh_err = _FailSecondGetPr(repo_path=git_repo.path, pr_states=[meta], viewer="alice")
    res_err = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _review_seats},
        github_client=gh_err,
    )
    assert res_err.status == "partial"
    assert len(res_err.findings) == 2
    assert res_err.publish.status == "failed"
    assert res_err.publish.failed_count == 2

    # 3. Non-retryable privacy checker error -> failed (not blocked_privacy),
    #    and redaction error on one finding does not abort the clean finding.
    def _mixed_priv(req: SeatRequest) -> SeatResult:
        if req.seat.name == "priv":
            code_host = req.mounts[next(k for k in req.mounts if str(k) == "/code")]
            content = (code_host / "finding.md").read_text(encoding="utf-8")
            if "Issue A" in content:
                return SeatResult(reply='{"choice": "leak", "reason": "private"}')
            return SeatResult(error_kind="runner_error", error_message="checker down")
        if req.seat.name == "redactor":
            raise ConfigError("redactor unavailable")
        return _review_seats(req)

    gh_mix = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[meta, meta], viewer="alice"
    )
    no_db_host, _ = _host_with_pr_publish(
        host_config_writer, tmp_path, name="no_db_host.toml", runs_database=False
    )
    res_mix = pr_review(
        meta.url,
        host_config=no_db_host,
        runner_override={"fake": _mixed_priv},
        github_client=gh_mix,
    )
    assert res_mix.status == "partial"
    assert res_mix.publish.blocked_privacy_count == 1
    assert res_mix.publish.failed_count == 1
    assert "recorded locally" not in res_mix.publish.message
    by_prob = {
        jf.finding.problem: res_mix.publications[jf.finding.id]
        for jf in res_mix.findings
    }
    assert by_prob["Issue A."].status == "blocked_privacy"
    assert by_prob["Issue A."].redacted is False
    assert by_prob["Issue B."].status == "failed"

    # 4. Transient gh api user failure reports failed (partial), not skipped_external.
    class _FailViewerClient(FakeGitHubClient):
        def viewer_login(self) -> str | None:
            raise InputError("gh api GET user failed: 503 service unavailable")

    gh_viewer_err = _FailViewerClient(
        repo_path=git_repo.path, pr_states=[meta], viewer="alice"
    )
    res_viewer = pr_review(
        meta.url,
        host_config=no_db_host,
        runner_override={"fake": _review_seats},
        github_client=gh_viewer_err,
    )
    assert res_viewer.status == "partial"
    assert res_viewer.publish.status == "failed"
    assert res_viewer.publish.policy_reason == "viewer_login_failed"
    assert res_viewer.publish.failed_count == 2
    assert "external repository" not in res_viewer.publish.message


def test_since_pins_review_md_to_trusted_merge_base(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    base_sha = git_repo.commit(
        "base",
        files={
            "agentkit.review.toml": "[code_review]\nvote_quantile = 0\n",
            "REVIEW.md": "TRUSTED_BASE_RULE\n",
            "app.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    mid_sha = git_repo.commit(
        "untrusted_review_md",
        files={
            "REVIEW.md": "UNTRUSTED_PR_RULE\n",
            "app.py": "x = 2\n",
        },
    )
    head_sha = git_repo.commit("delta", files={"app.py": "x = 3\n"})
    host_path, _ = _host_with_pr_publish(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(
        repo_path=git_repo.path, pr_states=[meta, meta], viewer="alice"
    )
    finder_prompts: list[str] = []

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            finder_prompts.append(req.prompt)
            return SeatResult(reply='{"issues": []}')
        raise AssertionError(req.seat.name)

    res = pr_review(
        meta.url,
        since=mid_sha,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res.status == "ok"
    assert len(finder_prompts) == 1
    assert "TRUSTED_BASE_RULE" in finder_prompts[0]
    assert "UNTRUSTED_PR_RULE" not in finder_prompts[0]


def test_concurrent_published_row_returns_stored_redacted(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    from agentkit.agent import SecretScrubber

    base_sha, head_sha = _seed_pr_repo(git_repo)
    host_path, runs_db = _host_with_pr_publish(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    concurrent_url = "https://github.com/alice/demo/pull/12#issuecomment-999"

    class _RacingGitHubClient(FakeGitHubClient):
        def create_review_comment(self, ref: PrRef, **kw: Any) -> tuple[str, str]:
            fkey = finding_fingerprint("app.py:2", "Raced finding.")
            now = now_utc_iso()
            save_pr_publication(
                runs_db,
                PrPublication(
                    repo_slug=ref.repo_slug,
                    pr_number=ref.number,
                    finding_key=fkey,
                    status="published",
                    kind="issue_comment",
                    verdict="important",
                    location="app.py:2",
                    problem="Sanitized finding.",
                    published_body="**Important** (`app.py:2`): Sanitized finding.",
                    remote_id="999",
                    remote_url=concurrent_url,
                    redacted=True,
                    privacy_reason="",
                    error="",
                    run_id="other-run",
                    head_sha=head_sha,
                    created_at=now,
                    updated_at=now,
                ),
                SecretScrubber([]),
            )
            return super().create_review_comment(ref, **kw)

    gh = _RacingGitHubClient(
        repo_path=git_repo.path, pr_states=[meta, meta], viewer="alice"
    )

    def _run_seat(req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            return SeatResult(
                reply='{"issues": [{"location": "app.py:2", "problem": "Raced finding."}]}'
            )
        if req.seat.name == "voter":
            items = _finding_lines(req.prompt)
            return SeatResult(
                reply=json.dumps(
                    {
                        "votes": [
                            {
                                "id": items[0]["id"],
                                "verdict": "important",
                                "reason": "ok",
                            }
                        ]
                    }
                )
            )
        if req.seat.name == "priv":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        raise AssertionError(req.seat.name)

    res = pr_review(
        meta.url,
        host_config=host_path,
        runner_override={"fake": _run_seat},
        github_client=gh,
    )
    assert res.status == "ok"
    assert len(res.findings) == 1
    item = res.publications[res.findings[0].finding.id]
    assert item.status == "published"
    assert item.kind == "issue_comment"
    assert item.url == concurrent_url
    assert item.redacted is True
