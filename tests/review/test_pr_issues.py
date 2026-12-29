"""End-to-end offline tests of `agentkit review pr` and the issues it files."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from agentkit._issue_tracker import IssueError, IssueFolder, IssueServer, open_tracker
from agentkit._store_access._tokens import issue_token, write_client_config
from agentkit.review import InputError, SeatRequest, SeatResult, pr_review
from agentkit.review._cli import EXIT_OK, EXIT_PARTIAL, EXIT_USAGE_OR_ERROR, main
from agentkit.review._pr.format import format_issue_title
from agentkit.review._pr.models import (
    PrMetadata,
    PrRef,
    PrState,
    serialize_pr_outcome,
)
from agentkit.review._pr.run import execute_pr_review
from tests.review.conftest import ScriptedRunner

_KEY = "sk-ant-api03-FAKE-test"


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))


@dataclass
class FakeGitHubClient:
    """In-memory fake GitHubClient for deterministic offline PR review tests."""

    repo_path: Path
    pr: PrMetadata

    def get_pr(self, ref: PrRef) -> PrMetadata:
        assert (self.pr.repo_slug, self.pr.number) == (ref.repo_slug, ref.number)
        return self.pr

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
    state: PrState = "merged",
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


def _host(host_config_writer: Any, tmp_path: Path) -> Path:
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"token": _KEY}), encoding="utf-8")
    return host_config_writer(
        "host.toml",
        runs_database=tmp_path / "runs.sqlite",
        limits={"staging_dir": tmp_path / "staging"},
        profiles={"finder": ("fake", "m-find"), "voter": ("fake", "m-vote")},
        panel={"finders": ["finder"], "voters": ["voter"], "classifier": "voter"},
        retries=(),
        extra_toml='[code_review]\nfail_reminder = "Fix blocking issues"\n'
        f"[harnesses.claude]\nauth_files = [{json.dumps(str(auth))}]\n",
    )


class _Seats:
    """Report three problems and drop the last one."""

    def __init__(self) -> None:
        self.finder_prompts: list[str] = []

    def __call__(self, req: SeatRequest) -> SeatResult:
        if req.seat.name == "finder":
            self.finder_prompts.append(req.prompt)
            found = [
                {"location": "/code/app.py:2", "problem": f"Magic value {_KEY}. Bad."},
                {"location": "other.py:2", "problem": "The y in other.py is wrong."},
                {"location": "app.py:1", "problem": "False alarm."},
            ]
            return SeatResult(reply=json.dumps({"issues": found}))
        votes = [
            {"id": item["id"], "verdict": _verdict(item["problem"]), "reason": "ok"}
            for item in ScriptedRunner.finding_lines(req.prompt)
        ]
        return SeatResult(reply=json.dumps({"votes": votes}))


def _verdict(problem: str) -> str:
    if "False alarm" in problem:
        return "not_real"
    return "important" if "Magic" in problem else "nit"


def test_kept_findings_become_issues_once_the_pr_is_merged(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    shas = _seed_pr_repo(git_repo)
    meta = _make_pr(*shas)
    host = _host(host_config_writer, tmp_path)
    seats = _Seats()

    def _review(pr: PrMetadata = meta) -> dict[str, Any]:
        result = pr_review(
            pr.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=FakeGitHubClient(repo_path=git_repo.path, pr=pr),
        )
        return serialize_pr_outcome(result)

    before = _review(_make_pr(*shas, state="open"))
    assert (before["status"], len(before["findings"])) == ("ok", 2)
    assert open_tracker().find() == []

    out = _review()
    assert len(seats.finder_prompts) == 1
    assert out["status"] == "ok"
    assert out["reminder"] == "Fix blocking issues"
    assert out["issue_error"] is None
    assert out["dropped_count"] == 1
    assert '"/attachments/pr.md"' in seats.finder_prompts[0]

    tracker = open_tracker()
    issues = {issue.id: issue for issue in tracker.find()}
    assert [f["issue"] for f in out["findings"]] == list(issues)
    wrong, magic = sorted(issues.values(), key=lambda issue: issue.title)
    assert (magic.repo, magic.labels) == ("alice/demo", ("important",))
    assert magic.title.startswith("app.py: Magic value ")
    assert _KEY not in magic.title + magic.body
    assert (wrong.title, wrong.labels) == ("The y in other.py is wrong", ("nit",))
    assert wrong.body == (
        "**Severity:** nit\n**Location:** `other.py:2`\n"
        f"**Source PR:** {meta.url}\n\nThe y in other.py is wrong."
    )

    tracker.update(wrong.id, state="closed")
    assert _review()["findings"] == out["findings"]
    assert len(seats.finder_prompts) == 1
    assert tracker.find() == [magic]


def test_closed_pr_files_no_issue(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="closed")
    result = pr_review(
        meta.url,
        host_config=_host(host_config_writer, tmp_path),
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
    )
    assert (result.status, len(result.findings), result.issues) == ("ok", 2, {})
    assert open_tracker().find() == []


def test_file_issues_of_a_saved_review_once_the_pr_is_merged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="open")
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    out: dict[str, Any] = serialize_pr_outcome(
        pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": _Seats()},
            github_client=gh,
        )
    )
    run_id, kept = out["run_id"], out["findings"][1]
    assert f"agentkit review file-issues {run_id} " in out["issue_hint"]
    monkeypatch.setattr("agentkit.review._pr.issues.GhCliGitHubClient", lambda: gh)

    def _file(run: str, *finding_ids: str) -> tuple[int, str, str]:
        code = main(["file-issues", run, *finding_ids, "--host", str(host)])
        return code, *capsys.readouterr()

    assert "is open" in _file(run_id, kept["id"])[2]
    gh.pr = replace(meta, state="merged")
    for run, name in ((run_id, "I99"), ("no-such-run", kept["id"])):
        code, _, err = _file(run, name)
        assert (code, name in err or run in err) == (EXIT_USAGE_OR_ERROR, True)
    assert open_tracker().find() == []

    for _ in range(2):
        code, text, _ = _file(run_id, kept["id"])
        assert (code, json.loads(text)["issues"]) == (EXIT_OK, {kept["id"]: "i-1"})
    (issue,) = open_tracker().find()
    assert (issue.repo, issue.labels) == ("alice/demo", (kept["verdict"],))
    assert meta.url in issue.body

    with contextlib.closing(sqlite3.connect(tmp_path / "runs.sqlite")) as con, con:
        con.execute(
            "UPDATE review_run "
            "SET outcome_json = json_set(outcome_json, '$.status', 'partial')"
        )
    assert "no complete saved" in _file(run_id, kept["id"])[2]


def test_disabled_issue_module_skips_filing(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    config = tmp_path / ".agentkit" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"modules": {"issue": false}}\n', encoding="utf-8")

    meta = _make_pr(*_seed_pr_repo(git_repo))
    result = pr_review(
        meta.url,
        host_config=_host(host_config_writer, tmp_path),
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
    )
    assert (result.status, len(result.findings), result.issues) == ("ok", 2, {})
    assert result.issue_error is None
    assert open_tracker().find() == []


def test_malformed_module_config_preserves_findings_as_partial(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    config = tmp_path / ".agentkit" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text("{not json\n", encoding="utf-8")

    meta = _make_pr(*_seed_pr_repo(git_repo))
    result = pr_review(
        meta.url,
        host_config=_host(host_config_writer, tmp_path),
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
    )
    assert result.status == "partial"
    assert len(result.findings) == 2
    assert result.issues == {}
    assert result.issue_error is not None
    assert "config.json" in result.issue_error
    assert open_tracker().find() == []


def test_retry_files_the_rest_of_a_cached_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo))
    host = _host(host_config_writer, tmp_path)
    seats = _Seats()
    create = IssueFolder.create
    answers = [create, None]

    def _create_once(self: IssueFolder, **fields: Any) -> Any:
        if (answer := answers.pop(0)) is None:
            raise IssueError("owner is down")
        return answer(self, **fields)

    def _review() -> dict[str, Any]:
        result = pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
        )
        return serialize_pr_outcome(result)

    monkeypatch.setattr(IssueFolder, "create", _create_once)
    out = _review()
    assert (out["status"], out["issue_error"]) == ("partial", "owner is down")
    assert ["issue" in finding for finding in out["findings"]] == [True, False]
    assert "reminder" not in out

    monkeypatch.setattr(IssueFolder, "create", create)
    out = _review()
    assert (out["status"], out["issue_error"]) == ("ok", None)
    assert [finding["issue"] for finding in out["findings"]] == ["i-1", "i-2"]
    assert len(seats.finder_prompts) == 1


def test_issue_title_is_one_short_sentence_with_its_file() -> None:
    assert (
        format_issue_title("src/a.py:3-9", "Bad\tcast. More.\nEnd.") == "a.py: Bad cast"
    )
    assert format_issue_title("", "In a.py\nx") == "In a.py"
    long_title = format_issue_title("a.py:3", "word " * 40)
    assert len(long_title) <= 100
    assert long_title.endswith("...")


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
    meta = _make_pr(new_base_sha, head_sha)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)

    plugin = host_config_writer.write_plugin(
        "pr_cli_plug.py",
        "import json\n"
        "def run(req):\n"
        "    if 'Report only problems' in req.prompt:\n"
        '        return SeatResult(reply=\'{"issues": [{"location": "other.py:2", "problem": "Delta bug."}]}\')\n'
        "    items = [json.loads(l) for l in req.prompt.splitlines() if l.startswith('{\"id\":')]\n"
        '    return SeatResult(reply=json.dumps({"votes": [{"id": i["id"], "verdict": "nit", "reason": "ok"} for i in items]}))\n',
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
    command = ["pr", meta.url, "--since", mid_sha, "--host", str(host_path)]

    assert main([*command, "--repo", str(git_repo.path)]) == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "pr"
    assert out["reminder"] == "Review passed"
    assert out["pr"]["reviewed_base"] == mid_sha
    assert out["pr"]["reviewed_head"] == head_sha
    assert [finding["issue"] for finding in out["findings"]] == ["i-1"]

    def _down() -> None:
        raise IssueError("owner is down")

    monkeypatch.setattr("agentkit.review._pr.issues.open_tracker", _down)
    assert main([*command, "--repo", str(git_repo.path)]) == EXIT_PARTIAL
    assert "warning: findings not filed: owner is down" in capsys.readouterr().err

    for bad in (["pr", ""], ["pr", meta.url, "--since", ""]):
        assert main([*bad, "--host", str(host_path)]) == EXIT_USAGE_OR_ERROR
    with pytest.raises(InputError, match="invalid PR number"):
        pr_review("alice/demo#0", host_config=host_path, github_client=gh)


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
    host_path = _host(host_config_writer, tmp_path)
    meta = _make_pr(base_sha, head_sha, state="open")
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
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


def test_retitled_issue_is_not_filed_again_on_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo))
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()

    def _forbid_find(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("filing should not list the entire issue repository")

    with monkeypatch.context() as mp:
        mp.setattr(IssueFolder, "find", _forbid_find)
        first = pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=gh,
        )
        tracker = open_tracker()
        first_ids = list(first.issues.values())
        assert len(first_ids) == 2
        tracker.update(first_ids[0], title="Retitled open issue")
        tracker.update(first_ids[1], title="Retitled closed issue", state="closed")

        second = pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=gh,
        )
        assert second.issues == first.issues
        assert len(seats.finder_prompts) == 1
    assert [issue.id for issue in open_tracker().find(state=None)] == sorted(first_ids)


def test_falsy_explicit_tracker_is_used_when_issue_module_is_disabled(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    config = tmp_path / ".agentkit" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"modules": {"issue": false}}\n', encoding="utf-8")

    class _SizedFolder(IssueFolder):
        def __len__(self) -> int:
            return len(self.find(state=None))

    explicit = _SizedFolder(tmp_path / "explicit-issues")
    assert not explicit

    meta = _make_pr(*_seed_pr_repo(git_repo))
    result = execute_pr_review(
        meta.url,
        host_config=_host(host_config_writer, tmp_path),
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
        issue_tracker=explicit,
    )
    assert result.status == "ok"
    assert len(result.issues) == 2
    assert len(explicit) == 2
    assert open_tracker().find(state=None) == []


def test_calls_database_failure_still_emits_issue_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="open")
    bad_calls_db = tmp_path / "calls_dir"
    bad_calls_db.mkdir()
    host = host_config_writer(
        "calls_fail_host.toml",
        runs_database=tmp_path / "runs.sqlite",
        calls_database=bad_calls_db,
        limits={"staging_dir": tmp_path / "staging"},
        profiles={"finder": ("fake", "m-find"), "voter": ("fake", "m-vote")},
        panel={"finders": ["finder"], "voters": ["voter"], "classifier": "voter"},
        retries=(),
    )
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    result = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": _Seats()},
        github_client=gh,
    )
    assert result.archive_error is not None
    assert "calls_database" in result.archive_error
    assert result.issue_hint is not None
    assert f"agentkit review file-issues {result.run_id} " in result.issue_hint

    gh.pr = replace(meta, state="merged")
    monkeypatch.setattr("agentkit.review._pr.issues.GhCliGitHubClient", lambda: gh)
    finding_id = result.findings[0].finding.id
    code = main(["file-issues", result.run_id, finding_id, "--host", str(host)])
    assert code == EXIT_OK
    assert json.loads(capsys.readouterr().out)["issues"] == {finding_id: "i-1"}

    bad_runs_db = tmp_path / "runs_dir"
    bad_runs_db.mkdir()
    runs_fail_host = host_config_writer(
        "runs_fail_host.toml",
        runs_database=bad_runs_db,
        limits={"staging_dir": tmp_path / "staging"},
        profiles={"finder": ("fake", "m-find"), "voter": ("fake", "m-vote")},
        panel={"finders": ["finder"], "voters": ["voter"], "classifier": "voter"},
        retries=(),
    )
    no_hint = pr_review(
        meta.url,
        host_config=runs_fail_host,
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
    )
    assert no_hint.archive_error is not None
    assert no_hint.issue_hint is None


def test_file_issues_refuses_when_issue_module_is_disabled_or_malformed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="open")
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    result = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": _Seats()},
        github_client=gh,
    )
    finding_id = result.findings[0].finding.id
    gh.pr = replace(meta, state="merged")
    monkeypatch.setattr("agentkit.review._pr.issues.GhCliGitHubClient", lambda: gh)

    config = tmp_path / ".agentkit" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"modules": {"issue": false}}\n', encoding="utf-8")

    open_when_disabled = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": _Seats()},
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=meta),
    )
    assert open_when_disabled.issue_hint is None

    code = main(["file-issues", result.run_id, finding_id, "--host", str(host)])
    err = capsys.readouterr().err
    assert code == EXIT_USAGE_OR_ERROR
    assert "disabled" in err
    assert open_tracker().find(state=None) == []

    config.write_text("{not json\n", encoding="utf-8")
    code = main(["file-issues", result.run_id, finding_id, "--host", str(host)])
    err = capsys.readouterr().err
    assert code == EXIT_USAGE_OR_ERROR
    assert "config.json" in err
    assert open_tracker().find(state=None) == []


def test_switching_trackers_files_findings_instead_of_reusing_unrelated_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), number=12)
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()
    folder_a = tmp_path / "issues-a"
    folder_b = tmp_path / "issues-b"
    monkeypatch.setattr("agentkit._issue_tracker._open._base_dir", lambda *_: folder_a)

    first = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert list(first.issues.values()) == ["i-1", "i-2"]
    open_tracker().update("i-1", title="Retitled on tracker A", body="No PR link")

    tracker_b = IssueFolder(folder_b)
    tracker_b.create(
        repo=meta.repo_slug,
        title="Unrelated issue mentioning same PR",
        body=f"See {meta.url}",
    )
    tracker_b.create(
        repo=meta.repo_slug,
        title="Unrelated issue mentioning pull 123",
        body=f"See {meta.url}3",
    )
    monkeypatch.setattr("agentkit._issue_tracker._open._base_dir", lambda *_: folder_b)

    second = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert list(second.issues.values()) == ["i-3", "i-4"]
    assert len(tracker_b.find(state=None)) == 4
    assert len(seats.finder_prompts) == 1

    monkeypatch.setattr("agentkit._issue_tracker._open._base_dir", lambda *_: folder_a)
    back = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert back.issues == first.issues


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX token lock")
def test_switching_to_remote_tracker_files_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), number=12)
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()

    first = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert list(first.issues.values()) == ["i-1", "i-2"]

    remote_root = tmp_path / "remote-issues"
    tokens = tmp_path / "tokens.json"
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "store.json"))
    write_client_config(
        tmp_path / "store.json", "http://store.invalid", issue_token(tokens, "laptop")
    )
    server = IssueServer(("127.0.0.1", 0), root=remote_root, tokens_path=tokens)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    cfg = tmp_path / "issues" / "config.toml"
    try:
        remote_folder = IssueFolder(remote_root)
        remote_folder.create(
            repo=meta.repo_slug,
            title="Unrelated issue mentioning same PR",
            body=f"See {meta.url}",
        )
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(
            f'url = "http://127.0.0.1:{server.server_address[1]}"\n',
            encoding="utf-8",
        )

        second = pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=gh,
        )
        assert list(second.issues.values()) == ["i-2", "i-3"]
        assert len(remote_folder.find(state=None)) == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_edited_issue_body_without_pr_url_is_not_filed_again(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo))
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()

    first = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    tracker = open_tracker()
    first_ids = list(first.issues.values())
    tracker.update(first_ids[0], title="Rewritten open issue", body="No link here.")
    tracker.update(
        first_ids[1],
        title="Rewritten closed issue",
        body="Also no link.",
        state="closed",
    )

    second = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert second.issues == first.issues
    assert [issue.id for issue in tracker.find(state=None)] == sorted(first_ids)


def test_unwritable_runs_database_reports_archive_error_when_recording_filed_issues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="open")
    host = _host(host_config_writer, tmp_path)
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()

    saved = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    gh.pr = replace(meta, state="merged")
    monkeypatch.setattr("agentkit.review._pr.issues.GhCliGitHubClient", lambda: gh)

    def _readonly(*_args: Any, **_kwargs: Any) -> None:
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr("agentkit.review._pr.issues.record_filed_issues", _readonly)

    merged = pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    assert merged.status == "ok"
    assert len(merged.issues) == 2
    assert merged.archive_error is not None
    assert "runs_database" in merged.archive_error
    assert "readonly" in merged.archive_error

    finding_id = saved.findings[0].finding.id
    code = main(["file-issues", saved.run_id, finding_id, "--host", str(host)])
    captured = capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(captured.out)
    assert payload["issues"] == {finding_id: "i-1"}
    assert payload["archive_error"] is not None
    assert "runs_database" in payload["archive_error"]
    assert "warning: archive failed: runs_database:" in captured.err


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX non-root chmod test",
)
def test_readonly_runs_sqlite_file_reports_archive_error(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    meta = _make_pr(*_seed_pr_repo(git_repo), state="open")
    runs_dir = tmp_path / "runs-dir"
    runs_dir.mkdir()
    runs_db = runs_dir / "runs.sqlite"
    host = host_config_writer(
        "ro_host.toml",
        runs_database=runs_db,
        limits={"staging_dir": tmp_path / "staging"},
        profiles={"finder": ("fake", "m-find"), "voter": ("fake", "m-vote")},
        panel={"finders": ["finder"], "voters": ["voter"], "classifier": "voter"},
        retries=(),
    )
    gh = FakeGitHubClient(repo_path=git_repo.path, pr=meta)
    seats = _Seats()

    pr_review(
        meta.url,
        host_config=host,
        runner_override={"fake": seats},
        github_client=gh,
    )
    gh.pr = replace(meta, state="merged")

    with contextlib.closing(sqlite3.connect(runs_db)) as con:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")
    runs_db.chmod(0o444)
    runs_dir.chmod(0o555)
    try:
        merged = pr_review(
            meta.url,
            host_config=host,
            runner_override={"fake": seats},
            github_client=gh,
        )
        assert merged.status == "ok"
        assert len(merged.issues) == 2
        assert merged.archive_error is not None
        assert "runs_database" in merged.archive_error
    finally:
        runs_dir.chmod(0o755)
        runs_db.chmod(0o644)
