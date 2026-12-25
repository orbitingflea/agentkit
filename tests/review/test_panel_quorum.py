"""Tests for [panel] seat quorum (min_*) and ordered fallback dedupers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import ConfigError, SeatRequest, SeatResult, review
from agentkit.review._cli import EXIT_FAILED, EXIT_OK, EXIT_PARTIAL, main
from agentkit.review._config import load_host_config


def _host(tmp_path: Path, panel_lines: str, runner_src: str = "") -> Path:
    plug = tmp_path / "plug.py"
    plug.write_text(
        runner_src or "def call(req):\n    raise AssertionError\n", encoding="utf-8"
    )
    host = tmp_path / "host.toml"
    host.write_text(
        'runs_database = false\ncalls_database = false\npass_reminder = "host pass"\n'
        'fail_reminder = "host fail"\n[limits]\nstaging_dir = "/tmp"\n[retries]\nwaits_seconds = []\n'
        f'[runners.p]\nfile = "{plug}"\nfunc = "call"\n'
        + "".join(f'[profiles.{n}]\nrunner = "p"\nmodel = "m"\n' for n in "abc")
        + "[panel]\n"
        + panel_lines,
        encoding="utf-8",
    )
    return host


@pytest.mark.parametrize(
    ("panel_lines", "dedupers", "mins"),
    [
        pytest.param('dedupers = ["b", "a"]\n', ("b", "a"), (None,) * 3, id="list"),
        pytest.param('deduper = "c"\n', ("c",), (None,) * 3, id="single"),
        pytest.param("", (), (None,) * 3, id="none"),
        pytest.param(
            'finders = ["a", "b", "c"]\nvoters = ["a", "b"]\nclassifiers = ["a"]\n'
            "min_finders = 2\nmin_voters = 2\nmin_classifiers = 1\n",
            (),
            (2, 2, 1),
            id="mins",
        ),
    ],
)
def test_panel_dedupers_and_min_counts_load(
    tmp_path: Path,
    panel_lines: str,
    dedupers: tuple[str, ...],
    mins: tuple[int | None, ...],
) -> None:
    panel = load_host_config(_host(tmp_path, panel_lines)).panel
    assert tuple(s.name for s in panel.dedupers) == dedupers
    assert (panel.min_finders, panel.min_voters, panel.min_classifiers) == mins


@pytest.mark.parametrize(
    ("panel_lines", "match"),
    [
        ("dedupers = []\n", r"panel\.dedupers"),
        ('dedupers = ["a", "zz"]\n', r"panel\.dedupers\[1\]: unknown profile"),
        ('dedupers = "a"\n', r"panel\.dedupers"),
        ('deduper = "a"\ndedupers = ["b"]\n', "either deduper or dedupers"),
        *(
            (f'{seats} = ["a", "b"]\nmin_{seats} = {bad}\n', rf"panel\.min_{seats}")
            for seats in ("finders", "voters", "classifiers")
            for bad in ("0", "-1", "true", "1.5", '"2"', "3")
        ),
        *(
            (f"min_{seats} = 1\n", rf"panel\.min_{seats}: 1 exceeds the 0")
            for seats in ("finders", "voters", "classifiers")
        ),
    ],
)
def test_panel_dedupers_and_min_counts_reject_bad_values(
    tmp_path: Path, panel_lines: str, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        load_host_config(_host(tmp_path, panel_lines))


_REVIEW_RUNNER = """import json
from agentkit.review import SeatResult
FAIL = {fail!r}
ISSUES = {issues!r}
def call(req):
    p = req.prompt
    if "Report only problems" in p:
        stage = "find"
    elif "Group duplicate findings" in p:
        stage = "dedupe"
    else:
        stage = "vote"
    if req.seat.name in FAIL.get(stage, ""):
        return SeatResult(error_kind="cli_exit_nonzero", error_message="boom")
    if stage == "find":
        issue = {{"location": "hello.py:1", "problem": "x changed"}}
        return SeatResult(reply=json.dumps({{"issues": [issue] if ISSUES else []}}))
    if stage == "dedupe":
        drop = [i for i in ("I02", "I03") if f'"{{i}}"' in p]
        return SeatResult(reply=json.dumps({{"duplicates": [{{"keep": "I01", "drop": drop}}]}}))
    ids = [i for i in ("I01", "I02", "I03") if f'"{{i}}"' in p]
    votes = [{{"id": i, "verdict": "nit", "reason": "r"}} for i in ids]
    return SeatResult(reply=json.dumps({{"votes": votes}}))
"""

_FULL_PANEL = 'finders = ["a", "b", "c"]\nvoters = ["a", "b", "c"]\n'
_QUORUM = _FULL_PANEL + 'min_finders = 2\nmin_voters = 2\ndedupers = ["a", "b"]\n'


def _review_cli(
    tmp_path: Path,
    git_repo: Any,
    capsys: pytest.CaptureFixture[str],
    panel_lines: str,
    fail: dict[str, str],
    issues: bool = True,
) -> tuple[int, dict[str, object]]:
    src = _REVIEW_RUNNER.format(fail=fail, issues=issues)
    host = _host(tmp_path, panel_lines, src)
    repo = git_repo.seed_sample()
    capsys.readouterr()
    rc = main(
        [
            "code-review",
            "--repo",
            str(repo),
            "--base",
            "main",
            "--head",
            "feat",
            "--host",
            str(host),
        ]
    )
    return rc, json.loads(capsys.readouterr().out)


def _failed(out: dict[str, object]) -> list[tuple[object, object]]:
    sf = out["step_failures"]
    assert isinstance(sf, list)
    return sorted((f["stage"], f["seat"]) for f in sf)


def test_quorum_met_despite_one_seat_failing_every_stage(
    tmp_path: Path, git_repo: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _review_cli(
        tmp_path, git_repo, capsys, _QUORUM, {"find": "a", "dedupe": "a", "vote": "a"}
    )
    assert (rc, out["status"]) == (EXIT_OK, "ok")
    findings = out["findings"]
    assert isinstance(findings, list) and len(findings) == 1
    assert findings[0]["duplicates"] == ["I02"]
    assert sorted(v["seat"] for v in findings[0]["votes"]) == ["b", "c"]
    assert _failed(out) == [("dedupe", "a"), ("find", "a"), ("vote", "a")]
    assert out["reminder"] == "host pass"


def test_quorum_met_with_zero_findings_emits_pass_reminder(
    tmp_path: Path, git_repo: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _review_cli(
        tmp_path, git_repo, capsys, _QUORUM, {"find": "a"}, issues=False
    )
    assert (rc, out["status"], out["findings"]) == (EXIT_OK, "ok", [])
    assert _failed(out) == [("find", "a")]
    assert out["reminder"] == "host pass"


@pytest.mark.parametrize(
    ("panel_lines", "fail", "issues"),
    [
        pytest.param(_QUORUM, {"find": "ab"}, True, id="finders-below-min"),
        pytest.param(_QUORUM, {"find": "ab"}, False, id="finders-below-min-empty"),
        pytest.param(_QUORUM, {"vote": "ab"}, True, id="voters-below-min"),
        pytest.param(_QUORUM, {"dedupe": "ab"}, True, id="all-dedupers-fail"),
        pytest.param(_FULL_PANEL, {"find": "a"}, True, id="default-min-is-all"),
        pytest.param(
            _FULL_PANEL + 'deduper = "a"\n', {"dedupe": "a"}, True, id="one-deduper"
        ),
    ],
)
def test_quorum_missed_is_partial_without_reminder(
    tmp_path: Path,
    git_repo: Any,
    capsys: pytest.CaptureFixture[str],
    panel_lines: str,
    fail: dict[str, str],
    issues: bool,
) -> None:
    rc, out = _review_cli(tmp_path, git_repo, capsys, panel_lines, fail, issues)
    assert (rc, out["status"]) == (EXIT_PARTIAL, "partial")
    assert "reminder" not in out
    assert _failed(out) == sorted((st, s) for st, seats in fail.items() for s in seats)


@pytest.mark.parametrize(
    ("min_line", "failing", "expected_rc", "expected_status"),
    [
        pytest.param("min_classifiers = 2\n", "a", EXIT_OK, "ok", id="met"),
        pytest.param("min_classifiers = 2\n", "ab", EXIT_PARTIAL, "partial", id="miss"),
        pytest.param("", "a", EXIT_PARTIAL, "partial", id="default-all"),
    ],
)
def test_classify_quorum(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    min_line: str,
    failing: str,
    expected_rc: int,
    expected_status: str,
) -> None:
    src = (
        "from agentkit.review import SeatResult\n"
        "def call(req):\n"
        f"    if req.seat.name in {failing!r}:\n"
        "        return SeatResult(error_kind='model_busy', error_message='down')\n"
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "fine"}\')\n'
    )
    host = _host(tmp_path, 'classifiers = ["a", "b", "c"]\n' + min_line, src)
    folder = tmp_path / "target"
    folder.mkdir()
    (folder / "a.txt").write_text("ok\n", encoding="utf-8")
    capsys.readouterr()
    rc = main(["privacy-check", "--path", str(folder), "--host", str(host)])
    out = json.loads(capsys.readouterr().out)
    assert (rc, out["status"], out["choice"]) == (
        expected_rc,
        expected_status,
        "clean",
    )
    assert sorted(f["seat"] for f in out["step_failures"]) == list(failing)


@pytest.mark.parametrize(
    ("panel", "fail_find", "expected_failures"),
    [
        pytest.param(
            {"finders": ["a"], "dedupers": ["a", "b"], "voters": ["a"]},
            set(),
            [],
            id="single-configured-finder",
        ),
        pytest.param(
            {
                "finders": ["a", "b"],
                "min_finders": 1,
                "dedupers": ["a", "b"],
                "voters": ["a"],
            },
            {"a"},
            [("find", "a")],
            id="single-succeeding-finder",
        ),
    ],
)
def test_dedupe_skipped_when_at_most_one_finder_succeeds(
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
    panel: dict[str, object],
    fail_find: set[str],
    expected_failures: list[tuple[str, str]],
) -> None:
    git_repo.seed_sample()
    host_toml = host_config_writer.sample(panel=panel, retries=())
    dedupe_called = False

    def find_reply(req: SeatRequest) -> SeatResult | dict[str, object]:
        if req.seat.name in fail_find:
            return SeatResult(error_kind="cli_exit_nonzero", error_message="boom")
        return {
            "issues": [
                {"location": "hello.py:1", "problem": "first"},
                {"location": "hello.py:2", "problem": "second"},
            ]
        }

    def dedupe_reply(_req: SeatRequest) -> dict[str, object]:
        nonlocal dedupe_called
        dedupe_called = True
        return {"duplicates": []}

    def vote_reply(req: SeatRequest) -> dict[str, object]:
        votes = [
            {"id": item["id"], "verdict": "nit", "reason": "ok"}
            for item in scripted_runner.finding_lines(req.prompt)
        ]
        return {"votes": votes}

    runner = scripted_runner(
        by_stage={"find": find_reply, "dedupe": dedupe_reply, "vote": vote_reply}
    )
    res = review(
        git_repo.target(), host_config=host_toml, runner_override=runner.override()
    )
    assert res.status == "ok"
    assert not dedupe_called
    assert len(res.findings) == 2
    assert [(f.stage, f.seat) for f in res.step_failures] == expected_failures


def test_panel_fallback_chains_load_and_validate(tmp_path: Path) -> None:
    cfg = load_host_config(
        _host(
            tmp_path,
            'finders = [["a", "b"], "c"]\n'
            'voters = [["b", "a"]]\n'
            'classifiers = [["a", "b", "c"]]\n'
            "min_finders = 2\n"
            "min_voters = 1\n"
            "min_classifiers = 1\n",
        )
    )
    assert tuple(tuple(s.name for s in chain) for chain in cfg.panel.finders) == (
        ("a", "b"),
        ("c",),
    )
    assert tuple(tuple(s.name for s in chain) for chain in cfg.panel.voters) == (
        ("b", "a"),
    )
    assert tuple(tuple(s.name for s in chain) for chain in cfg.panel.classifiers) == (
        ("a", "b", "c"),
    )
    assert tuple(
        s.name
        for s in cfg.pr_publish.effective_redactors(
            cfg.panel.dedupers, cfg.panel.finders
        )
    ) == ("a", "b")


@pytest.mark.parametrize(
    ("panel_lines", "match"),
    [
        ("finders = [[]]\n", r"panel\.finders\[0\]: must not be empty"),
        (
            'finders = [["a", "a"]]\n',
            r"panel\.finders\[0\]: duplicate profile 'a' in fallback chain",
        ),
        (
            'finders = [["a", "zz"]]\n',
            r"panel\.finders\[0\]\[1\]: unknown profile 'zz'",
        ),
        ("voters = [[123]]\n", r"panel\.voters\[0\]: expected list of strings"),
        (
            'classifiers = [[["a"]]]\n',
            r"panel\.classifiers\[0\]: expected list of strings",
        ),
        (
            'finders = [["a", "b"]]\nmin_finders = 2\n',
            r"panel\.min_finders: 2 exceeds the 1 seat\(s\)",
        ),
        (
            'voters = [["a", "b"]]\nmin_voters = 2\n',
            r"panel\.min_voters: 2 exceeds the 1 seat\(s\)",
        ),
        (
            'classifiers = [["a", "b"]]\nmin_classifiers = 2\n',
            r"panel\.min_classifiers: 2 exceeds the 1 seat\(s\)",
        ),
    ],
)
def test_panel_fallback_chains_reject_invalid_values(
    tmp_path: Path, panel_lines: str, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        load_host_config(_host(tmp_path, panel_lines))


def test_finder_and_voter_fallback_chains_skip_unused_and_recover_on_failure(
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    git_repo.seed_sample()
    host_toml = host_config_writer.sample(
        panel={
            "finders": [["a", "b"]],
            "dedupers": ["a", "b"],
            "voters": [["a", "b"]],
            "min_finders": 1,
            "min_voters": 1,
        },
        retries=(),
    )

    seen_calls: list[tuple[str, str]] = []
    dedupe_called = False

    def ok_find(req: SeatRequest) -> dict[str, object]:
        seen_calls.append(("find", req.seat.name))
        return {"issues": [{"location": "hello.py:1", "problem": "issue from a"}]}

    def ok_dedupe(_req: SeatRequest) -> dict[str, object]:
        nonlocal dedupe_called
        dedupe_called = True
        return {"duplicates": []}

    def ok_vote(req: SeatRequest) -> dict[str, object]:
        seen_calls.append(("vote", req.seat.name))
        votes = [
            {"id": item["id"], "verdict": "nit", "reason": "ok"}
            for item in scripted_runner.finding_lines(req.prompt)
        ]
        return {"votes": votes}

    res_primary = review(
        git_repo.target(),
        host_config=host_toml,
        runner_override=scripted_runner(
            by_stage={"find": ok_find, "dedupe": ok_dedupe, "vote": ok_vote}
        ).override(),
    )
    assert res_primary.status == "ok"
    assert seen_calls == [("find", "a"), ("vote", "a")]
    assert not dedupe_called
    assert res_primary.step_failures == ()

    fallback_calls: list[tuple[str, str]] = []

    def fail_a_find(req: SeatRequest) -> SeatResult | dict[str, object]:
        fallback_calls.append(("find", req.seat.name))
        if req.seat.name == "a":
            return SeatResult(error_kind="quota_exhausted", error_message="no quota")
        return {
            "issues": [
                {"location": "hello.py:1", "problem": "from b 1"},
                {"location": "hello.py:2", "problem": "from b 2"},
            ]
        }

    def fail_a_vote(req: SeatRequest) -> SeatResult | dict[str, object]:
        fallback_calls.append(("vote", req.seat.name))
        if req.seat.name == "a":
            return SeatResult(error_kind="model_busy", error_message="busy")
        votes = [
            {"id": item["id"], "verdict": "important", "reason": "confirmed"}
            for item in scripted_runner.finding_lines(req.prompt)
        ]
        return {"votes": votes}

    res_fallback = review(
        git_repo.target(),
        host_config=host_toml,
        runner_override=scripted_runner(
            by_stage={"find": fail_a_find, "dedupe": ok_dedupe, "vote": fail_a_vote}
        ).override(),
    )
    assert res_fallback.status == "ok"
    assert not dedupe_called
    assert fallback_calls == [
        ("find", "a"),
        ("find", "b"),
        ("vote", "a"),
        ("vote", "b"),
    ]
    assert [(f.stage, f.seat) for f in res_fallback.step_failures] == [
        ("find", "a"),
        ("vote", "a"),
    ]
    assert len(res_fallback.findings) == 2
    assert all(
        [v.seat for v in finding.votes] == ["b"] for finding in res_fallback.findings
    )


def test_finder_fallback_chain_exhausted_fails_loud(
    tmp_path: Path, git_repo: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _review_cli(
        tmp_path,
        git_repo,
        capsys,
        'finders = [["a", "b"]]\nvoters = ["c"]\n',
        {"find": "ab"},
    )
    assert (rc, out["status"]) == (EXIT_FAILED, "failed")
    assert _failed(out) == [("find", "a"), ("find", "b")]


def test_multi_slot_finder_fallback_runs_dedupe(
    tmp_path: Path, git_repo: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _review_cli(
        tmp_path,
        git_repo,
        capsys,
        'finders = [["a", "b"], "c"]\ndedupers = ["b"]\nvoters = ["c"]\n',
        {"find": "a"},
    )
    assert (rc, out["status"]) == (EXIT_OK, "ok")
    assert _failed(out) == [("find", "a")]
    findings = out["findings"]
    assert isinstance(findings, list) and len(findings) == 1
    assert findings[0]["duplicates"] == ["I02"]


def test_classifier_fallback_chain_and_duplicate_target_disambiguation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = (
        "from agentkit.review import SeatResult\n"
        "def call(req):\n"
        "    if req.seat.name in ('a', 'c'):\n"
        "        return SeatResult(error_kind='quota_exhausted', error_message='out')\n"
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n'
    )
    host = _host(tmp_path, 'classifiers = [["a", "b"], ["c", "b"]]\n', src)
    folder = tmp_path / "target"
    folder.mkdir()
    (folder / "a.txt").write_text("ok\n", encoding="utf-8")
    capsys.readouterr()
    rc = main(["privacy-check", "--path", str(folder), "--host", str(host)])
    out = json.loads(capsys.readouterr().out)
    assert (rc, out["status"], out["choice"]) == (EXIT_OK, "ok", "clean")
    assert out["ballots"] == {"b#1": "clean", "b#2": "clean"}
    assert sorted(f["seat"] for f in out["step_failures"]) == ["a", "c"]
