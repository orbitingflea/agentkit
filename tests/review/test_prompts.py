"""Tests for prompt builders, rule ordering, attachment sections, and reply validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import (
    MAX_PROMPT_BYTES,
    Attachment,
    ConfigError,
    SeatRequest,
    classify,
    privacy_check,
    review,
)
from agentkit.review._config import DEFAULT_REVIEW_RULE, CodeReviewSpec
from agentkit.review._workflow.prompts import (
    _COMMIT_LINE_MAX_CHARS,
    _LIST_BYTES_CAP,
    _LISTED_COMMITS_CAP,
    _LISTED_PATHS_CAP,
    _build_change_block,
    _find_prompt,
    _vote_prompt,
    _with_retry_feedback,
)
from agentkit.review._workflow.replies import (
    _MAX_LOCATION_CHARS,
    _MAX_PROBLEM_CHARS,
    _parse_find,
    _parse_vote,
)
from agentkit.review._workspace import FrozenWorkspace


def _ws(
    *,
    loader: str = "files",
    commits: tuple[str, ...] = (),
    changed_paths: tuple[str, ...] = (),
) -> FrozenWorkspace:
    return FrozenWorkspace(
        Path("/nonexistent"),
        "git" if loader == "git" else "files",
        "x",
        {},
        None,
        None,
        None,
        commits,
        changed_paths,
        b"",
        {},
        {},
    )


def test_retry_feedback_stays_within_100kb_limit() -> None:
    retried = _with_retry_feedback(
        "x" * (MAX_PROMPT_BYTES - 200), "y" * 5000, "invalid JSON"
    )
    assert len(retried.encode("utf-8")) <= MAX_PROMPT_BYTES


def test_change_block_bounds_commits_and_paths() -> None:
    def _sec(block: str, hdr: str) -> tuple[str, list[str]]:
        body = block.split(f"### {hdr}\n\n", 1)[1].split("\n\n### ", 1)[0]
        return body, [ln for ln in body.splitlines() if ln.startswith("- ")]

    def _check_cap(block: str, hdr: str, lim: int, total: int, noun: str) -> None:
        sec, lines = _sec(block, hdr)
        assert 0 < len(lines) < lim
        assert len("\n".join(lines).encode("utf-8")) <= _LIST_BYTES_CAP
        assert f"(Showing first {len(lines)} of {total} {noun}.)" in sec

    long_c = f"{'a' * 40} {'s' * 500}"
    many_c = tuple(f"{i:040x} msg {i}" for i in range(_LISTED_COMMITS_CAP + 20))
    sec, lines = _sec(
        _build_change_block(_ws(loader="git", commits=(long_c, *many_c))),
        "Commits, oldest first",
    )
    assert len(lines) == _LISTED_COMMITS_CAP
    assert len(lines[0]) == 2 + _COMMIT_LINE_MAX_CHARS and lines[0].endswith("...")
    assert f"(Showing first {_LISTED_COMMITS_CAP} of {len(many_c) + 1} commits.)" in sec

    heavy = tuple(f"{i:040x} {'x' * 300}" for i in range(_LISTED_COMMITS_CAP))
    _check_cap(
        _build_change_block(_ws(loader="git", commits=heavy)),
        "Commits, oldest first",
        _LISTED_COMMITS_CAP,
        len(heavy),
        "commits",
    )

    short_p = tuple(f"f{i}.py" for i in range(_LISTED_PATHS_CAP + 10))
    assert (
        f"(Showing first {_LISTED_PATHS_CAP} of {len(short_p)} paths.)"
        in _build_change_block(_ws(changed_paths=short_p))
    )

    long_p = tuple(f"{'d' * 250}/{i}.py" for i in range(100))
    _check_cap(
        _build_change_block(_ws(changed_paths=long_p)), "Files", 100, 100, "paths"
    )

    huge = _ws(loader="git", commits=heavy * 20, changed_paths=("p" * 20_000,))
    assert "(Showing first 0 of 1 paths.)" in _build_change_block(huge)
    assert len(_find_prompt(huge, "").encode("utf-8")) < MAX_PROMPT_BYTES


def test_change_block_keeps_the_approved_tool_wording() -> None:
    assert (
        "Your tools are read-only; inspect code statically and do not run tests."
        " `/code` is a git repository. `HEAD` holds the base before the change, and the"
        " change is staged in the index. Use the read-only git diff tool to inspect the"
        " staged diff against `HEAD`. Write any file location as `<path>:<line>`"
        " relative to `/code`.\n"
    ) in _build_change_block(_ws(loader="git"))
    assert (
        "Your tools are read-only; inspect code statically and do not run tests."
        " `/code` holds a frozen read-only copy of the files under review. Write any"
        " file location as `<path>:<line>` relative to `/code`.\n"
    ) in _build_change_block(_ws())


def test_parse_find_bounds_finding_lengths(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    def _issue(loc: str, prob: str) -> str:
        return json.dumps({"issues": [{"location": loc, "problem": prob}]})

    ok_loc, ok_prob = "l" * _MAX_LOCATION_CHARS, "p" * _MAX_PROBLEM_CHARS
    assert _parse_find(_issue(f" {ok_loc} ", f"\n{ok_prob}\t")) == [(ok_loc, ok_prob)]
    with pytest.raises(ValueError, match=r"issues\[0\]\.location exceeds"):
        _parse_find(_issue("l" * (_MAX_LOCATION_CHARS + 1), "p"))
    with pytest.raises(ValueError, match=r"issues\[0\]\.problem exceeds"):
        _parse_find(_issue("a.py:1", "p" * (_MAX_PROBLEM_CHARS + 1)))

    git_repo.seed_sample()
    git_repo.commit("long " + "z" * 500, files={"hello.py": "def f():\n    return 3\n"})
    find_prompts: list[str] = []

    def find_reply(req: SeatRequest) -> dict[str, object]:
        find_prompts.append(req.prompt)
        prob = (
            "x" * (_MAX_PROBLEM_CHARS + 5)
            if req.seat.name == "a" and req.attempt == 1
            else "concise"
        )
        return {"issues": [{"location": "hello.py:1", "problem": prob}]}

    runner = scripted_runner(
        by_stage={
            "find": find_reply,
            "dedupe": {"duplicates": [{"keep": "I01", "drop": ["I02"]}]},
            "vote": {"votes": [{"id": "I01", "verdict": "nit", "reason": "ok"}]},
        }
    )
    res = review(
        git_repo.target(),
        host_config=host_config_writer.sample(),
        runner_override=runner.override(),
    )
    assert res.status == "ok"
    assert any(f"exceeds {_MAX_PROBLEM_CHARS} characters" in p for p in find_prompts)
    assert all("z" * 300 not in p for p in find_prompts)


def test_review_md_only_and_classifier_without_rules(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    host_toml, target = host_config_writer.sample(), git_repo.target()
    git_repo.checkout("main")
    git_repo.commit(
        "review_md only",
        files={
            "REVIEW.md": "DEFAULT_REVIEW_MD_MARKER\n",
            "agentkit.review.toml": (
                "[code_review]\n"
                '[classifiers.plain]\nquestion = "Ship?"\n'
                'choices = [{name = "yes", meaning = "ok"}, {name = "no", meaning = "hold"}]\n'
            ),
        },
    )

    r1 = scripted_runner(by_stage={"find": {"issues": []}})
    review(target, host_config=host_toml, runner_override=r1.override())
    assert r1.prompts and all(
        p.index(DEFAULT_REVIEW_RULE) < p.index("DEFAULT_REVIEW_MD_MARKER")
        for p in r1.prompts
    )

    r2 = scripted_runner(by_stage={"classify": {"choice": "yes", "reason": "ok"}})
    classify("plain", target, host_config=host_toml, runner_override=r2.override())
    assert r2.prompts and "## Rules" not in r2.prompts[0]

    git_repo.commit(
        "disable review.md",
        files={"agentkit.review.toml": "[code_review]\nreview_md = false\n"},
    )
    r3 = scripted_runner(by_stage={"find": {"issues": []}})
    review(target, host_config=host_toml, runner_override=r3.override())
    assert r3.prompts and all(
        "DEFAULT_REVIEW_MD_MARKER" not in p and DEFAULT_REVIEW_RULE in p
        for p in r3.prompts
    )


def test_extra_rules_ordering_default_rule_and_oversized_review_md(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    git_repo.seed_sample()
    extra = tmp_path / "host_extra.md"
    extra.write_text("HOST_EXTRA_LAST\n", encoding="utf-8")
    host_toml = host_config_writer.sample()
    host_ex = host_config_writer.sample("host_extra.toml", extra_rules=[extra])
    target = git_repo.target()
    git_repo.checkout("main")
    d = DEFAULT_REVIEW_RULE
    cases: tuple[tuple[dict[str, str], Path, tuple[str, ...], tuple[str, ...]], ...] = (
        (
            {"REVIEW.md": "REPO_GUIDE_MIDDLE\n"},
            host_ex,
            ("No bugs.", "REPO_GUIDE_MIDDLE", "HOST_EXTRA_LAST"),
            (d,),
        ),
        (
            {"agentkit.review.toml": "[code_review]\n"},
            host_ex,
            (d, "REPO_GUIDE_MIDDLE", "HOST_EXTRA_LAST"),
            (),
        ),
        (
            {"agentkit.review.toml": "[code_review]\nreview_md = false\n"},
            host_ex,
            (d, "HOST_EXTRA_LAST"),
            (),
        ),
        (
            {"REVIEW.md": "x" * 25_000, "agentkit.review.toml": "[code_review]\n"},
            host_toml,
            (d, "omitted"),
            (),
        ),
    )
    for idx, (files, cfg, ordered, absent) in enumerate(cases):
        git_repo.commit(f"case {idx}", files=files)
        r = scripted_runner(by_stage={"find": {"issues": []}})
        review(target, host_config=cfg, runner_override=r.override())
        p = r.prompts[0]
        pos = [p.index(m) for m in ordered]
        assert pos == sorted(pos) and all(m not in p for m in absent)

    monkeypatch.setenv("HOME", "")
    with pytest.raises(ConfigError, match="HOME is empty"):
        review(target)
    monkeypatch.setenv("HOME", ".")
    with pytest.raises(ConfigError, match="absolute path"):
        privacy_check(target)


@pytest.mark.parametrize(
    "entry",
    [
        {"id": "I01", "verdict": "nit"},
        {"id": "I01", "verdict": "nit", "reason": ""},
        {"id": "I01", "verdict": "nit", "reason": " \n\t"},
        {"id": "I01", "verdict": "nit", "reason": 3},
    ],
)
def test_parse_vote_requires_non_blank_reason(entry: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"votes\[0\]\.reason"):
        _parse_vote(json.dumps({"votes": [entry]}), {"I01"}, {"nit"})


def test_parse_vote_lists_labels_when_abstain_is_disabled(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample(
        git_repo.SAMPLE_PROJECT.replace("vote_quantile = 0", "abstain_verdict = false")
    )
    vote_prompts: list[str] = []

    def vote_reply(req: SeatRequest) -> dict[str, object]:
        vote_prompts.append(req.prompt)
        verdict = "unsure" if req.attempt == 1 else "nit"
        return {
            "votes": [
                {"id": obj["id"], "verdict": verdict, "reason": "r"}
                for obj in scripted_runner.finding_lines(req.prompt)
            ]
        }

    runner = scripted_runner(
        by_stage={
            "find": {"issues": [{"location": "hello.py:1", "problem": "p"}]},
            "dedupe": {"duplicates": []},
            "vote": vote_reply,
        }
    )
    res = review(
        git_repo.target(),
        host_config=host_config_writer.sample(),
        runner_override=runner.override(),
    )
    assert res.status == "ok" and [f.verdict for f in res.findings] == ["nit", "nit"]
    retries = [p for p in vote_prompts if "Previous reply rejected" in p]
    assert retries and all("['drop', 'important', 'nit']" in p for p in retries)
    assert "\n- `" not in vote_prompts[0] and "`unsure`" not in vote_prompts[0]


@pytest.mark.parametrize(
    "custom",
    [
        CodeReviewSpec(blocking=frozenset({"nit", "important"})),
        CodeReviewSpec(abstain_verdict=None),
        CodeReviewSpec(abstain_verdict="skip"),
        CodeReviewSpec(verdicts=("unsure", "nit", "important"), abstain_verdict=None),
        CodeReviewSpec(verdicts=("not_real", "nit", "important")),
    ],
)
def test_vote_prompt_explains_labels_only_for_the_default_scheme(
    custom: CodeReviewSpec,
) -> None:
    ws = _ws()
    default = _vote_prompt(ws, "", [], CodeReviewSpec())
    for label in ("not_real", "pre_existing", "nit", "important", "unsure"):
        assert f"\n- `{label}`: " in default
    assert "\n- `" not in _vote_prompt(ws, "", [], custom)


def test_inspected_and_reference_attachments_prompt_sections(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    host_toml, target = host_config_writer.sample(), git_repo.target()
    body_f, ev_f = tmp_path / "pr-body.md", tmp_path / "evidence.log"
    body_f.write_text("Published PR body\n", encoding="utf-8")
    ev_f.write_text("local host log\n", encoding="utf-8")
    insp_hdr, ref_hdr = "### Inspected attachments", "### Reference attachments"
    body_line = '"pr-body.md": "/attachments/pr-body.md"'
    ev_line = '"evidence": "/attachments/evidence"'

    def _priv_prompt(atts: dict[str, Any]) -> str:
        r = scripted_runner({"choice": "clean", "reason": "ok"})
        res = privacy_check(
            target,
            host_config=host_toml,
            attachments=atts,
            runner_override=r.override(),
        )
        assert res.status == "ok" and len(r.prompts) == 1
        return r.prompts[0]

    for atts, present, absent in (
        ({}, (), (insp_hdr, ref_hdr)),
        ({"evidence": ev_f}, (ref_hdr, ev_line), (insp_hdr,)),
        (
            {"pr-body.md": Attachment(body_f, inspect=True)},
            (insp_hdr, body_line, "Check these paths against Rules alongside `/code`."),
            (ref_hdr,),
        ),
    ):
        p = _priv_prompt(atts)
        assert all(s in p for s in present) and all(s not in p for s in absent)

    both = _priv_prompt(
        {
            "pr-body.md": Attachment(body_f, inspect=True),
            "pr-title": Attachment("feat: add check", inspect=True),
            "evidence": ev_f,
        }
    )
    i_idx, r_idx = both.index(insp_hdr), both.index(ref_hdr)
    assert i_idx < r_idx
    insp_sec, ref_sec = both[i_idx:r_idx], both[r_idx:]
    assert body_line in insp_sec and '"pr-title": "/attachments/pr-title"' in insp_sec
    assert "evidence" not in insp_sec and ev_line in ref_sec
    assert "pr-body.md" not in ref_sec

    rev_r = scripted_runner(
        by_stage={
            "find": lambda req: (
                {"issues": [{"location": "/attachments/pr-body.md:1", "problem": "m"}]}
                if req.seat.name == "a"
                else {"issues": []}
            ),
            "vote": {"votes": [{"id": "I01", "verdict": "nit", "reason": "minor"}]},
        }
    )
    rev_res = review(
        target,
        host_config=host_toml,
        attachments={
            "pr-body.md": Attachment(body_f, inspect=True),
            "evidence": ev_f,
        },
        runner_override=rev_r.override(),
    )
    assert rev_res.status == "ok" and rev_r.prompts
    assert all(insp_hdr in p and ref_hdr in p for p in rev_r.prompts)
