"""Find-dedupe-vote and classify workflow logic."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Literal

from agentkit.review import (
    ClassifyResult,
    Finding,
    JudgedFinding,
    ReviewResult,
    StepFailure,
    Vote,
)
from agentkit.review._config import (
    ClassifierSpec,
    CodeReviewSpec,
    HostConfig,
    SeatChain,
)
from agentkit.review._workflow.prompts import (
    _classify_prompt,
    _dedupe_prompt,
    _find_prompt,
    _vote_prompt,
)
from agentkit.review._workflow.replies import (
    _parse_classify,
    _parse_dedupe,
    _parse_find,
    _parse_vote,
)
from agentkit.review._workflow.seats import Ok, SeatReport, SeatRunner
from agentkit.review._workspace import FrozenWorkspace


def _combine_verdicts(
    ballots: Sequence[str],
    order: tuple[str, ...],
    abstain: str | None,
    quantile: float,
) -> str:
    """Pick the sorted non-abstain ballot at index floor(quantile * (N - 1)), mildest first, or return the abstain label when every ballot abstains."""
    ranks = sorted(order.index(b) for b in ballots if b != abstain)
    if not ranks:
        assert abstain is not None
        return abstain
    # repr() gives the decimal the config wrote, so the index is exact for any N.
    pick = math.floor(Fraction(repr(quantile)) * (len(ranks) - 1))
    return order[ranks[pick]]


def _resolve_reminder(
    status: str,
    findings: Sequence[JudgedFinding],
    spec: CodeReviewSpec,
    host: HostConfig,
) -> str | None:
    if status != "ok":
        return None
    if any(f.blocking for f in findings):
        candidates = (spec.fail_reminder, host.fail_reminder)
    else:
        candidates = (spec.pass_reminder, host.pass_reminder)
    for text in candidates:
        if text is not None:
            return text or None
    return None


def _seed_shuffle(items: list[tuple[str, str]], input_id: str) -> list[Finding]:
    seed = int.from_bytes(hashlib.sha256(input_id.encode("ascii")).digest()[:8], "big")
    rng = random.Random(seed)
    ordered = sorted(items)
    rng.shuffle(ordered)
    width = max(2, len(str(len(ordered))))
    return [
        Finding(
            id=f"I{i + 1:0{width}d}",
            location=loc,
            problem=prob,
        )
        for i, (loc, prob) in enumerate(ordered)
    ]


def _tally_classify_reports(
    slot_reports: Sequence[Sequence[SeatReport[tuple[str, str]]]],
    *,
    choice_order: Mapping[str, int],
    req_classifiers: int,
    stage: str = "classify",
    ballot_suffix: str = "",
) -> tuple[
    Literal["ok", "partial", "failed"],
    str | None,
    str,
    dict[str, str],
    list[StepFailure],
]:
    seat_counts = Counter(rep.seat.name for reps in slot_reports for rep in reps)
    ballots: dict[str, str] = {}
    reasons: dict[str, str] = {}
    failures: list[StepFailure] = []
    for idx, reps in enumerate(slot_reports, start=1):
        for rep in reps:
            base_key = (
                rep.seat.name
                if seat_counts[rep.seat.name] == 1
                else f"{rep.seat.name}#{idx}"
            )
            key = f"{base_key}{ballot_suffix}" if ballot_suffix else base_key
            if isinstance(rep.outcome, Ok):
                ch, rsn = rep.outcome.value
                ballots[key] = ch
                reasons[key] = rsn
            else:
                failures.append(StepFailure(stage, base_key, rep.outcome.error))
    if not ballots:
        reason = "; ".join(f"{f.seat}: {f.error}" for f in failures)
        return "failed", None, reason, ballots, failures
    counts = Counter(ballots.values())
    choice = min(counts, key=lambda c: (-counts[c], choice_order[c]))
    reason = next((reasons[s] for s, c in ballots.items() if c == choice), "")
    status: Literal["ok", "partial", "failed"] = (
        "ok" if len(ballots) >= req_classifiers else "partial"
    )
    return status, choice, reason, ballots, failures


def _choice_reminder(
    spec: ClassifierSpec, status: str, choice: str | None
) -> str | None:
    if status != "ok" or choice is None:
        return None
    for item in spec.choices:
        if item.name == choice:
            return item.reminder or None
    return None


def _run_classify(
    run_id: str,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    seats: SeatRunner,
    profiles: tuple[SeatChain, ...],
    min_classifiers: int | None = None,
    *,
    repo_slug: str | None = None,
    prompt: str | None = None,
    commits_mount: PurePosixPath | None = None,
) -> ClassifyResult:
    resolved_prompt = (
        prompt
        if prompt is not None
        else _classify_prompt(
            ws, spec, repo_slug=repo_slug, commits_mount=commits_mount
        )
    )
    allowed = {c.name for c in spec.choices}
    choice_order = {c.name: i for i, c in enumerate(spec.choices)}
    req_classifiers = len(profiles) if min_classifiers is None else min_classifiers

    reports = seats.ask_all(
        "classify", profiles, resolved_prompt, lambda s: _parse_classify(s, allowed)
    )
    status, choice, reason, ballots, failures = _tally_classify_reports(
        reports,
        choice_order=choice_order,
        req_classifiers=req_classifiers,
    )
    return ClassifyResult(
        run_id=run_id,
        command=spec.name,
        input_id=ws.input_id,
        status=status,
        choice=choice,
        reason=reason,
        ballots=MappingProxyType(ballots),
        step_failures=tuple(failures),
        call_ids=tuple(seats.call_ids),
        reminder=_choice_reminder(spec, status, choice),
    )


def _run_find_vote(
    run_id: str,
    spec: CodeReviewSpec,
    rules_text: str,
    ws: FrozenWorkspace,
    seats: SeatRunner,
    host: HostConfig,
) -> ReviewResult:
    find_p = _find_prompt(ws, rules_text)
    raw_items: list[tuple[str, str]] = []
    failures: list[StepFailure] = []
    ok_finders = 0
    panel = host.panel
    req_finders = len(panel.finders) if panel.min_finders is None else panel.min_finders
    req_voters = len(panel.voters) if panel.min_voters is None else panel.min_voters

    def _review_result(
        status: Literal["ok", "partial", "failed"],
        findings: tuple[JudgedFinding, ...] = (),
        dropped: tuple[JudgedFinding, ...] = (),
    ) -> ReviewResult:
        return ReviewResult(
            run_id=run_id,
            command="code-review",
            input_id=ws.input_id,
            status=status,
            findings=findings,
            dropped=dropped,
            step_failures=tuple(failures),
            call_ids=tuple(seats.call_ids),
            reminder=_resolve_reminder(status, findings, spec, host),
        )

    for slot_reps in seats.ask_all("find", panel.finders, find_p, _parse_find):
        for rep in slot_reps:
            if isinstance(rep.outcome, Ok):
                ok_finders += 1
                raw_items.extend(rep.outcome.value)
            else:
                failures.append(StepFailure("find", rep.seat.name, rep.outcome.error))

    if ok_finders == 0:
        return _review_result("failed")

    numbered = _seed_shuffle(raw_items, ws.input_id)
    if not numbered:
        return _review_result("ok" if ok_finders >= req_finders else "partial")

    by_id = {f.id: f for f in numbered}
    grouped: dict[str, list[Finding]] = {f.id: [] for f in numbered}
    dropped_ids: set[str] = set()
    dedupe_ok = ok_finders <= 1 or len(numbered) <= 1 or not panel.dedupers
    if not dedupe_ok:
        dp = _dedupe_prompt(ws, numbered)
        for rep in seats.ask_first(
            "dedupe", panel.dedupers, dp, lambda s: _parse_dedupe(s, by_id)
        ):
            if isinstance(rep.outcome, Ok):
                for keep, drops in rep.outcome.value:
                    grouped[keep] = [by_id[d] for d in drops]
                    dropped_ids.update(drops)
                dedupe_ok = True
            else:
                failures.append(StepFailure("dedupe", rep.seat.name, rep.outcome.error))

    kept = [f for f in numbered if f.id not in dropped_ids]
    expected_ids = {f.id for f in kept}
    allowed_verdicts = set(spec.verdicts)
    if spec.abstain_verdict is not None:
        allowed_verdicts.add(spec.abstain_verdict)
    vote_p = _vote_prompt(ws, rules_text, kept, spec)
    ballots_by_id: dict[str, list[Vote]] = {f.id: [] for f in kept}
    ok_voters = 0

    for slot_reps in seats.ask_all(
        "vote",
        panel.voters,
        vote_p,
        lambda s: _parse_vote(s, expected_ids, allowed_verdicts),
    ):
        for rep in slot_reps:
            if isinstance(rep.outcome, Ok):
                ok_voters += 1
                for fid, (verdict, reason) in rep.outcome.value.items():
                    ballots_by_id[fid].append(Vote(rep.seat.name, verdict, reason))
            else:
                failures.append(StepFailure("vote", rep.seat.name, rep.outcome.error))

    if ok_voters == 0:
        return _review_result("failed")

    quantile = (
        spec.vote_quantile
        if spec.vote_quantile is not None
        else host.panel.vote_quantile
    )
    filed: list[JudgedFinding] = []
    dropped_findings: list[JudgedFinding] = []
    for f in kept:
        vlist = tuple(ballots_by_id[f.id])
        final_v = _combine_verdicts(
            [v.verdict for v in vlist], spec.verdicts, spec.abstain_verdict, quantile
        )
        jf = JudgedFinding(
            finding=f,
            duplicates=tuple(grouped[f.id]),
            votes=vlist,
            verdict=final_v,
            blocking=final_v in spec.blocking,
        )
        if final_v in (spec.drop_verdict, spec.abstain_verdict):
            dropped_findings.append(jf)
        else:
            filed.append(jf)

    quorum_met = ok_finders >= req_finders and dedupe_ok and ok_voters >= req_voters
    return _review_result(
        "ok" if quorum_met else "partial", tuple(filed), tuple(dropped_findings)
    )
