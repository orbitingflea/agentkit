"""Regression and equivalence tests for `agentkit.chat._repost_guard`."""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from typing import Literal

import pytest

import agentkit.chat._repost_guard as repost_guard
from agentkit.chat._repost_guard import (
    CONTAINMENT_DICE_FLOOR,
    CONTAINMENT_THRESHOLD,
    DICE_THRESHOLD,
    MIN_NEW_EFFECTIVE_LEN,
    MIN_PREV_EFFECTIVE_LEN,
    find_repost_match,
    recent_agent_records,
    select_last_agent_record,
)
from agentkit.chat._repost_guard import (
    _effective_length as orig_effective_length,
)
from agentkit.chat._repost_guard import (
    _shingles as orig_shingles,
)
from agentkit.chat._types import Message

_REF_MENTION_RE = re.compile(r"<@!?\d+>|@_?\*\*[^*\r\n]+\*\*")
_REF_WS_RE = re.compile(r"\s+")


def _msg(
    msg_id: str,
    text: str,
    *,
    role: Literal["agent", "user"] = "agent",
    author_id: str | None = "s1",
    reply_to: str = "",
    files: tuple[str, ...] = (),
) -> Message:
    return Message(
        id=msg_id,
        role=role,
        text=text,
        ts="2026-12-26T00:00:00Z",
        reply_to=reply_to,
        files=files,
        author_id=author_id,
    )


def _ref_normalize(text: str) -> str:
    return (
        _REF_WS_RE.sub(" ", _REF_MENTION_RE.sub("", text)).strip().casefold()[:20_000]
    )


def _ref_effective_length(normalized: str) -> int:
    total = 0
    for ch in normalized:
        code = ord(ch)
        if (
            (0x4E00 <= code <= 0x9FFF)
            or (0x3400 <= code <= 0x4DBF)
            or (0x3040 <= code <= 0x30FF)
            or (0xAC00 <= code <= 0xD7AF)
        ):
            total += 2
        else:
            total += 1
    return total


def _ref_shingles(normalized: str) -> Counter[str]:
    return Counter(normalized[i : i + 4] for i in range(len(normalized) - 3))


def _reference_find_repost_match(
    records: Sequence[tuple[Message, str]],
    text: str,
    *,
    author_ids: Collection[str] | None = None,
    fallback_any_agent: bool = False,
    reply_to: str | None = None,
    can_edit: Callable[[str, str, bool], bool] | None = None,
) -> tuple[Message, bool, float] | None:
    norm_new = _ref_normalize(text)
    if _ref_effective_length(norm_new) < MIN_NEW_EFFECTIVE_LEN:
        return None
    new_shingles = _ref_shingles(norm_new)
    latest = select_last_agent_record(
        records, author_ids=author_ids, fallback_any_agent=fallback_any_agent
    )
    latest_id = latest[0].id if latest is not None else None
    tail_id = records[-1][0].id if records else None
    candidates = recent_agent_records(
        records, author_ids=author_ids, fallback_any_agent=fallback_any_agent
    )
    best: tuple[Message, bool, float] | None = None
    for prev, ext_id in candidates:
        if reply_to is not None and prev.reply_to != reply_to:
            continue
        norm_prev = _ref_normalize(prev.text)
        if _ref_effective_length(norm_prev) < MIN_PREV_EFFECTIVE_LEN:
            continue
        prev_shingles = _ref_shingles(norm_prev)
        total_prev = prev_shingles.total()
        total_new = new_shingles.total()
        shared = (prev_shingles & new_shingles).total()
        dice = (2.0 * shared) / (total_prev + total_new)
        old_covered = shared / total_prev
        if not (
            dice >= DICE_THRESHOLD
            or (old_covered >= CONTAINMENT_THRESHOLD and dice >= CONTAINMENT_DICE_FLOOR)
        ):
            continue
        if can_edit is not None:
            allow_append = prev.id == tail_id and not prev.files
            if not can_edit(ext_id, text, allow_append):
                continue
        if best is None or dice > best[2]:
            best = (prev, prev.id == latest_id, dice)
    return best


def test_zero_candidate_fast_return_skips_normalize_length_and_shingles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_text = "status report rollout check " * 500
    calls: list[str] = []

    def fail_if_called(name: str) -> Callable[..., object]:
        def _inner(*_args: object, **_kwargs: object) -> object:
            calls.append(name)
            raise AssertionError(f"{name} should not run with zero candidates")

        return _inner

    monkeypatch.setattr(repost_guard, "_normalize", fail_if_called("_normalize"))
    monkeypatch.setattr(
        repost_guard, "_effective_length", fail_if_called("_effective_length")
    )
    monkeypatch.setattr(repost_guard, "_shingles", fail_if_called("_shingles"))

    # Empty history.
    assert find_repost_match([], long_text) is None
    # Only user messages in the 8-message window (agent post is 9 messages back).
    stale_agent = [(_msg("a-old", long_text), "e0")] + [
        (_msg(f"u-{i}", f"user msg {i}", role="user", author_id=None), f"u{i}")
        for i in range(8)
    ]
    assert find_repost_match(stale_agent, long_text) is None
    # Agent message by another author when fallback_any_agent=False.
    other_author = [(_msg("a-1", long_text, author_id="s2"), "e1")]
    assert find_repost_match(other_author, long_text, author_ids={"s1"}) is None
    # Recent agent messages exist, but none match reply_to.
    wrong_reply = [(_msg("a-1", long_text, reply_to="r-other"), "e1")]
    assert find_repost_match(wrong_reply, long_text, reply_to="r-want") is None
    assert calls == []


def test_lazy_new_shingles_and_length_shortcuts_avoid_unnecessary_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shingle_inputs: list[str] = []
    eff_len_inputs: list[str] = []

    def spy_shingles(norm: str) -> Counter[str]:
        shingle_inputs.append(norm)
        return orig_shingles(norm)

    def spy_eff_len(norm: str) -> int:
        eff_len_inputs.append(norm)
        return orig_effective_length(norm)

    monkeypatch.setattr(repost_guard, "_shingles", spy_shingles)
    monkeypatch.setattr(repost_guard, "_effective_length", spy_eff_len)

    long_text = "alpha beta gamma delta epsilon " * 30
    # All candidates fail MIN_PREV_EFFECTIVE_LEN -> new_shingles is never built,
    # and neither long_text nor short prev (<40 chars) runs _effective_length.
    short_records = [
        (_msg("a-1", "short status note one"), "e1"),
        (_msg("a-2", "short status note two"), "e2"),
    ]
    assert find_repost_match(short_records, long_text) is None
    assert shingle_inputs == []
    assert eff_len_inputs == []

    # Short new post (<60 chars) exits via lower bound without _effective_length.
    long_records = [(_msg("a-1", long_text), "e1")]
    assert find_repost_match(long_records, "Done checking the deploy.") is None
    assert shingle_inputs == []
    assert eff_len_inputs == []

    # Three long candidates -> new_shingles built once + 3 prev shingles = 4 total;
    # upper-bound shortcut avoids _effective_length on all 4 strings.
    three_long = [
        (_msg("a-1", "first distinct report " * 20), "e1"),
        (_msg("a-2", "second distinct report " * 20), "e2"),
        (_msg("a-3", long_text), "e3"),
    ]
    matched = find_repost_match(three_long, long_text)
    assert matched is not None and matched[0].id == "a-3"
    assert len(shingle_inputs) == 4
    assert eff_len_inputs == []


def test_reply_to_filtering_applies_after_window_and_three_agent_limit() -> None:
    body = "deployment verification report covering metrics canary rollback " * 4
    # 4 agent messages inside the 8-message window: the 3 newest reply to "r-other",
    # and the 4th oldest replies to "r-target" with identical text.
    # Because the 3-agent limit applies before reply_to filtering, this must return None.
    records = [
        (_msg("a-target", body, reply_to="r-target"), "e0"),
        (_msg("a-1", body, reply_to="r-other"), "e1"),
        (_msg("a-2", body, reply_to="r-other"), "e2"),
        (_msg("a-3", body, reply_to="r-other"), "e3"),
    ]
    assert find_repost_match(records, body, reply_to="r-target") is None

    # With only 2 newer agent messages before a-target (3 total), a-target qualifies.
    three_agent_records = records[:3]
    matched = find_repost_match(three_agent_records, body, reply_to="r-target")
    assert matched is not None
    assert matched[0].id == "a-target"
    assert matched[1] is False

    # Same 3-agent setup, but pushed past the 8-message window by 6 user messages.
    window_pushed = (
        [records[0]]
        + [
            (_msg(f"u-{i}", f"user {i}", role="user", author_id=None), f"u{i}")
            for i in range(6)
        ]
        + records[1:3]
    )
    assert len(window_pushed) == 9
    assert find_repost_match(window_pushed, body, reply_to="r-target") is None


def test_cjk_and_ascii_ambiguous_length_boundaries() -> None:
    # MIN_NEW_EFFECTIVE_LEN = 120 boundaries across all four weighted Unicode ranges.
    for ch in ("汉", "\u3400", "あ", "한"):
        prev = _msg("p1", ch * 70)
        # 59 CJK -> eff=118 < 120 (fast lower bound)
        assert find_repost_match([(prev, "e1")], ch * 59) is None
        # 59 CJK + 1 ASCII -> len=60, eff=119 < 120 (ambiguous)
        assert find_repost_match([(prev, "e1")], (ch * 59) + "a") is None
        # 60 CJK -> len=60, eff=120 >= 120 (ambiguous)
        matched = find_repost_match([(prev, "e1")], ch * 60)
        assert matched is not None and matched[0].id == "p1"

    # ASCII / mixed boundaries around len=119..120 for MIN_NEW_EFFECTIVE_LEN.
    ascii_120 = ("abcd" * 30)[:120]
    prev_ascii = _msg("p-ascii", ascii_120)
    assert find_repost_match([(prev_ascii, "e1")], ascii_120[:119]) is None
    mixed_119 = ascii_120[:118] + "汉"
    assert len(mixed_119) == 119
    assert find_repost_match([(prev_ascii, "e1")], mixed_119) is not None
    assert find_repost_match([(prev_ascii, "e1")], ascii_120) is not None

    # Non-CJK boundary codepoints immediately outside the weighted ranges count as 1.
    for non_cjk in (
        "\u303f",
        "\u3100",
        "\u33ff",
        "\u4dc0",
        "\u4dff",
        "\ua000",
        "\uabff",
        "\ud7b0",
    ):
        text_119 = ascii_120[:118] + non_cjk
        assert len(text_119) == 119
        assert find_repost_match([(prev_ascii, "e1")], text_119) is None

    # MIN_PREV_EFFECTIVE_LEN = 80 boundaries (with a 120+ eff-len new message containing prev).
    cjk_new = "测" * 60
    assert find_repost_match([(_msg("c39", "测" * 39), "e1")], cjk_new) is None
    assert find_repost_match([(_msg("c39a", ("测" * 39) + "x"), "e1")], cjk_new) is None
    matched_c40 = find_repost_match([(_msg("c40", "测" * 40), "e1")], cjk_new)
    assert matched_c40 is not None and matched_c40[0].id == "c40"

    ascii_base = "".join(f"w{i:02d}x" for i in range(35))[:120]
    assert find_repost_match([(_msg("a79", ascii_base[:79]), "e1")], ascii_base) is None
    prev_mixed_79 = ascii_base[:78] + "汉"
    new_with_mixed = prev_mixed_79 + ascii_base[79:]
    matched_m79 = find_repost_match(
        [(_msg("m79", prev_mixed_79), "e1")], new_with_mixed
    )
    assert matched_m79 is not None and matched_m79[0].id == "m79"
    matched_a80 = find_repost_match([(_msg("a80", ascii_base[:80]), "e1")], ascii_base)
    assert matched_a80 is not None and matched_a80[0].id == "a80"


def test_randomized_equivalence_against_reference() -> None:
    rng = random.Random(20261226)
    base_en = (
        "Rollout status update: migrated workers, checked p95 latency, verified error "
        "budgets, drained queues, and validated canary health across regions."
    )
    base_zh = (
        "发布状态更新：已经完成工作节点迁移，检查了延迟指标，验证了错误预算，"
        "排空了任务队列，并且确认了各个区域的灰度健康检查结果全部正常。"
    )
    mentions = ["", "<@12345> ", "@**Alice|42** ", "@_**Bob** "]
    authors: list[str | None] = ["s1", "s2", "s3", None]
    replies = ["", "r1", "r2"]

    def make_text(template: str) -> str:
        prefix = rng.choice(mentions)
        mode = rng.randrange(7)
        if mode == 0:
            return prefix + template
        if mode == 1:
            cut = rng.choice([10, 39, 40, 59, 60, 79, 80, 118, 119, 120])
            return prefix + template[:cut]
        if mode == 2:
            cut = rng.choice([39, 59, 78, 118])
            return prefix + template[:cut] + rng.choice(["a", "汉", "あ", "한"])
        if mode == 3:
            return prefix + template + " Extra note: " + str(rng.randrange(100))
        if mode == 4:
            return prefix + template[:90] + " completely different tail " * 4
        if mode == 5:
            return prefix + ("unrelated message " + str(rng.randrange(50)) + " ") * 10
        return prefix + "short"

    def make_can_edit(
        calls: list[tuple[str, str, bool]], allowed: set[str]
    ) -> Callable[[str, str, bool], bool]:
        def _check(ext: str, body: str, allow_append: bool) -> bool:
            calls.append((ext, body, allow_append))
            return ext in allowed

        return _check

    for trial in range(400):
        template = base_en if trial % 2 == 0 else base_zh
        n_records = rng.randint(0, 16)
        records: list[tuple[Message, str]] = []
        for idx in range(n_records):
            role: Literal["agent", "user"] = "agent" if rng.random() < 0.65 else "user"
            author = rng.choice(authors) if role == "agent" else None
            files = ("f.txt",) if rng.random() < 0.25 else ()
            msg = _msg(
                f"m-{idx}",
                make_text(template),
                role=role,
                author_id=author,
                reply_to=rng.choice(replies),
                files=files,
            )
            records.append((msg, f"ext-{idx}"))

        query_text = make_text(template)
        author_ids = rng.choice([None, {"s1"}, {"s1", "s2"}, {"missing"}])
        fallback_any_agent = rng.choice([False, True])
        query_reply_to = rng.choice([None, "", "r1", "r2"])
        use_can_edit = rng.choice([False, True])
        allowed_exts = {ext for _, ext in records if rng.random() < 0.6}

        actual_calls: list[tuple[str, str, bool]] = []
        ref_calls: list[tuple[str, str, bool]] = []
        actual_can_edit = make_can_edit(actual_calls, allowed_exts)
        ref_can_edit = make_can_edit(ref_calls, allowed_exts)

        actual = find_repost_match(
            records,
            query_text,
            author_ids=author_ids,
            fallback_any_agent=fallback_any_agent,
            reply_to=query_reply_to,
            can_edit=actual_can_edit if use_can_edit else None,
        )
        expected = _reference_find_repost_match(
            records,
            query_text,
            author_ids=author_ids,
            fallback_any_agent=fallback_any_agent,
            reply_to=query_reply_to,
            can_edit=ref_can_edit if use_can_edit else None,
        )
        assert actual == expected, f"mismatch on trial {trial}"
        assert actual_calls == ref_calls, f"can_edit sequence mismatch on trial {trial}"
