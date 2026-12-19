"""Prompt templates for v3 Extractor, soft write-lint, and offline Compactor."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_CHANNEL_LABEL_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    Pool,
)

ORGANIZER_PROMPT_PREFIX: str = (
    "You are the background memory organizer for `agentkit memory`."
)

MEMORY_CONSTITUTION = """Memory constitution
Distill lasting knowledge that is hard to recover. Skip anything a reader can infer from repository code, tests or docs. Never guess.
Combine A and B only if both tests pass in both directions: when you need A, you almost always need B, and when A goes stale, B likely does too. Otherwise split.
24/7: Explain one high-level lesson in plain language. The body must stand alone and take at most 24 seconds to say at a normal pace. Keep key reasons, conditions and exceptions. Use at most 7 English words for the summary.
In 99% of cards, summary and body must contain no code, numbers, code names, paths, filenames, function or variable names. Keep an exact value or name only if it is the entire point. State what it means."""

COMPACTOR_OPERATING_GUIDE: str = (
    f"{ORGANIZER_PROMPT_PREFIX} Role: offline Compactor.\n\n"
    f"{MEMORY_CONSTITUTION}\n\n"
    "All cards are drafts, even filed ones. Check content and style at filing and "
    "patrol. Rewrite unclear cards plainly, split, merge or delete as needed.\n"
    "File in 1-2 channels by use. Reserve global for cross-cutting rules.\n"
    f"Body 1..{MAX_BODY_CHARS} chars, keywords <= "
    f"{MAX_KEYWORDS_CHARS}, summary <= {MAX_SUMMARY_CHARS}, channel.label <= "
    f"{MAX_CHANNEL_LABEL_CHARS}. Merge: union sources, keep newest as_of, "
    "broaden keywords on rediscovery.\n"
    "Delete obsolete/superseded facts, PR/progress logs and cards of no lasting value "
    "(retired projects, finished migrations, disabled-schedule or retired-feature "
    "tombstones even if accurate or citing pointers, superseded old-generation "
    "architecture cards except rejected-alternative rationale, zero-read trivia). In "
    "git-backed pools, committed deletions remain recoverable in git history. No "
    "cold archive.\n"
    "Flag unrecorded contradictions. For conflicts, use verify_sources for BOTH IDs before "
    "resolution or any edit, even wording. Never decide by recency. If a verified "
    "non-legacy card directly contradicts a legacy_unverifiable card, retire the latter "
    "with the receipt. Else keep unverifiable pairs open and both cards intact. "
    "Close orphaned_synced_partner (deleted without redirect) after checking the "
    "local card against live channel cards and its source.\n"
    "Non-global soft_band (default 10..100): prune obsolete, useless or duplicate "
    "cards before splitting oversized channels into fewest balanced groups (~40-80, "
    "avoid <25). Merge at small_streak >= 2. Never drop useful facts mechanically.\n"
    "Keep home paths, l-* IDs and relative .md links out of synced. Never edit "
    "synced from local.\n\n"
    "Output JSON only:\n"
    '- Verify: {"verify_sources":["id1","id2"]}\n'
    '- Triage: {"channel_assignments":{"id":["slug"]},'
    '"discard_ids":[{"id":"...","reason":"..."}],'
    '"new_channels":[{"slug":"...","label":"..."}],"notes":"..."}\n'
    '- Mutate: {"operations":[...],"resolved_pairs":[["id_a","id_b"]],"notes":"..."} '
    'or {"operations":[]}\n'
    "Triage via channel_assignments. Compare visible channel cards before filing. "
    "Align summaries. Ops ([] = array):\n"
    ' {"op":"file","id":"...","channels":["slug"]}\n'
    "update_item: id, keywords, summary, body, as_of (YYYY-MM-DD|unknown), sources[]\n"
    "merge: source_ids[], target_id, keywords, summary, body, as_of, sources[], "
    "rediscovery and contradiction (booleans)\n"
    "split_item: source_id, "
    "new_items[{keywords,summary,body,as_of,sources[],channels[]}]\n"
    "delete_item: id, reason (also for discard_ids: "
    "obsolete|progress_log|superseded|no_longer_useful)\n"
    "create_channel or update_channel: slug, label, members[]\n"
    "delete_channel: slug, merge_into\n"
    "record_conflict: id_a, id_b\n"
    "resolve_conflict: id_a, id_b, action (keep_a|keep_b|dismiss)\n"
)

_EXTRACTOR_SYNTHETIC_EXAMPLES = """\
Examples:
- Routine checks confirm existing instructions, or reading code reveals a default.
  Output: `[]`
- The user explains a choice the repository does not explain.
  Output: `[{"pool": "synced", "keywords": "delivery, pickup, identity", \
"summary": "Allow pickup codes instead of photo identification", \
"body": "Customers collecting a parcel may use a verified pickup code instead of photo identification. The team chose this alternative because many recipients lack photo identification.", \
"evidence": [{"line_start": 42, "line_end": 42, "quote": "We accept a verified pickup code for parcel collection because many recipients lack photo identification"}], \
"revises": []}]`
- An experiment finds a lasting constraint specific to this machine.
  Output: `[{"pool": "local", "keywords": "builds, cache, storage", \
"summary": "Keep this machine's build cache local", \
"body": "On this machine, keep the build cache on local storage. The home directory uses network storage, and tests showed that repeated network reads slow down rebuilds.", \
"evidence": [{"line_start": 120, "line_end": 120, "quote": "On this machine, repeated reads from the network home slowed rebuilds in our tests. Keep the build cache local"}], \
"revises": []}]`"""


def build_extractor_prompt(
    *,
    available_pools: Sequence[Pool],
    reason: str = "",
) -> str:
    """Build the tool-less Extractor prompt for one sliding transcript window."""
    pools_str = ", ".join(p.value for p in available_pools)
    sections = [
        f"{ORGANIZER_PROMPT_PREFIX} Role: Extractor (tool-less).",
        "",
        MEMORY_CONSTITUTION,
        "",
        (
            "Task: Extract ONLY newly established, durable cross-session non-code knowledge from "
            "[NEW CONTENT TO EXTRACT] into independent atomic memory cards — decisions, root causes, "
            "gotchas, preferences, or corrections newly created, verified, or settled here that future "
            "sessions would otherwise have to rediscover or hit again. Return ONLY a JSON array of "
            "draft objects (or `[]` when nothing new was established)."
        ),
        "",
        "Rules:",
        (
            "- New knowledge delta only: Skip standing instructions, policies, checklists, or procedures "
            "that already existed before this window (carried in via prompts, known memories, docs/rules, "
            "or routine command execution). If existing procedures simply run as expected, return `[]`."
        ),
        (
            "- Settled, calibrated claims: Record only confirmed decisions, verified root causes, and "
            "real exceptions. Skip undecided proposals, unconfirmed guesses, one-off PR/merge/step "
            "progress logs, and transient run metrics. Preserve scope: never write a design or plan as "
            "implemented, partial work as complete, or a single incident as a universal rule."
        ),
        (
            "- Identify what the conversation adds beyond the repository. If nothing, skip it. "
            "For example, remember why an alternative failed, not what the code does."
        ),
        (
            f"- Length: Body limit is {MAX_BODY_CHARS} chars. "
            f"`keywords` <= {MAX_KEYWORDS_CHARS} chars; `summary` <= {MAX_SUMMARY_CHARS} chars. "
            "Never pack multiple unrelated facts into one card; split instead of compressing."
        ),
        (
            f"- Pools ({pools_str}): Use `synced` for portable cross-machine knowledge (never include "
            "machine-local home paths like `/home/...`, `/Users/...`, `~/...`, `l-*` IDs, or relative "
            "`.md` links). Use `local` for host-specific paths, tools, or local overrides."
        ),
        (
            "- Primary grounded evidence: Every card MUST include non-empty `evidence` entries "
            '`{"line_start": int, "line_end": int, "quote": "..."}` where `quote` is a non-empty '
            "verbatim substring from `[Lline_start..Lline_end]`. Cite the primary line(s) in "
            "[NEW CONTENT TO EXTRACT] that actually establish the final decision, outcome, or root "
            "cause (not just an earlier mention or proposal), and keep every claim supported by the "
            "cited lines."
        ),
        (
            "- Preceding overlap: [READ-ONLY PRECEDING CONTEXT] is only for resolving pronouns and "
            "continuity. Do not extract facts already established before [NEW CONTENT TO EXTRACT], "
            "do not import unsupported claims or figures from overlap, and do not duplicate items "
            "already known to this session below."
        ),
        (
            "- Revisions: Set `revises` to item ID(s) from the session memory catalog below ONLY when "
            "[NEW CONTENT TO EXTRACT] explicitly supersedes, corrects, or contradicts that item "
            "(`synced` cards may revise `s-*` IDs only)."
        ),
        "",
        _EXTRACTOR_SYNTHETIC_EXAMPLES,
        "",
        (
            'Output schema: JSON array `[{"pool": "...", "keywords": "...", "summary": "...", '
            '"body": "...", "evidence": [{"line_start": 1, "line_end": 1, "quote": "..."}], '
            '"revises": []}]`. Return `[]` if no newly established durable knowledge appears.'
        ),
    ]
    if reason.strip():
        sections.extend(["", f"Trigger reason: {reason.strip()}"])
    return "\n".join(sections)


def build_window_context(
    *,
    chunk_text: str,
    delivered_catalog: Sequence[str],
    extracted_summaries: Sequence[Mapping[str, str]],
) -> str:
    """Context needed on the first turn of a native session."""
    sections: list[str] = []
    if delivered_catalog:
        sections.append("")
        sections.append(
            "Session memory catalog (already injected or read; newest 100 — do not re-extract unless revised):"
        )
        sections.extend(delivered_catalog)
    if extracted_summaries:
        sections.append("")
        sections.append("Already extracted in this session (do not duplicate):")
        for row in extracted_summaries:
            iid = row.get("id", "")
            summ = row.get("summary", "")
            sections.append(f"- {iid}: {summ}" if iid else f"- {summ}")
    sections.extend(["", "Transcript window:", chunk_text])
    return "\n" + "\n".join(sections)


def build_hard_correction_prompt(
    *,
    failed_items: Sequence[tuple[Any, str]],
    available_pools: Sequence[Pool],
) -> str:
    """Build a hard-validation correction prompt for failing drafts (resumed or stateless)."""
    pools_str = ", ".join(p.value for p in available_pools)
    lines = [
        f"{ORGANIZER_PROMPT_PREFIX} Role: Extractor hard-validation fix.",
        "",
        MEMORY_CONSTITUTION,
        "",
        (
            "Fix ONLY the rejected draft(s) below and return "
            "a JSON array of corrected atomic cards (or `[]` to drop). "
            f"Keep bodies within {MAX_BODY_CHARS} chars. Cut incidental details. "
            "For distinct lessons, split into independent atomic items, do not compress them together."
        ),
        f"Allowed pools: {pools_str}. Every card needs verbatim evidence from the transcript window.",
        "",
        "Rejected drafts and errors:",
    ]
    for idx, (raw_draft, err) in enumerate(failed_items, start=1):
        lines.append(f"{idx}. Error: {err}")
        lines.append(f"   Draft: {json.dumps(raw_draft, ensure_ascii=False)}")
    return "\n".join(lines)


def build_soft_correction_prompt(
    *,
    flagged_items: Sequence[tuple[Mapping[str, Any], Sequence[tuple[str, str]]]],
) -> str:
    """Build the single soft write-lint review round for flagged drafts (resumed or stateless)."""
    lines = [
        f"{ORGANIZER_PROMPT_PREFIX} Role: Extractor soft write-lint review.",
        "",
        MEMORY_CONSTITUTION,
        "",
        "Return a JSON array for the flagged drafts below only. Choose one action per draft:",
        "1. Split or revise it into clean atomic card(s) (preserving valid `evidence`).",
        "2. Drop it by omitting it from the array if nothing worth keeping remains or it is a duplicate.",
        (
            '3. Keep it as-is by returning the draft with `"force": true` and a concise '
            '`"force_reason": "..."` explaining why the warning is wrong under the constitution.'
        ),
        "",
        "Flagged drafts:",
    ]
    for idx, (draft_dict, warnings) in enumerate(flagged_items, start=1):
        warn_text = "; ".join(f"[{rule}] {msg}" for rule, msg in warnings)
        lines.append(f"{idx}. Reminder: {warn_text}")
        lines.append(f"   Draft: {json.dumps(draft_dict, ensure_ascii=False)}")
    return "\n".join(lines)


def build_write_lint_prompt(*, keywords: str, summary: str, body: str) -> str:
    """Build single-card-only soft write-lint prompt (zero cross-card checks)."""
    card = json.dumps(
        {"keywords": keywords, "summary": summary, "body": body}, ensure_ascii=False
    )
    return "\n".join(
        [
            f"{ORGANIZER_PROMPT_PREFIX} Role: single-card soft write-lint checker.",
            "",
            MEMORY_CONSTITUTION,
            "",
            "Check this card alone. Flag only clear violations. Do not assume repository contents.",
            "- multi_fact_bundle: independent lessons bundled together.",
            "- episodic_progress_log: one-off progress, not lasting knowledge.",
            "- repository_fact: merely describes what the repository already says.",
            "- writing_style: check both summary and body for incidental details, missing context and 24/7.",
            (
                'Return only JSON: {"warnings":[{"rule":"<rule above>","reason":"..."}]} '
                'or {"warnings":[]} if clean.'
            ),
            "",
            f"Draft card: {card}",
        ]
    )


def build_compactor_prompt(
    *,
    pool: Pool,
    slice_text: str,
    verified_sources_text: str = "",
    feedback_error: str = "",
) -> str:
    """Build one Compactor wake prompt using the single general operating guide."""
    parts = [
        COMPACTOR_OPERATING_GUIDE,
        "",
        f"Active pool: `{pool.value}`",
        "",
        slice_text,
    ]
    if verified_sources_text.strip():
        parts.extend(
            [
                "",
                "## Verified primary source excerpts (tool-issued receipts recorded)",
                verified_sources_text.strip(),
                "",
                "Return final JSON `operations`. Use `record_conflict` for new unresolved pairs. Leave existing unresolved pairs open.",
            ]
        )
    if feedback_error.strip():
        parts.extend(
            [
                "",
                "## Previous attempt rejected by store gate — fix and return valid JSON",
                feedback_error.strip(),
            ]
        )
    return "\n".join(parts)


__all__ = [
    "COMPACTOR_OPERATING_GUIDE",
    "MEMORY_CONSTITUTION",
    "ORGANIZER_PROMPT_PREFIX",
    "build_compactor_prompt",
    "build_extractor_prompt",
    "build_hard_correction_prompt",
    "build_soft_correction_prompt",
    "build_window_context",
    "build_write_lint_prompt",
]
