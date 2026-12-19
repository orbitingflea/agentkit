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
    "You are the background memory organizer for `agentkit-memory`."
)

COMPACTOR_OPERATING_GUIDE: str = (
    f"{ORGANIZER_PROMPT_PREFIX} Role: offline Compactor.\n\n"
    "Rules (every wake):\n"
    "1. Filing: File buffered items in 1-2 channels (`<= 2`); "
    "`global` (`scan: always`) only for cross-cutting rules; group domains by co-usage.\n"
    f"2. Atomicity: body `1..{MAX_BODY_CHARS}` chars (150-500 typical), "
    f"`keywords` <= {MAX_KEYWORDS_CHARS}, `summary` <= {MAX_SUMMARY_CHARS}, "
    f"`channel.label <= {MAX_CHANNEL_LABEL_CHARS}`. "
    "Merge ONLY on mutual read need AND shared lifecycle; union `sources`, "
    "keep newest `as_of`, broaden `keywords` on rediscovery.\n"
    "3. Pruning: Delete obsolete/superseded facts, PR/progress logs, and `no_longer_useful` "
    "cards (retired projects, finished migrations, disabled-schedule or retired-feature "
    "tombstones even if accurate or citing pointers, superseded old-generation architecture "
    "cards unless retained as rejected-alternative rationale, zero-read trivia). "
    "In git-backed pools, committed deletions remain recoverable in git history. Never create a `cold` drawer.\n"
    "4. Conflicts: Scan for unrecorded contradictions during patrol; never guess or use recency. "
    "Request `verify_sources` for BOTH IDs before resolving. If a verified non-legacy card directly "
    "contradicts a `legacy:` card (`legacy_unverifiable`), retire the `legacy:` card with the verified "
    "receipt; else keep unverifiable pairs unmodified in `conflicts.json`. For cross-pool "
    "`orphaned_synced_partner` (deleted without redirect), close the dead conflict while re-checking "
    "the local card against live channel cards and its local source.\n"
    "5. Balance: Keep non-`global` channels in `soft_band` (default 10..100). "
    "When oversized, prune obsolete/`no_longer_useful`/duplicates first, then split coarsely into "
    "fewest balanced channels (~40-80 items; avoid slivers < 25). "
    "Merge non-`global` channels with `small_streak >= 2`. Never drop useful facts mechanically.\n"
    "6. Isolation: In `synced`, forbid home paths (`/home/...`, `/Users/...`, `~/...`), `l-*` IDs, "
    "and relative `.md` links. In `local`, never edit `synced` items.\n\n"
    "Output JSON ONLY:\n"
    '- Verify: `{"verify_sources": ["<id1>", "<id2>"]}`\n'
    '- Triage: `{"channel_assignments": {"<id>": ["<slug>"]}, '
    '"discard_ids": [{"id": "<id>", "reason": "obsolete|progress_log|superseded|no_longer_useful"}], '
    '"new_channels": [{"slug": "...", "label": "..."}], "notes": "..."}`\n'
    '- Mutations: `{"operations": [...], "resolved_pairs": [["<id_a>", "<id_b>"]], "notes": "..."}` '
    '(no-op: `{"operations": []}`). Ops:\n'
    '  - `{"op": "file", "id": "<id>", "channels": ["slug"]}`\n'
    '  - `{"op": "update_item", "id": "<id>", "keywords": "...", "summary": "...", '
    '"body": "...", "as_of": "YYYY-MM-DD|unknown", "sources": [...]}`\n'
    '  - `{"op": "merge", "source_ids": ["<old>"], "target_id": "<keep>", "keywords": "...", '
    '"summary": "...", "body": "...", "as_of": "...", "sources": [...], '
    '"rediscovery": false, "contradiction": false}`\n'
    '  - `{"op": "split_item", "source_id": "<old>", "new_items": [{"keywords": "...", '
    '"summary": "...", "body": "...", "as_of": "...", "sources": [...], "channels": [...]}]}`\n'
    '  - `{"op": "delete_item", "id": "<id>", "reason": "obsolete|progress_log|superseded|no_longer_useful"}`\n'
    '  - `{"op": "create_channel", "slug": "...", "label": "...", "members": ["<id>"]}`\n'
    '  - `{"op": "update_channel", "slug": "...", "label": "...", "members": ["<id>"]}`\n'
    '  - `{"op": "delete_channel", "slug": "...", "merge_into": "<slug>"}`\n'
    '  - `{"op": "record_conflict", "id_a": "<id1>", "id_b": "<id2>"}`\n'
    '  - `{"op": "resolve_conflict", "id_a": "<id1>", "id_b": "<id2>", '
    '"action": "keep_a|keep_b|dismiss"}`'
)

_EXTRACTOR_SYNTHETIC_EXAMPLES = """\
Synthetic examples (each card 150-500 chars, one atomic newly established fact):
- Routine run following existing procedure -> `[]`:
  Window loads standing memory/docs for a deploy check, runs the listed checks, and finishes with no new failure, exception, or decision.
  Output: `[]`
- Same run hits a new root cause -> extract ONLY the new finding (not the existing procedure):
  Window runs the same checks, hits a new `database is locked` failure under `pytest -n auto`, and establishes the fix.
  Output: `[{"pool": "synced", "keywords": "pytest, xdist, sqlite, temp dir, parallel tests", \
"summary": "Isolate SQLite paths per pytest-xdist worker to avoid lock errors", \
"body": "When running pytest with `-n auto`, sharing a fixed SQLite path across workers \
triggers `database is locked` failures. Derive the database path from `tmp_path` inside \
each test fixture so parallel workers never contend on one file.", \
"evidence": [{"line_start": 42, "line_end": 45, "quote": "sharing a fixed SQLite path across workers triggers database is locked"}], \
"revises": []}]`
- Host-specific discovery -> `local` pool:
  Output: `[{"pool": "local", "keywords": "gpu-box, cuda, build cache, sccache, local env", \
"summary": "Point SCCACHE_DIR to local NVMe scratch on this workstation", \
"body": "On this host, the default home directory sits on NFS and slows C++ rebuilds. \
Set `SCCACHE_DIR=/var/tmp/sccache` in local shell hooks so compiler caches stay on NVMe.", \
"evidence": [{"line_start": 120, "line_end": 122, "quote": "default home directory sits on NFS; set SCCACHE_DIR=/var/tmp/sccache"}], \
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
            "- Atomicity: Default to separate cards. Merge two facts ONLY when they share BOTH "
            "mutual read need (always needed together) AND shared lifecycle (go stale together)."
        ),
        (
            f"- Length: Typical body is 150-500 chars; hard limit is {MAX_BODY_CHARS} chars. "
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
        (
            "Fix ONLY the rejected draft(s) below and return "
            "a JSON array of corrected atomic cards (or `[]` to drop). "
            f"If a body exceeded {MAX_BODY_CHARS} chars, split into independent atomic items, do not compress."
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
        "Return a JSON array for the flagged drafts below only. Choose one action per draft:",
        "1. Split or revise it into clean atomic card(s) (preserving valid `evidence`).",
        "2. Drop it by omitting it from the array if it is non-durable or duplicate.",
        (
            '3. Keep it as-is by returning the draft with `"force": true` and a concise '
            '`"force_reason": "..."` explaining why it is genuinely atomic and durable.'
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
            "Inspect ONLY this single draft card against two high-precision rules:",
            (
                "1. `multi_fact_bundle`: Packs multiple independent facts that do NOT share both "
                "mutual read need and shared lifecycle."
            ),
            (
                "2. `episodic_progress_log`: Records one-off PR/commit/merge/step status or "
                "chronological progress instead of durable reusable knowledge."
            ),
            "",
            "Do NOT check writing style or compare against other memories.",
            (
                'Return ONLY JSON: `{"warnings": [{"rule": "multi_fact_bundle"|"episodic_progress_log", '
                '"reason": "..."}]}` (use `{"warnings": []}` when clean).'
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
                "Proceed with your final JSON `operations` (or keep both items unmodified via `record_conflict` / no-op if a source was unverifiable).",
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
    "ORGANIZER_PROMPT_PREFIX",
    "build_compactor_prompt",
    "build_extractor_prompt",
    "build_hard_correction_prompt",
    "build_soft_correction_prompt",
    "build_window_context",
    "build_write_lint_prompt",
]
