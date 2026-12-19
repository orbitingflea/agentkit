"""Prompt templates for natural v3 channel clustering and checkpointed legacy decomposition."""

from __future__ import annotations

import json
from collections.abc import Sequence

from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_CHANNEL_LABEL_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
)
from agentkit.memory._prompts import ORGANIZER_PROMPT_PREFIX
from tools.rebuild_v3 import ChannelTaxonomy, LegacyItem, TaxonomyChannel


def build_taxonomy_prompt(
    catalog_lines: Sequence[str],
    *,
    existing_channels: Sequence[TaxonomyChannel] = (),
) -> str:
    """Build prompt for natural channel clustering with zero preset channel count."""
    sections = [
        f"{ORGANIZER_PROMPT_PREFIX} Role: offline v3 seed channel clustering.",
        "",
        (
            "Task: Read the frozen legacy memory catalog below and cluster items into natural "
            "initial v3 channels."
        ),
        "",
        "Rules:",
        (
            "- Do NOT target any preset channel count. Let natural topic boundaries decide "
            "how many channels exist."
        ),
        (
            "- Separation criterion: Separate items into distinct channels when they are "
            "rarely needed together in the same task."
        ),
        (
            '- Always include `global` (`scan: "always"`) for cross-cutting standing rules '
            'and preferences. All other domain channels use `scan: "matched"`.'
        ),
        (
            "- Never create a `cold` archive channel; historical domains stay in normal "
            "matched channels."
        ),
        (
            f"- Each channel slug must match `^[a-z][a-z0-9-]{{0,31}}$`. Each `label` is a "
            f"single-line routing description <= {MAX_CHANNEL_LABEL_CHARS} chars (never "
            "restating item answers)."
        ),
        "",
        "Output JSON ONLY (no prose outside JSON):",
        (
            '{"channels": [{"slug": "global", "label": "...", "scan": "always", '
            '"rationale": "...", "sample_legacy_ids": ["s-001"]}]}'
        ),
    ]
    if existing_channels:
        sections.extend(
            [
                "",
                "Already proposed channels from earlier catalog pages (reuse, refine, or extend):",
                json.dumps(
                    [
                        {
                            "slug": ch.slug,
                            "label": ch.label,
                            "scan": ch.scan,
                            "rationale": ch.rationale,
                        }
                        for ch in existing_channels
                    ],
                    ensure_ascii=False,
                ),
            ]
        )
    sections.extend(["", "Frozen legacy catalog:", *catalog_lines])
    return "\n".join(sections)


def build_decompose_batch_prompt(
    items: Sequence[LegacyItem],
    taxonomy: ChannelTaxonomy,
    *,
    retry_errors: Sequence[str] = (),
) -> str:
    """Build prompt for atomic decomposition of one legacy batch against approved channels."""
    channels_summary = [
        {"slug": ch.slug, "scan": ch.scan, "label": ch.label}
        for ch in taxonomy.channels
    ]
    payload_items = [
        {
            "legacy_id": item.id,
            "pool": item.pool.value,
            "keywords": item.keywords,
            "summary": item.summary,
            "sources": list(item.sources),
            "body": item.body,
        }
        for item in items
    ]
    sections = [
        f"{ORGANIZER_PROMPT_PREFIX} Role: offline v2-to-v3 atomic decomposition.",
        "",
        (
            "Task: Decompose EVERY legacy item in this batch into either dropped non-durable "
            "records or 1..N atomic v3 items assigned to 1..2 approved channels."
        ),
        "",
        "Rules:",
        (
            "- Explicit disposition: Emit exactly one entry per input `legacy_id` with "
            '`action` in `"migrated" | "split" | "dropped"`.'
        ),
        (
            "- Drop pure episodic PR/merge/progress logs and self-declared obsolete items, "
            "recording a concrete non-empty `drop_reason`."
        ),
        (
            f"- Atomicity & caps: Default to separate atomic items (typical body 150-500 chars; "
            f"hard limit {MAX_BODY_CHARS} chars; `keywords` <= {MAX_KEYWORDS_CHARS}; "
            f"`summary` <= {MAX_SUMMARY_CHARS}). Merge two facts ONLY when they share both "
            "mutual read need and shared lifecycle. If an item is too long, split it into "
            "independent atoms rather than compressing."
        ),
        (
            "- Channels: Assign each atom to 1 or 2 slugs from the approved channel taxonomy "
            "below (never > 2, never invent unlisted slugs)."
        ),
        (
            "- Pool purity: For `synced` legacy items, emit zero machine-local home paths "
            "(`/home/...`, `/Users/...`, `~/...`), zero `l-*` references, and zero relative "
            "`.md` links. Keep bare legacy ID references (`s-NNN` / `l-NNN`) verbatim so "
            "tooling rewrites them via the global old-to-new map."
        ),
        (
            "- Sources: Preserve relevant upstream `sources` from each legacy item (tooling "
            "anchors resolvable sources and retains unresolvable ones as `legacy:<raw>`)."
        ),
        "",
        "Approved channel taxonomy:",
        json.dumps(channels_summary, ensure_ascii=False),
        "",
        "Output JSON ONLY:",
        (
            '{"dispositions": [{"legacy_id": "s-001", "action": "migrated|split|dropped", '
            '"drop_reason": "", "atoms": [{"keywords": "...", "summary": "...", '
            '"body": "...", "channels": ["slug1"], "sources": ["..."]}]}]}'
        ),
    ]
    if retry_errors:
        sections.extend(
            [
                "",
                (
                    "Previous attempt failed validation — fix ALL issues below (split over-length "
                    "bodies instead of compressing):"
                ),
                *(f"- {err}" for err in retry_errors),
            ]
        )
    sections.extend(
        ["", "Legacy batch items:", json.dumps(payload_items, ensure_ascii=False)]
    )
    return "\n".join(sections)


__all__ = [
    "build_decompose_batch_prompt",
    "build_taxonomy_prompt",
]
