"""Prompt templates for natural v3 channel clustering and checkpointed legacy decomposition."""

from __future__ import annotations

import json
from collections.abc import Sequence

from agentkit._markdown import render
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
    existing = ""
    if existing_channels:
        channels = [
            {
                "slug": ch.slug,
                "label": ch.label,
                "scan": ch.scan,
                "rationale": ch.rationale,
            }
            for ch in existing_channels
        ]
        existing = "\n\n" + render(
            "memory/rebuild_cluster#existing",
            channels=json.dumps(channels, ensure_ascii=False),
        )
    return render(
        "memory/rebuild_cluster",
        organizer=ORGANIZER_PROMPT_PREFIX,
        max_channel_label=MAX_CHANNEL_LABEL_CHARS,
        existing=existing,
        catalog="".join("\n" + line for line in catalog_lines),
    )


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
    retry = ""
    if retry_errors:
        errors = "\n".join(
            render("memory/rebuild_batch#error", error=e) for e in retry_errors
        )
        retry = "\n\n" + render("memory/rebuild_batch#retry", errors=errors)
    return render(
        "memory/rebuild_batch",
        organizer=ORGANIZER_PROMPT_PREFIX,
        max_body=MAX_BODY_CHARS,
        max_keywords=MAX_KEYWORDS_CHARS,
        max_summary=MAX_SUMMARY_CHARS,
        channels=json.dumps(channels_summary, ensure_ascii=False),
        retry=retry,
        items=json.dumps(payload_items, ensure_ascii=False),
    )


__all__ = [
    "build_decompose_batch_prompt",
    "build_taxonomy_prompt",
]
