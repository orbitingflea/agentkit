"""Prompt templates for v3 Extractor, soft write-lint, and offline Compactor."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from agentkit._markdown import render
from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_CHANNEL_LABEL_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    Pool,
)

ORGANIZER_PROMPT_PREFIX = render("memory/organizer")
MEMORY_CONSTITUTION = render("memory/constitution")


def _instructions(role: str, **values: str) -> str:
    return render(
        f"memory/{role}",
        organizer=ORGANIZER_PROMPT_PREFIX,
        constitution=MEMORY_CONSTITUTION,
        max_body=MAX_BODY_CHARS,
        max_summary=MAX_SUMMARY_CHARS,
        max_keywords=MAX_KEYWORDS_CHARS,
        max_channel_label=MAX_CHANNEL_LABEL_CHARS,
        **values,
    )


COMPACTOR_OPERATING_GUIDE = _instructions("compactor") + "\n"


def build_extractor_prompt(*, available_pools: Sequence[Pool], reason: str = "") -> str:
    prompt = _instructions(
        "extractor", pools=", ".join(p.value for p in available_pools)
    )
    if reason.strip():
        prompt += "\n\n" + render("memory/context#trigger", reason=reason.strip())
    return prompt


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
        sections.append(render("memory/context#catalog"))
        sections.extend(delivered_catalog)
    if extracted_summaries:
        sections.append("")
        sections.append(render("memory/context#extracted"))
        for row in extracted_summaries:
            iid = row.get("id", "")
            summ = row.get("summary", "")
            sections.append(
                render(
                    "memory/context#summary",
                    identifier=f"{iid}: " if iid else "",
                    summary=summ,
                )
            )
    sections.extend(["", render("memory/context#transcript"), chunk_text])
    return "\n" + "\n".join(sections)


def build_hard_correction_prompt(
    *,
    failed_items: Sequence[tuple[Any, str]],
    available_pools: Sequence[Pool],
) -> str:
    """Build a hard-validation correction prompt for failing drafts (resumed or stateless)."""
    pools_str = ", ".join(p.value for p in available_pools)
    lines = [_instructions("fix", pools=pools_str)]
    for idx, (raw_draft, err) in enumerate(failed_items, start=1):
        lines.append(
            render(
                "memory/context#error",
                index=idx,
                error=err,
                draft=json.dumps(raw_draft, ensure_ascii=False),
            )
        )
    return "\n".join(lines)


def build_soft_correction_prompt(
    *,
    flagged_items: Sequence[tuple[Mapping[str, Any], Sequence[tuple[str, str]]]],
) -> str:
    """Build the single soft write-lint review round for flagged drafts (resumed or stateless)."""
    lines = [_instructions("revise")]
    for idx, (draft_dict, warnings) in enumerate(flagged_items, start=1):
        warn_text = "; ".join(f"[{rule}] {msg}" for rule, msg in warnings)
        lines.append(
            render(
                "memory/context#reminder",
                index=idx,
                warning=warn_text,
                draft=json.dumps(draft_dict, ensure_ascii=False),
            )
        )
    return "\n".join(lines)


def build_write_lint_prompt(*, keywords: str, summary: str, body: str) -> str:
    """Build single-card-only soft write-lint prompt (zero cross-card checks)."""
    card = json.dumps(
        {"keywords": keywords, "summary": summary, "body": body}, ensure_ascii=False
    )
    return _instructions("check", card=card)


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
        render("memory/context#pool", pool=pool.value),
        slice_text,
    ]
    if verified_sources_text.strip():
        parts.append(
            render("memory/context#sources", sources=verified_sources_text.strip())
        )
    if feedback_error.strip():
        parts.append(render("memory/context#feedback", error=feedback_error.strip()))
    return "\n\n".join(parts)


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
