"""Natural channel taxonomy clustering (Human Checkpoint 1) and taxonomy file validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import (
    AgentKitMemoryError,
    HostConfig,
    Pool,
    RunnerFn,
    ValidationError,
)
from agentkit.memory._ids import validate_channel_slug
from agentkit.memory._locks import atomic_write_json
from agentkit.memory._routing import _validate_channel_meta, channel_sort_key
from agentkit.memory._runners import _parse_json_reply
from agentkit.memory._store import DEFAULT_GLOBAL_LABEL
from agentkit.memory._yaml import utc_now_rfc3339
from tools.rebuild_v3 import (
    DEFAULT_MAX_ITEMS_PER_PAGE,
    ChannelTaxonomy,
    LegacyItem,
    TaxonomyChannel,
    read_json_dict,
    run_model_prompt,
    select_strong_seat,
)
from tools.rebuild_v3.prompts import build_taxonomy_prompt

_FORBIDDEN_SLUGS: frozenset[str] = frozenset({"cold"})


def validate_taxonomy(
    taxonomy: ChannelTaxonomy, *, require_global: bool = True
) -> ChannelTaxonomy:
    """Validate a seed channel taxonomy (must include `global`, zero `cold`, valid slugs/labels)."""
    if not taxonomy.channels:
        raise ValidationError("channel taxonomy cannot be empty")
    seen: set[str] = set()
    has_global = False
    for ch in taxonomy.channels:
        validate_channel_slug(ch.slug)
        if ch.slug in _FORBIDDEN_SLUGS:
            raise ValidationError(
                f"channel slug {ch.slug!r} is forbidden in v3 (no cold archive drawer)"
            )
        if ch.slug in seen:
            raise ValidationError(f"duplicate channel slug in taxonomy: {ch.slug!r}")
        seen.add(ch.slug)
        _validate_channel_meta(ch.slug, ch.label, ch.scan)
        if ch.slug == "global":
            has_global = True
    if require_global and not has_global:
        raise ValidationError(
            "channel taxonomy must include 'global' with scan='always'"
        )
    return taxonomy


def taxonomy_to_dict(taxonomy: ChannelTaxonomy) -> dict[str, Any]:
    """Serialize a `ChannelTaxonomy` to a human-editable JSON dictionary."""
    return {
        "version": taxonomy.version,
        "generated_at": taxonomy.generated_at,
        "pool_counts": dict(taxonomy.pool_counts),
        "channels": [
            {
                "slug": ch.slug,
                "label": ch.label,
                "scan": ch.scan,
                "rationale": ch.rationale,
                "sample_legacy_ids": list(ch.sample_legacy_ids),
            }
            for ch in taxonomy.channels
        ],
    }


def parse_taxonomy_dict(
    data: Mapping[str, Any], *, require_global: bool = True
) -> ChannelTaxonomy:
    """Parse and strictly validate a `taxonomy.json` dictionary."""
    raw_channels = data.get("channels")
    if not isinstance(raw_channels, list):
        raise ValidationError("taxonomy JSON must contain a 'channels' list")
    channels: list[TaxonomyChannel] = []
    for entry in raw_channels:
        if not isinstance(entry, Mapping):
            raise ValidationError("each taxonomy channel entry must be an object")
        slug = entry.get("slug")
        label = entry.get("label")
        raw_scan = entry.get("scan", "always" if slug == "global" else "matched")
        rationale = entry.get("rationale", "")
        raw_samples = entry.get("sample_legacy_ids", [])
        if not isinstance(slug, str) or not isinstance(label, str):
            raise ValidationError("channel entry requires string 'slug' and 'label'")
        if not isinstance(raw_scan, str):
            raise ValidationError(f"invalid scan mode {raw_scan!r} for {slug!r}")
        if not isinstance(rationale, str):
            raise ValidationError(f"rationale for {slug!r} must be a string")
        if not isinstance(raw_samples, list) or not all(
            isinstance(s, str) for s in raw_samples
        ):
            raise ValidationError(
                f"sample_legacy_ids for {slug!r} must be a list of strings"
            )
        clean_slug = slug.strip()
        clean_label = label.strip()
        scan = _validate_channel_meta(clean_slug, clean_label, raw_scan)
        channels.append(
            TaxonomyChannel(
                slug=clean_slug,
                label=clean_label,
                scan=scan,
                rationale=rationale.strip(),
                sample_legacy_ids=tuple(s.strip() for s in raw_samples if s.strip()),
            )
        )
    ordered = sorted(channels, key=lambda c: channel_sort_key(c.slug))
    raw_counts = data.get("pool_counts", {})
    pool_counts: dict[str, int] = {}
    if isinstance(raw_counts, Mapping):
        for k, v in raw_counts.items():
            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                pool_counts[k] = v
    raw_ver = data.get("version", 1)
    ver = raw_ver if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) else 1
    gen_at = data.get("generated_at")
    generated_at = (
        gen_at if isinstance(gen_at, str) and gen_at.strip() else utc_now_rfc3339()
    )
    return validate_taxonomy(
        ChannelTaxonomy(
            version=ver,
            generated_at=generated_at,
            channels=tuple(ordered),
            pool_counts=pool_counts,
        ),
        require_global=require_global,
    )


def save_taxonomy(path: Path, taxonomy: ChannelTaxonomy) -> None:
    """Validate and atomically write `taxonomy.json`."""
    validate_taxonomy(taxonomy)
    atomic_write_json(path, taxonomy_to_dict(taxonomy))


def load_taxonomy(path: Path) -> ChannelTaxonomy:
    """Load and validate a human-reviewed `taxonomy.json` file."""
    return parse_taxonomy_dict(read_json_dict(path, label="taxonomy JSON"))


def _merge_proposed_channels(
    accumulated: dict[str, TaxonomyChannel], proposed: Sequence[TaxonomyChannel]
) -> None:
    for ch in proposed:
        prev = accumulated.get(ch.slug)
        if prev is None:
            accumulated[ch.slug] = ch
            continue
        merged_samples = tuple(
            dict.fromkeys((*prev.sample_legacy_ids, *ch.sample_legacy_ids))
        )[:10]
        accumulated[ch.slug] = TaxonomyChannel(
            slug=ch.slug,
            label=ch.label,
            scan=ch.scan,
            rationale=ch.rationale or prev.rationale,
            sample_legacy_ids=merged_samples,
        )


def cluster_legacy_taxonomy(
    *,
    items: Sequence[LegacyItem],
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None = None,
    output_path: Path | None = None,
    max_items_per_page: int = DEFAULT_MAX_ITEMS_PER_PAGE,
) -> ChannelTaxonomy:
    """Cluster frozen legacy catalog into natural v3 seed channels with no preset count."""
    if max_items_per_page < 1:
        raise ValidationError("max_items_per_page must be >= 1")
    pool_counts = {
        Pool.SYNCED.value: sum(1 for i in items if i.pool is Pool.SYNCED),
        Pool.LOCAL.value: sum(1 for i in items if i.pool is Pool.LOCAL),
    }

    seat = select_strong_seat(config)
    catalog_lines = [
        render(
            "memory/rebuild_cluster#entry",
            id=item.id,
            pool=item.pool.value,
            line=item.catalog_line,
        )
        for item in items
    ]
    accumulated: dict[str, TaxonomyChannel] = {}

    for page_idx in range(0, len(catalog_lines), max_items_per_page):
        page_lines = catalog_lines[page_idx : page_idx + max_items_per_page]
        existing_list = sorted(
            accumulated.values(), key=lambda c: channel_sort_key(c.slug)
        )
        prompt = build_taxonomy_prompt(page_lines, existing_channels=existing_list)
        res = run_model_prompt(
            prompt,
            seat=seat,
            config=config,
            runner_override=runner_override,
            call_id=f"rebuild-v3-cluster-p{page_idx // max_items_per_page}",
        )
        if res.error_kind is not None or res.reply is None:
            raise AgentKitMemoryError(
                f"channel clustering runner failed ({res.error_kind}): {res.error_message}"
            )
        parsed, parse_err = _parse_json_reply(
            res.reply,
            expected=dict,
            invalid_prefix="clustering model returned invalid JSON",
            wrong_type_msg="clustering model must return a JSON object",
        )
        if parsed is None:
            raise ValidationError(parse_err)
        page_tax = parse_taxonomy_dict(parsed, require_global=False)
        _merge_proposed_channels(accumulated, page_tax.channels)

    if "global" not in accumulated:
        accumulated["global"] = TaxonomyChannel(
            slug="global",
            label=DEFAULT_GLOBAL_LABEL,
            scan="always",
            rationale="Cross-cutting standing rules and preferences.",
        )

    ordered = tuple(
        sorted(accumulated.values(), key=lambda c: channel_sort_key(c.slug))
    )
    taxonomy = ChannelTaxonomy(
        version=1,
        generated_at=utc_now_rfc3339(),
        channels=ordered,
        pool_counts=pool_counts,
    )
    if output_path is not None:
        save_taxonomy(output_path, taxonomy)
    else:
        validate_taxonomy(taxonomy)
    return taxonomy


def format_taxonomy_markdown(taxonomy: ChannelTaxonomy) -> str:
    """Format a concise Markdown summary of `taxonomy.json` for Human Checkpoint 1."""
    header = render(
        "memory/rebuild_taxonomy#header",
        generated_at=taxonomy.generated_at,
        count=len(taxonomy.channels),
        synced=taxonomy.pool_counts.get("synced", 0),
        local=taxonomy.pool_counts.get("local", 0),
    )
    lines = [header, ""]
    for ch in taxonomy.channels:
        samples = ", ".join(ch.sample_legacy_ids[:5])
        suffix = (
            render("memory/rebuild_taxonomy#samples", ids=samples) if samples else ""
        )
        lines.append(
            render(
                "memory/rebuild_taxonomy#channel",
                slug=ch.slug,
                scan=ch.scan,
                label=ch.label,
                samples=suffix,
            )
        )
        if ch.rationale:
            lines.append(render("memory/rebuild_taxonomy#reason", reason=ch.rationale))
    return "\n".join(lines) + "\n"


__all__ = [
    "cluster_legacy_taxonomy",
    "format_taxonomy_markdown",
    "load_taxonomy",
    "parse_taxonomy_dict",
    "save_taxonomy",
    "taxonomy_to_dict",
    "validate_taxonomy",
]
