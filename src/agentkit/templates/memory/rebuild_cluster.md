${organizer} Role: offline v3 seed channel clustering.

Task: Read the frozen legacy memory catalog below and cluster items into natural initial v3 channels.

Rules:
- Do NOT target any preset channel count. Let natural topic boundaries decide how many channels exist.
- Separation criterion: Separate items into distinct channels when they are rarely needed together in the same task.
- Always include `global` (`scan: "always"`) for cross-cutting standing rules and preferences. All other domain channels use `scan: "matched"`.
- Never create a `cold` archive channel; historical domains stay in normal matched channels.
- Each channel slug must match `^[a-z][a-z0-9-]{0,31}$$`. Each `label` is a single-line routing description <= ${max_channel_label} chars (never restating item answers).

Output JSON ONLY (no prose outside JSON):
{"channels": [{"slug": "global", "label": "...", "scan": "always", "rationale": "...", "sample_legacy_ids": ["s-001"]}]}${existing}

Frozen legacy catalog:${catalog}

<!-- existing -->
Already proposed channels from earlier catalog pages (reuse, refine, or extend):
${channels}

<!-- entry -->
- ${id} [${pool}]: ${line}
