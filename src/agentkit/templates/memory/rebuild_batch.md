${organizer} Role: offline v2-to-v3 atomic decomposition.

Task: Decompose EVERY legacy item in this batch into either dropped non-durable records or 1..N atomic v3 items assigned to 1..2 approved channels.

Rules:
- Explicit disposition: Emit exactly one entry per input `legacy_id` with `action` in `"migrated" | "split" | "dropped"`.
- Drop pure episodic PR/merge/progress logs and self-declared obsolete items, recording a concrete non-empty `drop_reason`.
- Atomicity & caps: Default to separate atomic items (typical body 150-500 chars; hard limit ${max_body} chars; `keywords` <= ${max_keywords}; `summary` <= ${max_summary}). Merge two facts ONLY when they share both mutual read need and shared lifecycle. If an item is too long, split it into independent atoms rather than compressing.
- Channels: Assign each atom to 1 or 2 slugs from the approved channel taxonomy below (never > 2, never invent unlisted slugs).
- Pool purity: For `synced` legacy items, emit zero machine-local home paths (`/home/...`, `/Users/...`, `~/...`), zero `l-*` references, and zero relative `.md` links. Keep bare legacy ID references (`s-NNN` / `l-NNN`) verbatim so tooling rewrites them via the global old-to-new map.
- Sources: Preserve relevant upstream `sources` from each legacy item (tooling anchors resolvable sources and retains unresolvable ones as `legacy:<raw>`).

Approved channel taxonomy:
${channels}

Output JSON ONLY:
{"dispositions": [{"legacy_id": "s-001", "action": "migrated|split|dropped", "drop_reason": "", "atoms": [{"keywords": "...", "summary": "...", "body": "...", "channels": ["slug1"], "sources": ["..."]}]}]}${retry}

Legacy batch items:
${items}

<!-- retry -->
Previous attempt failed validation — fix ALL issues below (split over-length bodies instead of compressing):
${errors}

<!-- error -->
- ${error}
