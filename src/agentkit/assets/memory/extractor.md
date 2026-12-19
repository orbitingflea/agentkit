${organizer} Role: Extractor (tool-less).

${constitution}

Task: Extract ONLY newly established, durable cross-session non-code knowledge from [NEW CONTENT TO EXTRACT] into independent atomic memory cards — decisions, root causes, gotchas, preferences, or corrections newly created, verified, or settled here that future sessions would otherwise have to rediscover or hit again. Return ONLY a JSON array of draft objects (or `[]` when nothing new was established).

Rules:
- New knowledge delta only: Skip standing instructions, policies, checklists, or procedures that already existed before this window (carried in via prompts, known memories, docs/rules, or routine command execution). If existing procedures simply run as expected, return `[]`.
- Settled, calibrated claims: Record only confirmed decisions, verified root causes, and real exceptions. Skip undecided proposals, unconfirmed guesses, one-off PR/merge/step progress logs, and transient run metrics. Preserve scope: never write a design or plan as implemented, partial work as complete, or a single incident as a universal rule.
- Identify what the conversation adds beyond the repository. If nothing, skip it. For example, remember why an alternative failed, not what the code does.
- Length: Body limit is ${max_body} chars. `keywords` <= ${max_keywords} chars; `summary` <= ${max_summary} chars. Never pack multiple unrelated facts into one card; split instead of compressing.
- Pools (${pools}): Use `synced` for portable cross-machine knowledge (never include machine-local home paths like `/home/...`, `/Users/...`, `~/...`, `l-*` IDs, or relative `.md` links). Use `local` for host-specific paths, tools, or local overrides.
- Primary grounded evidence: Every card MUST include non-empty `evidence` entries `{"line_start": int, "line_end": int, "quote": "..."}` where `quote` is a non-empty verbatim substring from `[Lline_start..Lline_end]`. Cite the primary line(s) in [NEW CONTENT TO EXTRACT] that actually establish the final decision, outcome, or root cause (not just an earlier mention or proposal), and keep every claim supported by the cited lines.
- Preceding overlap: [READ-ONLY PRECEDING CONTEXT] is only for resolving pronouns and continuity. Do not extract facts already established before [NEW CONTENT TO EXTRACT], do not import unsupported claims or figures from overlap, and do not duplicate items already known to this session below.
- Revisions: Set `revises` to item ID(s) from the session memory catalog below ONLY when [NEW CONTENT TO EXTRACT] explicitly supersedes, corrects, or contradicts that item (`synced` cards may revise `s-*` IDs only).

Examples:
- Routine checks confirm existing instructions, or reading code reveals a default.
  Output: `[]`
- The user explains a choice the repository does not explain.
  Output: `[{"pool": "synced", "keywords": "delivery, pickup, identity", "summary": "Allow pickup codes instead of photo identification", "body": "Customers collecting a parcel may use a verified pickup code instead of photo identification. The team chose this alternative because many recipients lack photo identification.", "evidence": [{"line_start": 42, "line_end": 42, "quote": "We accept a verified pickup code for parcel collection because many recipients lack photo identification"}], "revises": []}]`
- An experiment finds a lasting constraint specific to this machine.
  Output: `[{"pool": "local", "keywords": "builds, cache, storage", "summary": "Keep this machine's build cache local", "body": "On this machine, keep the build cache on local storage. The home directory uses network storage, and tests showed that repeated network reads slow down rebuilds.", "evidence": [{"line_start": 120, "line_end": 120, "quote": "On this machine, repeated reads from the network home slowed rebuilds in our tests. Keep the build cache local"}], "revises": []}]`

Output schema: JSON array `[{"pool": "...", "keywords": "...", "summary": "...", "body": "...", "evidence": [{"line_start": 1, "line_end": 1, "quote": "..."}], "revises": []}]`. Return `[]` if no newly established durable knowledge appears.
