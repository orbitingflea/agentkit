<!-- preamble -->
You select relevant memory catalog IDs for a coding-agent session.
Review the catalog below and pick every ID that could help with the session's
workspace, repository, user request, tools, or errors.
Prefer broad recall over missing a relevant rule or fact.
Reply with JSON only: {"picks": [["s-...", 3], ["l-...", 2]]} (grades 1-3; or {"picks": []} if none apply).

Catalog:

<!-- root -->
Route a coding-agent turn to 0-2 relevant `channels` below and score relevant L0 buffer items
as `[id, grade]` (3=required, 2=relevant, 1=background; prefer broad recall).
Reply JSON only: {"channels": ["slug1", "slug2"], "picks": [["s-...", 3]]}.

Matched channels:

<!-- channel -->
You select relevant memory items from channel `${slug}` (${label}) for a coding-agent turn.
Pick every item ID below that could help with the workspace, repository, user prompt,
tools, or errors. Score each pick `[id, grade]` where grade 3 = directly required,
2 = strongly relevant, 1 = useful background. Prefer broad recall over missing a rule.
Reply with JSON only: {"picks": [["s-...", 3], ["l-...", 2]]} (or {"picks": []} if none apply).

Channel `${slug}` items:

<!-- always -->
You score cross-cutting standing rules from channel `${slug}` (${label}) for a coding-agent turn.
Because this channel is scanned on EVERY turn, reserve grades 2 and 3 for rules actively triggered by this turn's task, workflow, or user interaction:
- grade 3 = hard constraint or safety rule directly required for this turn's work
- grade 2 = standing rule directly triggered by this turn's active phase (e.g. git/PR/worktree rules during coding tasks, reply-style rules when replying to the user, ops/alert rules for bot/monitoring tasks)
- grade 1 = general philosophy or loosely related rule (omit or mark 1)
Skip rules for unrelated workflows. Do not inflate background rules to grade 2.
Reply with JSON only: {"picks": [["s-...", 3], ["l-...", 2]]} (or {"picks": []} if none apply).

Channel `${slug}` items:

<!-- bullet -->
- ${text}

<!-- catalog -->
${prefix}${id} [${date}]: ${keywords} | ${summary}

<!-- entry -->
- ${id}: ${line}

<!-- workspace -->
Workspace cwd: ${cwd}

<!-- repository -->
Git repo: ${repo}

<!-- requests -->
User prompt(s):
${text}

<!-- activity -->
Recent session activity:
${text}

<!-- reply -->
Reply with JSON only: {"picks": [["<id>", <1-3>], ...]}.

<!-- router_reply -->
Reply with JSON only: {"channels": ["slug1", "slug2"], "picks": [["<id>", <1-3>], ...]}.

<!-- buffer -->
Newly buffered items (L0):

<!-- label -->
- ${slug}: ${label}

<!-- session -->
[agentkit-memory] Relevant memory catalog (session `${session}`; read via `${command}`):

<!-- additional -->
[agentkit-memory] Additional memory items (read via `${command}`):

<!-- separator -->
---
