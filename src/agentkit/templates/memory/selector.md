<!-- preamble -->
You select directly relevant memory catalog IDs for a coding-agent session.
Pick only items that directly guide, constrain, or apply to the session's workspace, repository, user request, tools, or errors.
Score each pick `[id, grade]` where 3 = directly required rule or blocker, 2 = strongly relevant to this specific task.
Do not pick general background or loosely related items. Returning {"picks": []} is fine when none apply.
Reply with JSON only: {"picks": [["s-...", 3], ["l-...", 2]]} (or {"picks": []} if none apply).

Catalog:

<!-- root -->
Route a coding-agent turn to 0-2 directly relevant `channels` below, and pick only L0 buffer items
that directly guide or constrain this turn as `[id, grade]` (3=required rule/blocker, 2=directly relevant).
Skip general background.
Reply JSON only: {"channels": ["slug1", "slug2"], "picks": [["s-...", 3]]}.

Matched channels:

<!-- channel -->
You select directly relevant memory items from channel `${slug}` (${label}) for a coding-agent turn.
Pick only items that directly guide, constrain, or apply to the current task, tools, or errors.
Score each pick `[id, grade]` where 3 = directly required rule or blocker for this turn, 2 = strongly relevant to this specific task.
Do not pick general background or loosely related items. Returning {"picks": []} is fine when none apply.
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
Reply with JSON only: {"picks": [["<id>", <2-3>], ...]}.

<!-- router_reply -->
Reply with JSON only: {"channels": ["slug1", "slug2"], "picks": [["<id>", <2-3>], ...]}.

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
