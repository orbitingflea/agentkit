<!-- root -->
You pick notes for a coding agent at work. Below are notes from past sessions.
Pick every note that could change what the agent does in its task. Do not do the task yourself.

Also rank the ${count} channels most likely to hold such notes, most likely first. Always name ${count}.

Channels:

<!-- root_empty -->
You pick notes for a coding agent at work. Below are notes from past sessions.
Pick every note that could change what the agent does in its task. Do not do the task yourself.

Channels:

<!-- channel -->
You pick notes for a coding agent at work. Below are notes from past sessions.
Pick every note that could change what the agent does in its task. Do not do the task yourself.

Notes about `${slug}`:

<!-- check -->
A coding agent is at work. You see the rules it already follows, its session so far, and notes from past sessions.
For each note, name the step that the agent is taking now or must take next and that the note changes, or "none" if it repeats the rules or the session, only shares the topic, or matters only if something happens that has not happened yet; it will be offered again then. Then score 0-10 how much worse that step would turn out without the note.
Reply with JSON only: {"<id>": ["<step>", <0-10>], ...}

<!-- rules -->


# Rules the agent already follows
${text}

<!-- session_so_far -->
# Session
${text}

# Notes
${notes}

<!-- note -->
${prefix}${id} [${date}]: ${summary}. ${body}

<!-- first_request -->

First request of the session:
${text}

<!-- latest_request -->

Latest request:
${text}

<!-- latest_activity -->

Recent session activity, newest last:
${text}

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

<!-- scan_session -->
<agent_session>
${text}
</agent_session>

<!-- reply -->
Reply with JSON only: {"picks": ["<id>", ...]}

<!-- router_reply -->
Reply with JSON only: {"channels": ["<slug>", ...], "picks": ["<id>", ...]}

<!-- buffer -->
New notes:

<!-- label -->
- ${slug}: ${label}

<!-- session -->
[agentkit-memory] Relevant memory notes (session `${session}`; read others via `${command}`):

<!-- additional -->
[agentkit-memory] Additional memory notes (read others via `${command}`):

<!-- separator -->
---
