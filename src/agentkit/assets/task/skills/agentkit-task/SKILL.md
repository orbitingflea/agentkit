---
name: agentkit-task
description: Use before starting multi-turn work (coding, bug fixes, design discussions, or explanations) to create or take over a task, and whenever checking, updating, or removing tasks.
---

# Agentkit tasks

`agentkit task` is a shared task board. Each task stores the current snapshot of a piece of ongoing work.

## Scope of Task

A task is a unit of work whose state extends beyond a single agent response and fits one short title. Typical examples:
- Development work such as a bug fix or feature (typically one or a few closely related PRs).
- A multi-turn design discussion with the user.
- Teaching or explaining a topic across multiple turns.

One session can handle many tasks, and one task can span multiple sessions.

## Structure of Task

A task holds the current snapshot, not a history log:
- `title` (max 60 chars): Shortest natural label that lets someone who already knows the context tell this task apart from others (target <= 7 English words or <= 12 Chinese chars). Omit details, dates, paths, numbers, and codenames.
- `overview` (max 400 chars, required on create): A 24-second qualitative summary (target ~60 English words or ~100 Chinese chars) giving a reader with zero background the problem, goal, and current direction. Omit unnecessary technical details, codenames, and raw data.
- `body` (max 5000 chars): Free-form Markdown notes for agents working on the task (paths, links, approach, checklists, detailed progress, outcomes).
- `projects`: Optional list of project labels (typically one).
- `thread_key` (optional): ID of the task's single leader thread (owner of progress and point of contact). On create or takeover, use the thread ID defined by your host's local conventions below; if none applies, leave it empty on create or clear it on takeover.
- `state` is `todo`, `in_progress`, `blocked`, or `done`:
  - `todo`: Not started yet.
  - `in_progress`: Active work. Set `status` (max 150 chars), a one-line progress summary.
  - `blocked`: Paused and waiting on the user (never on background tasks, other agents, or CI). Set `ask` (max 150 chars), a one-line summary of what the user needs to do.
  - `done`: Finished.

Character limits are caps, not targets. When `title` or `overview` runs long, raise the abstraction level and move lower-level details to `body` (or split the task) instead of compressing wording.

<!-- agentkit-task:local-start -->
Match the user's language for `title`, `overview`, `status`, and `ask`.
<!-- agentkit-task:local-end -->

Keep tasks up to date before starting work and whenever the goal, progress, or state changes (set `ask` when `blocked`, clear `status` when `done`). If you follow a playbook or checklist, keep it in `body` and update `status` after each step.

## Board and Chat

Treat the task board and chat as two independent channels with separate audiences, so each must stand on its own. Write cards so a reader on the board understands them without chat history. In chat, never assume the user sees the board, never skip telling them something because it is on a card, and never mention `agentkit task`, task IDs, or tell the user to check a card.

## Commands

```bash
agentkit task list  # non-done tasks; also --all, --state, --project, --thread
agentkit task show <id>
agentkit task create --title "..." --overview "..." --state in_progress --project <label> --thread <thread-id> --status "..." --body -
agentkit task update <id> --state blocked --ask "..."
agentkit task update <id> --state in_progress --thread <thread-id> --status "..."
agentkit task update <id> --state done --clear-status --body "..."
```

`--body -` reads stdin. On create or takeover, pass `--thread <thread-id>` using the thread ID defined by your host's local conventions above; if none applies, omit `--thread` on `create` and pass `--clear-thread` on takeover. `update` replaces passed fields instead of appending, and leaving `blocked` clears `ask` automatically. See `agentkit task --help` or `agentkit task <cmd> --help` for `delete`, `render-skill`, `--clear-*`, and other flags.
