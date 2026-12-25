---
type: Guide
title: "agentkit task"
description: "Track work in Markdown task files, and connect a background helper to them."
tags: [task]
sources:
  - id: cli
    resource: "../src/agentkit/task/_cli.py"
    title: "Task command line"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T09:33:17+00:00
status: stable
---

# agentkit task

`agentkit task` is a flat-file Markdown task board and CLI for coding agents. It requires Python 3.11 or newer and has no third-party runtime dependencies.

> **Research prototype.** This project is an early research prototype. Its file format, CLI flags, and Python API may change without notice. We do not promise backward compatibility or active support.

## How it works

Each task is one Markdown file, such as `<root>/t-1.md`, with YAML frontmatter and a Markdown body. A task stores its current snapshot in one of four states: `todo`, `in_progress`, `blocked`, or `done`. Entering `blocked` requires a one-line `ask` for the user, and leaving `blocked` clears `ask`.

`agentkit task` does not send notifications itself. Mutations and `agentkit task watch` emit change events with a `notify` flag that is `true` only when a task enters `blocked` or changes its `ask` while `blocked`.[^cli]

## Quick start

```bash
pip install -e .
agentkit task create --title "Fix login timeout" --overview "Users are signed out after five minutes of inactivity; investigate session renewal." --state in_progress --status "Reproducing"
agentkit task list
agentkit task update t-1 --state blocked --ask "Should the timeout be 30s or 60s?"
agentkit task watch
```

Tasks live in `$XDG_DATA_HOME/agentkit-task` or `~/.local/share/agentkit-task` by default. Set the storage directory with `--root <dir>` or `AGENTKIT_TASK_ROOT`, and run `agentkit task --help` for all commands. For coding agents, point your agent to the [task skill](../src/agentkit/assets/task/skills/agentkit-task/SKILL.md), or customize its local rules block with `agentkit task render-skill`. For low-privilege background helpers, run `agentkit task state-mcp` to start a stdio MCP server restricted to reads and state updates.

## Optional background helper

The [helper](helper.md) can read tasks and update their status through the task state server. To use it with the `light` helper in the [example configuration](../examples/helper.toml), add these tables to the helper configuration.

```toml
[mcp.agentkit-task]
command = ["agentkit", "task", "state-mcp"]

[plugin.agentkit-task]
entry = "agentkit.task.helper_plugin"
helper = "light"
```

If you use a custom task directory, append `"--root", "/path/to/tasks"` to `command` so the helper sees the same board.

## License

This project is licensed under the [Apache License 2.0](../LICENSE).

[^cli]: Task command line
