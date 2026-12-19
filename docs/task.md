# agentkit-task

`agentkit-task` is a flat-file Markdown task board and CLI for coding agents. It requires Python 3.11 or newer and has no third-party runtime dependencies.

> **Research prototype.** This project is an early research prototype. Its file format, CLI flags, and Python API may change without notice. We do not promise backward compatibility or active support.

## How it works

Each task is one Markdown file, such as `<root>/t-1.md`, with YAML frontmatter and a Markdown body. A task stores its current snapshot in one of four states: `todo`, `in_progress`, `blocked`, or `done`. Entering `blocked` requires a one-line `ask` for the user, and leaving `blocked` clears `ask`.

`agentkit-task` does not send notifications itself. Mutations and `agentkit task watch` emit change events with a `notify` flag that is `true` only when a task enters `blocked` or changes its `ask` while `blocked`.

## Quick start

```bash
pip install -e .
agentkit task create --title "Fix login timeout" --overview "Users are signed out after five minutes of inactivity; investigate session renewal." --state in_progress --status "Reproducing"
agentkit task list
agentkit task update t-1 --state blocked --ask "Should the timeout be 30s or 60s?"
agentkit task watch
```

Set the storage directory with `--root <dir>` or `AGENTKIT_TASK_ROOT`, and run `agentkit-task --help` for all commands. For coding agents, point your agent to [skills/agentkit-task/SKILL.md](skills/agentkit-task/SKILL.md), or customize its local rules block with `agentkit task render-skill`. For low-privilege background helpers, run `agentkit task state-mcp` to start a stdio MCP server restricted to reads and state updates.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
