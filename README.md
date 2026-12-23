# agentkit

Run Claude Code, Codex or Antigravity (`agy`) from a terminal. Manage tasks, share memory, review changes and connect chats from one command. T3 is optional.

## Install

Use Python 3.11 or newer in a virtual environment. From the repository root, run

```sh
python -m pip install .
agentkit --help
agentkit task create --title "Try agentkit" --overview "Read the task list"
agentkit task list
```

Memory, helpers and `agentkit view` read sessions with a separate program for x86-64 Linux. The server of `agentkit store` uses a second one for its decisions. Both are written in [Rattle](https://github.com/anthropics/rattle). Check out Rattle at the commit that `session-reader/MODULE.bazel` names and build its compiler. Then build the programs with [Bazel](https://bazel.build) and put them on your `PATH`. Build them again when you update agentkit.

```sh
(cd session-reader && bazel build --override_module=rattle=<Rattle checkout>/rattle //reader && install -D bazel-bin/reader/reader ~/.local/bin/agentkit-session-reader)
(cd store-core && bazel build --override_module=rattle=<Rattle checkout>/rattle //program && install -D bazel-bin/program/program ~/.local/bin/agentkit-store-core)
```

The core uses the Python standard library. Install `.[discord]` or `.[t3code]` for those [chat adapters](docs/chat.md). [Sandboxed runs](docs/agent.md) need Linux and Bubblewrap. External launch hooks are off unless you set `AGENTKIT_LAUNCH_HOOK` or `AGENT_LAUNCH_HOOK`.

## Share settings across agents

Install Node.js 24 and Rust with Cargo for settings sync. Run the following from the checkout, with Cargo's bin directory on your `PATH`.

```sh
cargo install --locked --path hooks-rs/agent && cargo install --locked --path hooks-rs/helper && cargo install --locked --path hooks-rs/memory
agentkit check
```

Put shared instructions in `~/.agents/AGENTS.md`. If this file is missing, `check` reports it and exits with status 1. `agentkit sync` applies the changes to the agent homes listed by `check`. Use `--home DIR` on both commands to target a separate home. [Sync and hooks](docs/agent.md) explains project settings and custom sources.

All modules start enabled. Set switches in `~/.agentkit/config.json` and run `agentkit sync` to update managed skills and hooks.

```json
{"modules": {"task": true, "memory": false, "review": true, "chat": true, "helper": true}}
```

Disabled commands disappear from help. Background workers omit disabled plugins, and background commands for disabled modules (`helper` and `memory` hooks, sweeps, and drains) exit without doing work. Set a switch to `true` and sync to restore it. Module data stays in place.

[Tasks](docs/task.md) · [Memory](docs/memory.md) · [Review](docs/review.md) · [Chat](docs/chat.md) · [Helpers](docs/helper.md) · [Development](docs/development.md)
