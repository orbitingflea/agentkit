# agentkit

`agentkit` is a command-line suite for running coding agents (Claude Code, Codex, and Antigravity) and giving them shared tools. It covers chat bridges, a Markdown task board, multi-model code review, an issue tracker, cross-agent settings sync, shared memory, background session helpers, and an artifact store. [T3 Code](https://github.com/pingdotgg/t3code) is required only for chat bridges and is optional for every other module.

## Modules

- **[Chat](docs/chat.md)** connects Discord, Zulip, WeCom, live Zoom/Google Meet calls (via Attendee), and a local web UI to agent sessions backed by T3 Code. Agents post, edit, read, and open threads through one command-line interface.
- **[Tasks](docs/task.md)** tracks work in flat Markdown files with `todo`, `in_progress`, `blocked`, and `done` states, plus live status streaming for chat thread titles and dashboards.
- **[Review](docs/review.md)** runs multi-model code review, privacy checks, and custom classifiers on Git diffs or folders inside read-only sandboxes.
- **[Issues](docs/issue.md)** tracks problems, including review findings, as one Markdown file each on one machine that other machines connect to.
- **[Agent runtime and sync](docs/agent.md)** runs stateless sandboxed turns, records a local call ledger, and syncs shared instructions, skills, and hooks across Claude Code, Codex, and Antigravity.
- **[Memory](docs/memory.md)** extracts atomic Markdown facts from session transcripts into local and shared pools and shows relevant items to active sessions.
- **[Docs](docs/doc.md)** manages standalone OKF v0.2 documentation repositories with private remote sync, deterministic checks, git checkpoints, and incremental or folder-refresh patrols.
- **[Helpers](docs/helper.md)** runs event-driven background workers over session transcripts using pluggable Python modules.
- **Artifact store** archives blobs and session transcripts with [aliases](docs/store-aliases.md), [delta uploads](docs/store-uploads.md), and [cold storage](docs/store-cold-archive.md).

## Install

Use Python 3.11 or newer in a virtual environment. The core package has no third-party Python dependencies. Tasks, review, and the chat bridges run in Python without building optional components in this repository.

From the repository root, run:

```sh
python -m pip install .
agentkit --help
```

Install optional extras when you use chat bridges:

```sh
python -m pip install '.[discord]'   # Discord bridge (includes T3 Code client)
python -m pip install '.[discord-voice]'   # Discord voice-channel bridge
python -m pip install '.[t3code]'    # T3 Code, web UI, Zulip, WeCom, or meeting bridge
```

Sandboxed runs (`agentkit run` and `agentkit review`) need Linux and Bubblewrap (`bwrap`), or [Windows 11 and Microsoft MXC](docs/agent.md#windows). `agentkit review` can also run [without a sandbox](docs/review.md#without-a-sandbox) on a disposable machine. External launch hooks stay off unless `AGENTKIT_LAUNCH_HOOK` or `AGENT_LAUNCH_HOOK` is set.

## Quick start

### Task board

```sh
agentkit task create --title "Try agentkit" --overview "Read the task list"
agentkit task list
```

### Discord bridge

Enable the **Message Content** privileged intent for your bot and follow the Discord setup steps in [docs/chat-discord.md](docs/chat-discord.md). Copy [examples/discord.json](examples/discord.json) and replace the placeholder local paths (`data_dir`, `socket_path`), Discord IDs (`guild_ids`, `allowed_user_ids`, `default_channel_id`), and T3 Code project settings, then start the bridge against a running T3 Code server:

```sh
export AGENTKIT_CHAT_DISCORD_TOKEN="<bot-token>"
agentkit chat discord --config /path/to/discord.json
```

To let an agent listen in Discord voice channels, see [docs/chat-discord-voice.md](docs/chat-discord-voice.md). For Zoom and Google Meet calls via Attendee, see [docs/chat-meeting.md](docs/chat-meeting.md).

## Optional components

You need these components only if you use the modules listed under each heading.

### Settings sync and hooks

Settings sync (`agentkit check` and `agentkit sync`), background helpers, and the memory write guard require Node.js 24 and Rust with Cargo. Put Cargo's bin directory on `PATH` and run from the repository root:

```sh
cargo install --locked --path hooks-rs/program
agentkit check
agentkit sync
```

Put shared instructions in `~/.agents/AGENTS.md`. If `~/.agents/AGENTS.md` is missing, `agentkit check` reports it and exits with status 1. `agentkit sync` applies changes to the agent homes listed by `agentkit check`. Pass `--home DIR` to both commands to target a separate home. See [docs/agent.md](docs/agent.md) for project settings and custom sources.

### Module switches

All modules start enabled. To disable a module, set its switch in `~/.agentkit/config.json` and run `agentkit sync`:

```json
{"modules": {"task": true, "memory": false, "review": true, "issue": true, "chat": true, "helper": true}}
```

Disabled commands disappear from `--help`. Background workers omit disabled plugins, and `helper` and `memory` hooks, sweeps, and drains for disabled modules exit without doing work. Setting a switch back to `true` and running `agentkit sync` restores the module with its data intact.

### Session reader, artifact store, chat router, and compactor core

Memory, background helpers, and `agentkit view` read transcripts through `agentkit-session-reader`. The `agentkit store serve`, `agentkit store sync`, `agentkit memory serve` and `agentkit issue serve` commands need `agentkit-store-core`, the chat router needs `agentkit-delivery-core`, and the memory compactor scheduler needs `agentkit-compactor-core`. These programs run on x86-64 Linux and are written in [Rattle](https://github.com/anthropics/rattle).

Check out Rattle at the commit named in `session-reader/MODULE.bazel`, build its compiler, build the programs with [Bazel](https://bazel.build), and put them on `PATH`. Rebuild them after updating `agentkit`.

```sh
(cd session-reader && bazel build --override_module=rattle=<Rattle checkout>/rattle //reader && install -D bazel-bin/reader/reader ~/.local/bin/agentkit-session-reader)
(cd store-core && bazel build --override_module=rattle=<Rattle checkout>/rattle //program && install -D bazel-bin/program/program ~/.local/bin/agentkit-store-core)
(cd delivery-core && bazel build --override_module=rattle=<Rattle checkout>/rattle //program && install -D bazel-bin/program/program ~/.local/bin/agentkit-delivery-core)
(cd compactor-core && bazel build --override_module=rattle=<Rattle checkout>/rattle //program && install -D bazel-bin/program/program ~/.local/bin/agentkit-compactor-core)
```

See [docs/development.md](docs/development.md) to run the test suite and build all components from source.
