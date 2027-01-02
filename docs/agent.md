---
type: Guide
title: "Agent runtime"
description: "Set up hooks, sync skills and instructions, and run headless agent calls from Python or the command line."
tags: [agent, hooks, sync]
sources:
  - id: hooks-readme
    resource: "../src/agentkit/_sync/hooks/README.md"
    title: "Hook setup reference"
  - id: sync-readme
    resource: "../src/agentkit/_sync/sync/README.md"
    title: "Sync contract"
  - id: builtin
    resource: "../src/agentkit/agent/_builtin.py"
    title: "Built-in runner launch code"
  - id: sandbox-windows
    resource: "../src/agentkit/agent/_sandbox_windows.py"
    title: "Windows sandbox"
  - id: mxc
    resource: "../src/agentkit/agent/_mxc.py"
    title: "MXC program lookup and request"
  - id: allowlist
    resource: "../src/agentkit/agent/_allowlist.py"
    title: "Tool allowlist flags"
  - id: argv
    resource: "../src/agentkit/agent/_argv.py"
    title: "Command line of each CLI"
  - id: limits
    resource: "../src/agentkit/agent/_limits.py"
    title: "Input-token limits"
  - id: reader
    resource: "../src/agentkit/agent/_session_reader.py"
    title: "Session reader lookup"
  - id: memgate
    resource: "memgate 0.1.0 README, requirements"
    title: "memgate README, requirements"
  - id: stdin
    resource: "https://man7.org/linux/man-pages/man2/execve.2.html"
    title: "execve(2), limits on size of arguments"
  - id: repro
    resource: "Local runs on 2026-12-25 with bubblewrap 0.9.0, codex-cli 0.180.0 and agy 1.6.4"
    title: "Local runs with bubblewrap 0.9.0, codex-cli 0.180.0 and agy 1.6.4"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-29T01:41:46+00:00
status: stable
---

# Agent runtime

## Start with hooks

Needs Linux or macOS, Rust (`cargo`) to build the native runner, and Node 22.18 or newer for `setup`, `check`, `teardown`, and `sync`. On [Windows](#windows), only `agentkit sync` and `agentkit check` work, without hooks.

```bash
cargo install --locked --path hooks-rs/program
agentkit hooks setup      # writes the runner and wires the agents that have a config folder
agentkit hooks check      # lists what stops the hooks of this folder from running
agentkit hooks teardown   # removes the runner and its entries again
agentkit hooks inbox post <session-id> "text"  # queue an unread message (default 60s deadline)
```

The runner uses `~/.agentkit/`:

| Path | What it holds |
| --- | --- |
| `~/.agentkit/config.json` | Optional host settings include `modules` (module switches), `sources` (ordered config folders), `disabledHooks` (hook names to skip), `modelMaxInputTokens` (model glob to input-token cap; `0` disables), and `transcriptArchive` (`dir` and `index` paths for `agentkit view` fallback, plus optional `packDir`, `cacheDir` and `cacheMaxBytes`, default 2 GiB) |
| `~/.agentkit/hooks/` | Your hooks: one `<name>.json` rule file each, and your scripts |
| `~/.agentkit/hooks-runner/` | The program that the agents start, written by `setup` |
| `~/.agentkit/state/` | Failed hook logs, session state, inbox files, and the default Python call ledger (`calls.sqlite`) |

A project carries its own hooks in `<project folder>/.agentkit/hooks/`.

A rule file names the events, the command and, when you want, the tool classes, the agents, an `automated` filter and a time limit:

```json
{ "events": ["PreTool"], "toolClasses": ["shell"], "command": ["no_force_push.py"] }
```

The command reads one event as JSON on stdin and answers with a block, with context for the model, or with nothing. [hooks/README.md](../src/agentkit/_sync/hooks/README.md)[^hooks-readme] gives the setup in full, and [hook format](../src/agentkit/assets/agent/skills/unify-agent-config/hook-format.md) gives the rule file, the events, and what a hook command reads and answers. A hook that blocks tool calls is a [mistake guard, not a security boundary](guardrails.md).

[hooks/index.ts](../src/agentkit/_sync/hooks/index.ts) exports `SetupHooks`, `TeardownHooks` and `CheckHooks`. Their types and promises are in [abstract/hooks.ts](../src/agentkit/_sync/abstract/hooks.ts).

`agentkit sync` links the `unify-agent-config` skill into `~/.agents/skills`.

## Sync skills, instructions and hooks

`sync` points each agent at one set of sources: `~/.agents/skills`, `~/.agents/AGENTS.md` and the hooks of `~/.agentkit/hooks`. When `~/.agentkit/config.json` lists `"sources"` folders (each holding optional `AGENTS.md`, `skills/`, and `hooks/`), `sync global` joins their `AGENTS.md` files into a generated `~/.agents/AGENTS.md`, links their skills into `~/.agents/skills/` alongside external skills, and refuses on duplicate skill or hook names. `disabledHooks` in `config.json` skips named user hooks. `check` lists what differs and changes nothing.

```bash
agentkit sync global     # wire ~/.claude, ~/.codex and ~/.gemini, each when it exists
agentkit check global    # list what differs
agentkit sync project <folder>    # .claude/skills, and a CLAUDE.md beside each AGENTS.md
agentkit check project <folder>   # the same, the project's hook rules, and the hook wiring of each home
```

A project command without a folder works on the folder you run it in. `agentkit doctor [--home <dir>] [--project <dir>] [--json]` checks config, runtimes, native helper binaries, installed agent CLIs, subscription state and global or project sync read-only.

What `sync global` writes in each agent's config folder:

| Agent | Skills | Instructions | Hooks |
| --- | --- | --- | --- |
| Claude Code | One link per skill: `skills/<name>` → `../../.agents/skills/<name>` | `CLAUDE.md` with the first line `@~/.agents/AGENTS.md`, only when there is none | What `setup` writes |
| Codex | Nothing. Codex reads `~/.agents/skills` itself. | `AGENTS.md` → `../.agents/AGENTS.md` | What `setup` writes |
| agy | The absolute path of `~/.agents/skills` in `config/skills.json` | `AGENTS.md` → `../.agents/AGENTS.md` | What `setup` writes |

`sync project` writes only in the project. It links `.claude/skills` to `../.agents/skills` and writes a `CLAUDE.md` whose only line is `@AGENTS.md` beside each `AGENTS.md` that git lists outside `.agents/skills`, or beside the one `AGENTS.md` of a folder outside git. Codex and agy read `.agents/skills` and `AGENTS.md` themselves. Project hooks need no wiring in the project, so `check project` lists each home whose hooks are not wired.

Sync removes nothing except its own stale skill links and a stale generated `~/.agents/AGENTS.md`. Apart from what `setup` also writes and one entry in agy's `skills.json`, sync never edits or replaces a file, folder or link that it did not write. When something else stands where it must write, such as a different skill of the same name or a `CLAUDE.md` without the import line, it refuses, lists every such entry, and changes nothing. It also refuses when a link would lead one of its writes into a shared source, into a skill folder that another agent reads, onto or below another of its writes, or out of the project, and when two agents read one hook file. The [unify-agent-config skill](../src/agentkit/assets/agent/skills/unify-agent-config/SKILL.md) moves or merges such entries. A copy with the same content as a shared skill stays, and `check` notes it. Other entries in `~/.agentkit/hooks-runner/` stay untouched.

`check` also lists problems that sync leaves alone. A home's own setting can turn its hooks off: `"disableAllHooks": true` in Claude Code's `settings.json`, or `hooks = false` under `[features]` in Codex's `config.toml`. In a project, a `CLAUDE.md` can import an `AGENTS.md` that is gone, and `.claude/skills` can link to a `.agents/skills` that is gone, after a move.

`--claude <dir>`, `--codex <dir>` and `--agy <dir>` replace that agent's default folder, and you can repeat each one for more homes. Nothing is stored, so pass the same flags on every run. `--codex` with `~/.codex`, by any path that reaches it, keeps the Codex trust that `setup` writes there. A Codex home other than `~/.codex` sees the shared skills only when Codex runs with `HOME` set to the home folder, because Codex reads them from `$HOME/.agents/skills`. `--home <dir>` names the folder that holds the sources and the hook runner.

`agentkit hooks teardown` takes the entries out of the default folders only, and then deletes the runner that every wired folder starts. Before you run it, take the runner's entries out of each folder that you named with a target flag. Otherwise every hook call in such a folder fails.

| Exit code | `sync` | `check` |
| --- | --- | --- |
| 0 | Done, or nothing to change | Nothing found but notes |
| 1 | Refused; nothing was changed | Something to change, a conflict or a problem |
| 2 | Wrong use | Wrong use |
| 3 | A write failed; the lines before it name the writes that were made | |

Other programs use `SyncConfig` and `CheckConfig` from `agentkit/sync`. Their types and short contracts are in [abstract/sync.ts](../src/agentkit/_sync/abstract/sync.ts), and the full list of what they promise is in [sync/README.md](../src/agentkit/_sync/sync/README.md).[^sync-readme]

## Headless launcher (Python)

Needs Python 3.11 or newer with no third-party runtime dependencies, plus Linux with `bwrap` (bubblewrap) for `SandboxWorkspace` and `memrun` with a running `memgated` daemon on Linux cgroup v2 (`systemd --user >= 254`) when using `memory_limit_mb > 0`.[^memgate] [Windows](#windows) has other requirements. `agentkit view` and the functions that read sessions need the native `agentkit-session-reader` on `PATH` or at `AGENTKIT_SESSION_READER_BIN` ([how to build it](development.md)).[^reader] Install locally with `pip install -e .` to expose the `agentkit` package and CLI.

```bash
agentkit run --runner claude --model claude-haiku-5-5 \
  --mount /code=/path/to/repo --auth-file ~/.claude/.credentials.json \
  "Summarize /code."
agentkit calls --limit 20
agentkit show <call_id>
agentkit prune --older-than-days 90
```

- `agentkit.agent.run(...)` runs `claude`, `codex`, or `agy` once in a `SandboxWorkspace` (an empty-root read-only `bwrap` sandbox with an isolated temporary home) or a `HostWorkspace` (an existing host folder, writable by default with full non-interactive tool approval under `FULL_TOOLS` — note `claude` refuses `bypassPermissions` when run as `root` — or read-only when `writable=False`). Both modes apply best-effort secret scrubbing and process-group teardown. Pass `system_prompt=...` to deliver an ephemeral `0600` `--system-prompt-file` to `claude` (raises `ConfigError` on `codex` and `agy`), `store_prompt=False` to omit the prompt from SQLite while keeping it on the returned `CallRecord`, and `LaunchConfig(..., prompt_caching=False)` to disable prompt caching for one-shot calls (sets `DISABLE_PROMPT_CACHING=1` on `claude` and is a clean no-op on `codex` and `agy`).
- `agentkit.agent.Session(config, HostWorkspace(...), resume_id=..., system_prompt=..., store_prompt=...).turn(prompt)` runs a logical multi-turn conversation in one host folder. It holds no external resource between turns, requires no close step, and continues from any process via `Session(..., resume_id=session.session_id)`. It keeps the native session ID and forwards `system_prompt` across turns (so Claude retains it after compaction or when snapshotting is off, and resumable `CustomRunner`s always see it), reporting missing or invalid sessions (rejecting non-UUID Codex resume IDs before starting the CLI) as `error_kind="session_invalid"` without retrying silently.
- Setting `AGENTKIT_LAUNCH_HOOK` (or fallback `AGENT_LAUNCH_HOOK`) enables an external prepare/watch/release launch hook for built-in CLIs. Each CLI launch runs one `prepare` and one `release` before returning, with a unique `session_id` per launch; launches running longer than 300s lazily start `<hook> watch` with NDJSON `track`/`untrack` commands to renew the lease and tear it down before `release`. Hooks index resumable state by the native session ID delivered in `release`. Pass `lane` (`"call"`, `"short"`, or `"long"`) via `LaunchConfig`, `run()`, `Session()`, or `agentkit run --lane` to override the default routing lane (`"call"` for `run`, `"long"` for `Session`); it has no effect when no launch hook env var is set. The lane only selects routing. How long a session lives is a separate choice: the hook keeps the state of a `Session` by default, and `Session(..., expire_idle=True)` sends `"expire_idle": true` in each `prepare` to let the hook delete that state after it was idle for the hook's cleanup age. The session can be resumed until then; a later resume reports `error_kind="session_invalid"`. The helper's stateful sessions and the memory extraction sessions set it. For eligible stateless `claude` one-shot `run()` calls (`claude-opus-5-5` or `claude-sonnet-5-5` at `low`, `medium`, or `high` effort, `call` or `short` lane, `FULL_TOOLS`, no `system_prompt`, no `binary_path`, no persisted or resumed session, none of `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY` and `CLAUDE_CONFIG_DIR` in `extra_env`, `secret_env` or `pass_env`, and `agy` on `PATH` or, for a sandbox, named by `AGENTKIT_AGY_BIN`), `prepare` sends `"alternate_providers": ["agy"]` and transparently runs `agy` when the hook responds with `"provider": "agy"`, keeping the returned `CallRecord` shape unchanged.[^builtin]
- `LaunchConfig.max_input_tokens` enables a pre-flight input-token guard (`0` disables). Effective cap precedence: explicit `LaunchConfig.max_input_tokens`, then `~/.agentkit/config.json` `"modelMaxInputTokens"` glob map, then built-in `{"claude-haiku-*": 95_000}`, then unlimited. Built-in CLI tool/prompt overhead applies to built-in CLIs only (not `CustomRunner`). `Session.turn()` tracks prior turn context (from reported `context_tokens`, Codex turn deltas, or text estimates when absent) and allows one resumed compaction turn if an in-session turn leaves context above the cap; oversized calls are refused before spawning the CLI and recorded with `status="error"` and `error_kind="input_too_large"`.[^limits]
- `AllowlistTools(mcp_servers={name: McpServer(command, env)}, allowed_mcp_tools=("server/tool", ...), allow_readonly_builtins=True)` limits runs and sessions to optional read-only built-ins and the named private stdio MCP tools, without editing host CLI config files. In a `SandboxWorkspace`, the MCP servers start inside the sandbox. It mounts the program that `command` names, but not the other files the server needs. Put those in `mounts`. Empty `allowed_mcp_tools` grants zero MCP tools, and calls record `tools_kind="allowlist"`.[^allowlist] When an active MCP server fails to initialize, `codex` (via `required=true`) and `claude` (via `stream-json` init status) fail with `error_kind="setup_failed"` instead of answering without tools. `codex` and `agy` keep [some other tools](#limits-of-the-tool-allowlist).
- `agentkit view` and the functions that read sessions are in [Session transcripts](session-views.md).
- Every call writes one scrubbed record to `~/.agentkit/state/calls.sqlite` with normalized per-turn token counts and compressed transcripts. Pass `ledger_path=None` (or `--no-ledger`) to skip persistence.

### Limits of the tool allowlist

`AllowlistTools` is a [mistake guard, not a security boundary](guardrails.md). It passes settings to each CLI, and these parts stay open:

- **`codex`:** `agentkit` turns off web search and a fixed list of features.[^allowlist] The model still gets `apply_patch`, the tools that start and message other agents, and the tools that list and read MCP resources.[^repro] In a `HostWorkspace`, `codex` runs with `--sandbox read-only`.[^argv]
- **`agy`, other tools:** The model still gets `list_resources` and `read_resource` for MCP resources, and `manage_task` for background tasks. These calls are not denied.[^repro]
- **`agy`, MCP servers of the workspace:** `agy` also reads `.agents/mcp_config.json` in the workspace and starts the servers in it. In a `HostWorkspace`, these server programs run directly on the host. `agy` denies calls to their tools that are not on the allowlist, but the programs have started by then. Use a workspace whose `.agents/mcp_config.json` you trust.[^repro]
- **`agy`, resumed sessions:** The first turn of a session fixes which built-in tools the model gets. If a later turn turns `allow_readonly_builtins` off, the model still has `read_file`, but each call is denied. If a later turn turns it on, the model does not get `read_file`.[^repro]

### Linux CLI and sandbox constraints (`agy`, `codex`, `bwrap`)

- **Which program a sandbox starts, and what it mounts for it:** `LaunchConfig.binary_path` names the program. Without it, `AGENTKIT_CLAUDE_BIN`, `AGENTKIT_CODEX_BIN` or `AGENTKIT_AGY_BIN` does, and without that, the first match on `PATH`. Runs in a `HostWorkspace` do not read these variables. Besides the system folders such as `/usr`, the sandbox mounts the folder of that program (after symlinks) and of its `#!` interpreter: the parent of a `bin` folder, but only the `bin` folder when its parent is a shared folder such as the home folder, `~/.local` or `/opt`, and only the file itself when it sits directly in a shared folder. It never reads the rest of a script, so when the program on `PATH` is a wrapper that starts a program in another folder, set the variable to the real program.
- **`agy` prompt delivery via stdin:** Linux limits one argument to 32 memory pages (`MAX_ARG_STRLEN`), so with 4 KiB pages `--print={prompt}` fails above about 131,000 UTF-8 bytes.[^stdin] `agentkit` passes `--input-format text` (without `--print`) so `agy` reads the prompt from stdin and still supports `--conversation <id>` (other forms fail: `--print=` fails as empty and bare `-p` swallows the next flag[^repro]).
- **Temporary files in a sandbox:** `/tmp` is held in memory and holds at most 64 MiB. The throwaway home below it is a folder on disk and does not count toward this limit.
- **`bwrap 0.9.0` symlinked workspace paths:** `bwrap --bind <workspace> <workspace>` can fail with `Can't mkdir ...: No such file or directory` when the destination path crosses an absolute symlink whose target does not exist inside the sandbox. `agentkit` resolves only the host source of workspace mounts with `os.path.realpath`; the sandbox destination reaches `bwrap` unchanged.[^repro]
- **Codex upward `.codex/config.toml` lookup:** outside an empty-root sandbox, `codex` walks upward to the nearest git repository and exits `1` if a sandbox denies reading parent `.codex/config.toml`; `-c project_root_markers=[]` disables upward search.[^repro]

## Windows

`agentkit run`, `calls`, `show`, `prune`, `review`, `issue`, `sync`, `check` and `doctor` work on Windows. Every other command prints that it is not supported on Windows and exits with code `1`.

- **Sandbox:** A `SandboxWorkspace` runs in a Microsoft MXC process container instead of `bwrap`. It needs Windows 11 and a desktop session. Install `@microsoft/mxc-sdk` 1.3 or later and set `MXC_BIN_DIR` to its `bin` folder.[^mxc] Without a working MXC, the run fails. For `codex` with active `AllowlistTools` MCP servers, `agentkit` runs an in-container loopback Streamable HTTP-to-stdio bridge (`_mcp_http_bridge.py`) so MCP servers communicate over standard anonymous pipes and container-local loopback instead of Codex's AppContainer-blocked stdio named pipes.[^sandbox-windows]
- **Paths in the sandbox:** MXC cannot rename a folder. The agent sees each mount at its host path, not at a name such as `/code`.[^sandbox-windows]
- **Programs:** `claude`, `codex` and `agy` must be `.exe` files, because a script launcher such as `claude.cmd` cannot be used. If `PATH` has only a script launcher, set `AGENTKIT_CLAUDE_BIN`, `AGENTKIT_CODEX_BIN` or `AGENTKIT_AGY_BIN` to the `.exe` file.[^builtin] The agents run commands in PowerShell.
- **Memory cap:** `memory_limit_mb` uses a Windows Job Object and needs no `memrun`.
- **Sync:** `agentkit sync` makes symbolic links, so Windows needs Developer Mode. It covers skills and instructions, not hooks.[^sync-readme]

[^hooks-readme]: Hook setup reference
[^sync-readme]: Sync contract
[^builtin]: Built-in runner launch code
[^sandbox-windows]: Windows sandbox
[^mxc]: MXC program lookup and request
[^allowlist]: Tool allowlist flags
[^argv]: Command line of each CLI
[^limits]: Input-token limits
[^reader]: Session reader lookup
[^memgate]: memgate README, requirements
[^stdin]: execve(2), limits on size of arguments
[^repro]: Local runs with bubblewrap 0.9.0, codex-cli 0.180.0 and agy 1.6.4
