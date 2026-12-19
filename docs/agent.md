# agentkit

One setup for Claude Code, Codex and the Antigravity CLI (`agy`).

Each of these coding agents has its own config folder, hook format, tool wiring and prompt files. A rule that you want on all three must be written three times, and the three copies drift apart. agentkit lets you write each thing once, in one place that all three read, so that the agents behave the same in the same folder.

## The goal

One way to start an agent. You say what you want to run: the folder, the prompt, the tools and the hooks. You do not say which agent program is behind it, and nothing in your setup differs by agent. agentkit starts the right program and passes your tools, hooks and prompts to the place where that program reads them.

## What is here now

| Part | State | Where |
| --- | --- | --- |
| Hooks: one rule format and one hook command format for the three agents | Works | [hooks/](hooks/README.md) |
| Inbox: per-session and T3 thread messages with deadlines, confirmation, and wake scan | Works | [hooks/](hooks/README.md#session-inbox-and-wake-scan) |
| Sync: one command that points the three agents at one set of skills, instruction files and hooks | Works | [below](#sync-skills-instructions-and-hooks) |
| A skill that moves your existing skills, instruction files and hooks into one home | Works | [skills/unify-agent-config/](skills/unify-agent-config/SKILL.md) |
| Tools: one list of MCP servers | Per-call stdio MCP allowlist in Python launcher | [below](#headless-launcher-python) |
| Prompts: one set of instruction files | Sync links them | [below](#sync-skills-instructions-and-hooks) |
| One command that starts any of the three agents | Sandbox runs, host runs, resumable sessions, and call ledger work | [below](#headless-launcher-python) |

## Start with hooks

Needs Linux or macOS, Rust (`cargo`) to build the native runner, and Node 22.18 or newer for `setup`, `check`, `teardown`, and `sync`.

```bash
cargo build --release --manifest-path hooks-rs/Cargo.toml
node hooks/cli.ts setup      # writes the runner and wires the agents that have a config folder
node hooks/cli.ts check      # lists what stops the hooks of this folder from running
node hooks/cli.ts teardown   # removes the runner and its entries again
node hooks/cli.ts inbox post <session-id> "text"  # queue an unread message (default 60s deadline)
```

Everything of agentkit in your home folder is under `~/.agentkit/`:

| Path | What it holds |
| --- | --- |
| `~/.agentkit/config.json` | Optional host config: `sources` (ordered config folders), `disabledHooks` (hook names to skip), `modelMaxInputTokens` (model glob to input-token cap; `0` disables), and `transcriptArchive` (`dir` and `index` paths for `agentkit view` fallback) |
| `~/.agentkit/hooks/` | Your hooks: one `<name>.json` rule file each, and your scripts |
| `~/.agentkit/hooks-runner/` | The program that the agents start, written by `setup` |
| `~/.agentkit/state/` | Failed hook logs, session state, inbox files, and the default Python call ledger (`calls.sqlite`) |

A project carries its own hooks in `<project folder>/.agentkit/hooks/`.

A rule file names the events, the command and, when you want, the tool classes, the agents, an `automated` filter and a time limit:

```json
{ "events": ["PreTool"], "toolClasses": ["shell"], "command": ["no_force_push.py"] }
```

The command reads one event as JSON on stdin and answers with a block, with context for the model, or with nothing. [hooks/README.md](hooks/README.md) gives the setup in full, and [hooks/hook-format.md](hooks/hook-format.md) gives the rule file, the events, and what a hook command reads and answers.

Other programs use the functions of `agentkit/hooks`: `SetupHooks`, `TeardownHooks`, `CheckHooks`, `RunHooks`, `PostInbox`, `DrainInbox` and `ResumeSession`. Their types and promises are in [abstract/hooks.ts](abstract/hooks.ts).

To use the skill, link or copy `skills/unify-agent-config` into `~/.agents/skills`.

## Sync skills, instructions and hooks

`sync` points each agent at one set of sources: `~/.agents/skills`, `~/.agents/AGENTS.md` and the hooks of `~/.agentkit/hooks`. When `~/.agentkit/config.json` lists `"sources"` folders (each holding optional `AGENTS.md`, `skills/`, and `hooks/`), `sync global` joins their `AGENTS.md` files into a generated `~/.agents/AGENTS.md`, links their skills into `~/.agents/skills/` alongside external skills, and refuses on duplicate skill or hook names. `disabledHooks` in `config.json` skips named user hooks. `check` lists what differs and changes nothing.

```bash
node sync/cli.ts sync global     # wire ~/.claude, ~/.codex and ~/.gemini, each when it exists
node sync/cli.ts check global    # list what differs
node sync/cli.ts sync project <folder>    # .claude/skills, and a CLAUDE.md beside each AGENTS.md
node sync/cli.ts check project <folder>   # the same, the project's hook rules, and the hook wiring of each home
```

Run them from this checkout. A project command without a folder works on the folder you run it in.

What `sync global` writes in each agent's config folder:

| Agent | Skills | Instructions | Hooks |
| --- | --- | --- | --- |
| Claude Code | One link per skill: `skills/<name>` → `../../.agents/skills/<name>` | `CLAUDE.md` with the first line `@~/.agents/AGENTS.md`, only when there is none | What `setup` writes |
| Codex | Nothing. Codex reads `~/.agents/skills` itself. | `AGENTS.md` → `../.agents/AGENTS.md` | What `setup` writes |
| agy | The absolute path of `~/.agents/skills` in `config/skills.json` | `AGENTS.md` → `../.agents/AGENTS.md` | What `setup` writes |

`sync project` writes only in the project. It links `.claude/skills` to `../.agents/skills` and writes a `CLAUDE.md` whose only line is `@AGENTS.md` beside each `AGENTS.md` that git lists outside `.agents/skills`, or beside the one `AGENTS.md` of a folder outside git. Codex and agy read `.agents/skills` and `AGENTS.md` themselves. Project hooks need no wiring in the project, so `check project` lists each home whose hooks are not wired.

Sync removes nothing except its own stale skill links, a stale generated `~/.agents/AGENTS.md`, and unused regular `.mjs` files in `~/.agentkit/hooks-runner/`. Apart from what `setup` also writes and one entry in agy's `skills.json`, sync never edits or replaces a file, folder or link that it did not write. When something else stands where it must write, such as a different skill of the same name or a `CLAUDE.md` without the import line, it refuses, lists every such entry, and changes nothing. It also refuses when a link would lead one of its writes into a shared source, into a skill folder that another agent reads, onto or below another of its writes, or out of the project, and when two agents read one hook file. The [unify-agent-config skill](skills/unify-agent-config/SKILL.md) moves or merges such entries. A copy with the same content as a shared skill stays, and `check` notes it. Other entries in `~/.agentkit/hooks-runner/` stay untouched.

`check` also lists problems that sync leaves alone. A home's own setting can turn its hooks off: `"disableAllHooks": true` in Claude Code's `settings.json`, or `hooks = false` under `[features]` in Codex's `config.toml`. In a project, a `CLAUDE.md` can import an `AGENTS.md` that is gone, and `.claude/skills` can link to a `.agents/skills` that is gone, after a move.

`--claude <dir>`, `--codex <dir>` and `--agy <dir>` replace that agent's default folder, and you can repeat each one for more homes. Nothing is stored, so pass the same flags on every run. `--codex` with `~/.codex`, by any path that reaches it, keeps the Codex trust that `setup` writes there. A Codex home other than `~/.codex` sees the shared skills only when Codex runs with `HOME` set to the home folder, because Codex reads them from `$HOME/.agents/skills`. `--home <dir>` names the folder that holds the sources and the hook runner.

`node hooks/cli.ts teardown` takes the entries out of the default folders only, and then deletes the runner that every wired folder starts. Before you run it, take the runner's entries out of each folder that you named with a target flag. Otherwise every hook call in such a folder fails.

| Exit code | `sync` | `check` |
| --- | --- | --- |
| 0 | Done, or nothing to change | Nothing found but notes |
| 1 | Refused; nothing was changed | Something to change, a conflict or a problem |
| 2 | Wrong use | Wrong use |
| 3 | A write failed; the lines before it name the writes that were made | |

Other programs use `SyncConfig` and `CheckConfig` from `agentkit/sync`. Their types and short contracts are in [abstract/sync.ts](abstract/sync.ts), and the full list of what they promise is in [sync/README.md](sync/README.md).

## Headless launcher (Python)

Needs Python 3.11 or newer on POSIX with no third-party runtime dependencies, plus Linux with `bwrap` (bubblewrap) for `SandboxWorkspace` and `memrun` with a running `memgated` daemon on Linux cgroup v2 (`systemd --user >= 254`) when using `memory_limit_mb > 0`. Install locally with `pip install -e .` to expose the `agentkit` package and CLI.

```bash
agentkit run --runner claude --model claude-haiku-5-5 \
  --mount /code=/path/to/repo --auth-file ~/.claude/.credentials.json \
  "Summarize /code."
agentkit calls --limit 20
agentkit show <call_id>
agentkit prune --older-than-days 90
```

- `agentkit.run(...)` runs `claude`, `codex`, or `agy` once in a `SandboxWorkspace` (an empty-root read-only `bwrap` sandbox with an isolated temporary home) or a `HostWorkspace` (an existing host folder, writable by default with full non-interactive tool approval under `FULL_TOOLS` — note `claude` refuses `bypassPermissions` when run as `root` — or read-only when `writable=False`). Both modes apply best-effort secret scrubbing and process-group teardown. Pass `system_prompt=...` to deliver an ephemeral `0600` `--system-prompt-file` to `claude` (raises `ConfigError` on `codex` and `agy`), and `store_prompt=False` to omit the prompt from SQLite while keeping it on the returned `CallRecord`.
- `agentkit.Session(config, HostWorkspace(...), resume_id=..., system_prompt=..., store_prompt=...).turn(prompt)` runs a logical multi-turn conversation in one host folder. It holds no external resource between turns, requires no close step, and continues from any process via `Session(..., resume_id=session.session_id)`. It keeps the native session ID and forwards `system_prompt` across turns (so Claude retains it after compaction or when snapshotting is off, and resumable `CustomRunner`s always see it), reporting missing or invalid sessions (rejecting non-UUID Codex resume IDs before starting the CLI) as `error_kind="session_invalid"` without retrying silently.
- Setting `AGENTKIT_LAUNCH_HOOK` (or fallback `AGENT_LAUNCH_HOOK`) enables an external prepare/watch/release launch hook for built-in CLIs. Each CLI launch runs one `prepare` and one `release` before returning, with a unique `session_id` per launch; launches running longer than 300s lazily start `<hook> watch` with NDJSON `track`/`untrack` commands to renew the lease and tear it down before `release`. Hooks index resumable state by the native session ID delivered in `release`. Pass `lane` (`"call"`, `"short"`, or `"long"`) via `LaunchConfig`, `run()`, `Session()`, or `agentkit run --lane` to override the default routing lane (`"call"` for `run`, `"long"` for `Session`); it has no effect when no launch hook env var is set. For eligible stateless `claude` one-shot `run()` calls (`claude-opus-5-5` or `claude-sonnet-5-5` at `low`, `medium`, or `high` effort, `call` or `short` lane, `FULL_TOOLS`, no `system_prompt`, no `binary_path`, and `agy` on `PATH`), `prepare` sends `"alternate_providers": ["agy"]` and transparently runs `agy` when the hook responds with `"provider": "agy"`, keeping the returned `CallRecord` shape unchanged.
- `LaunchConfig.max_input_tokens` enables a pre-flight input-token guard (`0` disables). Effective cap precedence: explicit `LaunchConfig.max_input_tokens`, then `~/.agentkit/config.json` `"modelMaxInputTokens"` glob map, then built-in `{"claude-haiku-*": 95_000}`, then unlimited. Built-in CLI tool/prompt overhead applies to built-in CLIs only (not `CustomRunner`). `Session.turn()` tracks prior turn context (from reported `context_tokens`, Codex turn deltas, or text estimates when absent) and allows one resumed compaction turn if an in-session turn leaves context above the cap; oversized calls are refused before spawning the CLI and recorded with `status="error"` and `error_kind="input_too_large"`.
- `AllowlistTools(mcp_servers={name: McpServer(command, env)}, allowed_mcp_tools=("server/tool", ...), allow_readonly_builtins=True)` restricts `HostWorkspace` runs and sessions to optional read-only built-ins and only the named private stdio MCP tools, without editing host CLI config files. Empty `allowed_mcp_tools` grants zero MCP tools, and calls record `tools_kind="allowlist"`. Upstream CLI limits apply: `codex` still exposes read-only collaboration and MCP resource tools, and `agy` still exposes MCP resource/task tools, loads workspace `.agents/mcp_config.json` (denying unallowlisted calls), and binds its agent toolset on turn 1 of a session.
- Every call writes one scrubbed record to `~/.agentkit/state/calls.sqlite` with normalized per-turn token counts and compressed transcripts. Pass `ledger_path=None` (or `--no-ledger`) to skip persistence.
- `agentkit view <target>` (and `agentkit.read_session_view(...)`) reads local 3-CLI JSONL transcripts or forwards T3 thread IDs to `t3 thread show` at `messages`, `trace`, or `activity` granularity. When a local transcript path or local thread ID is missing, it can fall back to an externally configured transcript archive via `--archive-dir` / `--archive-index`, `AGENTKIT_TRANSCRIPT_ARCHIVE_DIR` / `AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX`, or `transcriptArchive` (`dir` / `index`) in `~/.agentkit/config.json`. Archive fallback is disabled by default when none of these are set.
- `agentkit view <target> --view messages` includes chat replies with a literal body and a successful send receipt in the transcript. Confirmed edits replace the original text in place. Scripts or incomplete records can leave gaps. Local T3 threads include the current Design Tree after the dialogue. Each stored card appears once in creation order with its reply and direct consolidation links. `--limit` applies to the dialogue. JSON includes the Markdown as `thread.design_tree_markdown` when the tree has cards. Linked environments use the messages returned by their own T3 server.
- `agentkit.estimate_event_work_tokens(event)` estimates scheduling work before projection. It includes full tool arguments and successful outputs, excludes control events and does not measure billed tokens.

## Tests

```bash
cargo build --release --manifest-path hooks-rs/Cargo.toml
npm ci && npm test
cargo test --manifest-path hooks-rs/Cargo.toml
pytest -v
```

The tests use folders in `/tmp` in place of your home folder and make no model call.
