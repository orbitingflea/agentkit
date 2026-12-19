# Hooks

A hook is a command that an agent runs at a fixed point of its work, such as before a tool call. Claude Code, Codex and the Antigravity CLI (`agy`) each have their own hook file, input and output. This module gives you one format for all three. You write a hook command once, in one rule file, and it reads the same input and gives the same answer on every agent.

The same hooks run in T3 Code threads, in the threads that agents start through T3 Code, and when you start an agent from your own terminal. In each case the agent reads the hook file in its default config folder. An agent that is set up with another config folder runs them only when that folder is wired too; see [Limits](#limits).

The module runs on Linux and macOS. Agents invoke the native `agentkit-hooks-runner` binary directly; `setup`, `teardown`, `check`, and the TypeScript API need Node 22.18 or newer, and building from a checkout needs Rust (`cargo`).

- This page says how to set the hooks up, where things live, how project hooks work, and the limits.
- [hook-format.md](hook-format.md) says how to write a hook. It gives the rule file, the events, what a hook command reads and answers, and what happens when it fails.
- [`abstract/hooks.ts`](../abstract/hooks.ts) is the interface of the module, as types and seven functions. The two pages say the same in words.

## Set up

Run this from a checkout of this repository:

```bash
cargo build --release --manifest-path hooks-rs/Cargo.toml
node hooks/cli.ts setup
node hooks/cli.ts check
```

`setup` writes a small program, the runner, to `~/.agentkit/hooks-runner/`. It then adds entries that start the runner to each agent's own hook file:

| Agent       | File                                             | Entries                                                                                      |
| ----------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| Claude Code | `~/.claude/settings.json`                        | `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PermissionRequest`, `PostToolUse`, `Stop` |
| Codex       | `~/.codex/hooks.json` and `~/.codex/config.toml` | The same six, plus the trust table Codex needs for each                                      |
| Antigravity | `~/.gemini/config/hooks.json`                    | One hook named `agentkit_hooks` with all six Antigravity events                              |

Every entry and setting that is already in these files stays and still runs. A second `setup` changes nothing. An agent whose config folder does not exist is skipped, and `setup` prints the agents it wired.

Each entry gives the runner 600 seconds, which covers the hooks of one event at the longest time limit of a rule, 590 seconds. The Antigravity `PreInvocation` entry gives it 1,200 seconds, because one such call can run the `PostCompact` hooks and then the `PromptSubmit` hooks. An entry with another time limit, such as one that an older `setup` wrote, differs from what `setup` writes. `check` lists it, and running `setup` again rewrites it.

`teardown` removes exactly these entries and the trust tables of the Codex entries, and deletes `~/.agentkit/hooks-runner/`. Your rules, the rules of your projects and `~/.agentkit/state/` stay. A file that `setup` made stays, with no entries in it. A Codex entry that stood after the runner's entry moves up one place, so `teardown` gives its trust table the new position.

`setup` and `teardown` refuse and change nothing in these cases. Correct the file and run the command again.

- One of the hook files is not a JSON object, or the `hooks` value of the Claude Code or Codex file is not an object.
- The Antigravity hook `agentkit_hooks` holds an entry that `setup` did not write. Give such an entry another name. `teardown` leaves a hook of that name alone when none of its entries is the runner's.
- `~/.agentkit/hooks-runner` exists and is a file or a link.
- `~/.codex/config.toml` keeps hook trust in another form than one `[hooks.state."<key>"]` table per entry, such as an inline table. Codex itself writes one table per entry. `teardown` refuses this only while the runner's Codex entries are there.
- The change would leave two trust tables with one key in `~/.codex/config.toml`, which Codex cannot load. One cause is a trust table of a runner entry whose hash matches neither that entry nor a form that `setup` writes. Delete such a table.
- For `setup` only, one of the six events of the Claude Code or Codex file is not a list.
- For `setup` only, the release `agentkit-hooks-runner` binary has not been built yet, or `~/.agentkit/hooks-runner/agentkit-hooks-runner` is a link or not a regular file.

Each command works on your home folder. `--home <dir>` names another one, and the runner in `<dir>/.agentkit/hooks-runner/` then reads the rules and writes the state under `<dir>`. The commands do not read `CLAUDE_CONFIG_DIR` or `CODEX_HOME`.

`node sync/cli.ts sync global` writes the same runner and entries, and also links the shared skills and instruction files. It can wire more than one config folder per agent; see [Sync](../README.md#sync-skills-instructions-and-hooks). `teardown` does not know those other folders: it takes the entries out of the three default folders only, and deletes the runner that the other folders still start. Take the runner's entries out of the other folders before you run `teardown`.

You do not touch the agents' files again. To add or change a hook, edit a rule file. The next hook call uses it, with no new setup and no new Codex trust.

## Where things live

| Path                                | What it holds                                                                                                            | Who writes it            |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------ |
| `~/.agentkit/config.json`           | Optional `sources` folders (`<source>/hooks/`) and `disabledHooks` list.                                                 | You                      |
| `~/.agentkit/hooks/`                | Your rules, one `<name>.json` file each, and your scripts.                                                               | You                      |
| `<project>/.agentkit/hooks/`        | The rules and scripts of one project.                                                                                    | The project              |
| `~/.agentkit/hooks-runner/`         | The native `agentkit-hooks-runner` binary.                                                                               | `setup`, `teardown`      |
| `~/.agentkit/state/errors.jsonl`    | One line per failed hook run, invalid rule file, and failed wake scan.                                                   | The runner               |
| `~/.agentkit/state/agy/`            | What the runner keeps between the hook calls of an Antigravity conversation.                                             | The runner               |
| `~/.agentkit/state/inbox.lock`      | Permanent SQLite exclusive lock and 24-hour `--key` deduplication table for all inbox operations.                        | `inbox post`, the runner |
| `~/.agentkit/state/wake-scan.lock`  | Permanent non-blocking mutex preventing overlapping `inbox wake-scan` runs.                                              | `inbox wake-scan`        |
| `~/.agentkit/state/inbox/`          | Unread messages (`t3-<sha256>/` for T3 threads, `s-<sha256>/` for raw sessions), active delivery state, and 24h `.txt`.  | `inbox post`, the runner |
| `/tmp/agentkit-hook-context-<uid>/` | Full hook context handoff files when context exceeds an agent's inline limit (or `<home>/.agentkit/state/context/` with `--home`). | The runner |

The runner keeps `~/.agentkit/state/` open only to your user: its folders are 0700 and its files 0600. It does not read, write or remove anything through a link that is in the state folder when it checks the path.

## Check

`node hooks/cli.ts check [folder]` lists each problem that stops the hooks of a folder from running, and exits with code 1 when there is one. Without a folder it checks the folder you run it in.

- The runner or an agent's entries are missing or differ from what `setup` writes, or `setup` would refuse.
- None of `~/.claude`, `~/.codex` and `~/.gemini` exists.
- A rule file of your hooks folder or of the folder's project is invalid.
- The program of a rule is missing or not executable where the runner looks for it.

It also prints the last five lines of `~/.agentkit/state/errors.jsonl` as `recent failure` lines. They are not problems. `check` changes nothing and makes no model call.

## Project hooks

A project can carry its own rules in `<project folder>/.agentkit/hooks/`, with its scripts in the same folder. The format, the events and the failure rule are the same as for your own rules. Nothing is set up per project. The runner looks for the project's folder at each hook call.

The runner starts at the agent's working folder and goes up, folder by folder, to the first one that holds `.agentkit/hooks`. Only this nearest folder is read. Your own hooks folder never counts as a project's, also when a link leads to it.

- **No trust step.** Project rules run as soon as an agent works in the project. A repository that you cloned can so make the agent run its commands. Read a project's `.agentkit/hooks` folder before you start an agent in it.
- **Order.** Your hooks and the project's hooks of one event run at the same time. The answers are merged with your rules first, then the project's. A project rule with the name of one of your rules is a second hook; both run.
- **Programs.** The program of a project rule is found as for your own rules, with the project's hooks folder as the rule's folder. So a relative path with a folder part comes from that folder, and a bare name comes from that folder when the file is there and from `PATH` otherwise.
- **Names.** In the error log a project hook is `project:<name>`, and the line has the project folder.

## T3 thread resume

`resume` sends a prompt to a T3-managed thread through `t3 thread send`:

```bash
node hooks/cli.ts resume --t3-thread <thread-id> --t3-base-dir <dir> "Continue the task"
node hooks/cli.ts resume --idle-only --silent --json --target <opaque-token> "Check inbox"
printf "Continue" | node hooks/cli.ts resume --t3-thread <thread-id> --t3-base-dir <dir> -
```

- Routes strictly to `t3 thread send --base-dir <base_dir> [--idle-only] [--silent] --json -- <thread_id> -`, delivering the prompt on stdin (up to 120,000 characters).
- Requires an explicit `--t3-base-dir` (or `T3CODE_BASE_DIR`) or an opaque `agentkit:t3:v1:...` target token. It never guesses `~/.t3` and refuses non-T3 targets without spawning.
- Verifies T3's JSON response (`threadId`, `delivery`, `status`/`reason`) and fails closed on unexpected output.

## Session inbox and wake scan

External tools can queue plain-text reminders for a running session or a T3-managed thread without starting an extra model turn:

```bash
node hooks/cli.ts inbox post <session-id> "Check the failed test"
node hooks/cli.ts inbox post --t3-thread <thread-id> --t3-base-dir <dir> --wake-after-seconds 60 --json "Check the failed test"
node hooks/cli.ts inbox post --target <opaque-token> --key <idempotency-key> --no-deadline "Check the failed test"
printf "Check the failed test" | node hooks/cli.ts inbox post <session-id> -
node hooks/cli.ts inbox wake-scan --json
```

Options (`--deadline-seconds <n>`, `--deadline-at <iso>`, `--no-deadline`, `--wake-after-seconds <n>`, `--key <idempotency-key>`, `--t3-thread <id>`, `--t3-base-dir <dir>`, `--target <token>`, `--json`, and `--`) stand before the positional arguments so message text can start with `--`.

- **Addressing:** T3 targets (`--t3-thread` or an opaque `agentkit:t3:v1:...` token from `HookEvent.inbox_target`) hash canonical `(baseDir, threadId)` to `t3-<sha256>/`, so messages survive native session rotations such as `/clear` or provider restarts. Raw session ids (which forbid `:`) hash to `s-<sha256>/` and are never woken automatically.
- **Storage and deduplication:** Each post writes one private `0600` message file (up to 64 KiB) under `~/.agentkit/state/inbox/` serialized by the permanent `~/.agentkit/state/inbox.lock` SQLite file. `--key` deduplicates repeated posts for the same target for 24 hours (even after the message is drained), inserting and committing the key row after renaming the message file into place under the same lock (and unlinking the file if commit fails).
- **Delivery:** For non-subagent runs, the runner delivers eligible unread messages oldest first on `PostTool` and `PromptSubmit` (Claude Code and Codex), on `PreInvocation` skipping `/compact` (Antigravity), and on `Stop` once at least one unread message is overdue (default deadline: 60 seconds; on Antigravity, only when `terminationReason` is `NO_TOOL_CALL`). When draining a non-empty `t3-<sha256>/` inbox, the runner checks T3's `statev2.sqlite` read-only and skips the thread inbox if the active run belongs to a scheduled fresh-context provider thread.
- **Confirmation and inline handoff:** When a hook rule blocks an event, inbox messages stay unread. Messages that fit the remaining inline limit (10,000 characters on Claude Code, 64,000 on Codex and Antigravity) are injected inline; larger ones are hard-linked to a 24-hour delivered `.txt` file in the same folder and injected as a file-path pointer. Message files remain at their posted paths until the agent's transcript confirms the batch for the expected hook event (or until stdout finishes when no transcript exists).
- **Periodic wake scan (`inbox wake-scan`):** Cross-platform scanner meant to run on a periodic timer (such as a 60-second systemd user timer or cron). Empty or future-only ticks return immediately without opening any SQLite lock file. When a `t3-*` inbox has a due unread message (`--wake-after-seconds`, up to 7 days), `wake-scan` verifies `target.json` against the folder hash, invokes `ResumeSession` with `idleOnly: true` and `silent: true` outside `inbox.lock`, and records bounded per-message backoff in `wake.json` (`1m`..`1h` up to 10 attempts for transient states, `15m`/`1h`/`6h` up to 4 attempts for `settled`, and immediate stop for `deleted`/`archived`/`thread_not_found`). Unread messages expire after `max(7 days, wakeAt + 24 hours)`.

## Use from code

The package exports the seven functions of [`abstract/hooks.ts`](../abstract/hooks.ts).

```ts
import {
  CheckHooks,
  DrainInbox,
  PostInbox,
  ResumeSession,
  RunHooks,
  SetupHooks,
  TeardownHooks,
} from "agentkit/hooks";
import type { HookEvent, HookReply, HookRule, InboxTargetInput, ResumeResult } from "agentkit/abstract/hooks";
```

| Function                                               | What it does                                                                                                  |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `SetupHooks(homeFolder?)`                              | What `setup` does. Returns the changed files and the wired agents, or why it refused.                         |
| `TeardownHooks(homeFolder?)`                           | What `teardown` does. Returns the changed files, or why it refused.                                           |
| `CheckHooks(cwd, homeFolder?)`                         | What `check` does. Returns the problems and the recent failed runs.                                           |
| `RunHooks(agent, nativeEvent, stdinText, homeFolder?)` | Handles one hook call of an agent: runs matching rules, delivers unread inbox messages, and returns stdout.   |
| `PostInbox(target, text, homeFolder?, options?)`       | Queues one unread message for a session id or T3 target (optional deadline, wake delay, and 24h dedup key).   |
| `DrainInbox(target, homeFolder?)`                      | Atomically claims and returns all unread messages for `target` not in flight, oldest first.                   |
| `ResumeSession(target, text, options?)`                | Sends a prompt to a T3-managed thread via `t3 thread send`; refuses non-T3 targets without spawning.          |

## Limits

- **Antigravity, automatic compaction.** Antigravity compacts after it has run the hook that comes before a model call. So after an automatic compaction the `PostCompact` text reaches the model one call late, at its next call in the same turn or with your next prompt. After a manual `/compact` it arrives before the first call.
- **Antigravity in T3 Code.** The module supports the hook engine of the `agy` program. Set the Antigravity provider's binary path to `agy`, so that T3 Code runs it as `agy acp`. The Antigravity server program that T3 Code installs by default has a different hook engine and is not supported.
- **Generated text.** T3 Code writes titles, commit messages and other generated text in helper runs of an agent. No hook runs there, because a hook could refuse the helper's prompt or change its text. T3 Code starts the Claude Code helper and the Codex helper with all hooks off, also the hooks in the agent's own hook file. A `codex exec` or `claude -p` that you start yourself runs the hooks as usual.
- **Antigravity, generated text.** After `setup`, `~/.gemini/config` holds hooks. T3 Code then does not use the Antigravity CLI for generated text, because the hooks would run in those helper sessions too. Select another model for generated text.
- **Codex trust.** Codex runs a hook entry only at the position it trusted. If you add an entry to `~/.codex/hooks.json` above the runner's entry, run `setup` again. `check` lists this case.
- **Other config folders.** `setup` wires only the three default config folders. A Claude Code that starts with `CLAUDE_CONFIG_DIR`, or a Codex that starts with `CODEX_HOME`, set to another folder runs the hooks only when `sync global` names that folder with `--claude` or `--codex`. This includes a T3 Code provider instance that is set up with its own home folder.
- **Working folder.** `cwd` is the folder the agent reports. On Claude Code it follows a `cd` in a shell call, so the project whose rules run can change within a session.
- **PermissionRequest.** Claude Code and Codex fire it. Antigravity has no such hook.
- **Launch.** The runner finds the agent through `/proc`, or through `ps` where there is no `/proc`, such as on macOS. `ps` joins the arguments with spaces, so an argument with a space in it reads as two. A program that stands between the agent and the runner and is not a shell, `env`, `timeout`, `nice` or `nohup` hides the agent. T3 attribution requires explicit `T3CODE_BASE_DIR` (never guessing `~/.t3` or `T3CODE_HOME`), a T3-managed protocol argv (`claude --input-format stream-json`, `codex app-server`, or `agy acp`), and a direct T3 server ancestor (optionally through T3's launcher proxy, never across a shell or outer agent). Claude Code and Antigravity read `T3CODE_THREAD_ID` from the environment with zero SQLite reads; shared `codex app-server` resolves its thread id read-only from `userdata/statev2.sqlite` or `dev/statev2.sqlite`.

## Tests

The TypeScript contract suites live in `hooks/*.test.ts` and `hooks/tests/*.test.ts`, and native Rust tests live in `hooks-rs/tests/*.rs`. They need the release `agentkit-hooks-runner` binary and the packages in `package.json`, use folders in `/tmp` in place of your home folder, and make no model call.

```bash
cargo build --release --manifest-path hooks-rs/Cargo.toml
npm ci && npm test
cargo test --manifest-path hooks-rs/Cargo.toml
```
