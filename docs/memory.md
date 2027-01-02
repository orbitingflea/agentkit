---
type: Guide
title: "agentkit memory"
description: "Configure memory extraction, selection and compaction, and share one pool between machines."
tags: [memory]
sources:
  - id: types
    resource: "../src/agentkit/memory/_types.py"
    title: "Memory types and defaults"
  - id: config
    resource: "../src/agentkit/memory/_config.py"
    title: "Memory host configuration parser"
  - id: cli
    resource: "../src/agentkit/memory/_cli_parser.py"
    title: "Memory command line"
  - id: write
    resource: "../src/agentkit/memory/_write.py"
    title: "Memory write command"
  - id: compactor
    resource: "../src/agentkit/memory/_compactor_tool_state.py"
    title: "Compactor source checks"
  - id: server
    resource: "../src/agentkit/memory/_pool_server.py"
    title: "Shared pool server"
  - id: drain
    resource: "../src/agentkit/memory/_bookmarks.py"
    title: "Session bookmarks and drain order"
  - id: plugin
    resource: "../src/agentkit/memory/helper_plugin.py"
    title: "Memory selector plugin"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-02T14:04:43+00:00
status: stable
---

# agentkit memory

`agentkit memory` is a Markdown memory system for coding agents built on two persistent objects.

1. `Source` is an existing transcript, repository file, document, or URL left in place.
2. `Item` is one atomic Markdown fact (`1..800` chars)[^types] stored in two pools under `<pool>/v3/items/<id>.md`: `synced` (`s-<11-char base32>`) for shared facts and `local` (`l-<11-char base32>`) for machine-local facts.

## How it works

Each item stores YAML frontmatter (`id`, `keywords`, `summary`, `as_of`, `recorded_at`, `sources`) above a Markdown body. Thin channel index files under `<pool>/v3/channels/<slug>.md` group items into `global` (`scan: always`) and domain channels (`scan: matched`); unfiled items surface immediately in the derived L0 buffer. The Python code uses only the Python 3.11+ standard library. The hooks, the write guard and the delivery of selected items also need `agentkit-hooks-runner`, transcript reads need `agentkit-session-reader`, `agentkit memory serve` needs `agentkit-store-core`, and the compactor scheduler needs `agentkit-compactor-core` (on `PATH`, or at `AGENTKIT_COMPACTOR_CORE_BIN`). Built-in runners (`claude`, `codex`, `agy`) import `agentkit.agent` lazily.

- `agentkit.memory.helper_plugin` selects items in three rounds. Round 1 scans the L0 buffer and `global` and ranks the 16 matched channels most likely to help. Round 2 scans the first 12. Both rounds leave out the items that the session already has. Round 3, the check, reads the bodies of all picked items next to the standing rules and the goal of the session, and gives each item a grade from 0 to 10 for how much worse the next step of the agent would turn out without it. Items of grade 3 or higher go to the session inbox with their summary and full body. An item in an open conflict comes with the other items of the conflict and the sources of each. A session often gets nothing. Two experiments chose [the check](experiments/2026-12-31-memory-selector-precision.md) and [the number of channels and the lowest grade](experiments/2027-01-02-memory-selector-recall.md).
- Worker agents look up other items with `agentkit memory list` and `agentkit memory read`, verify conflict citations with `agentkit memory source show`, and leave pool files read-only. A delivered item needs no `read`.
- `agentkit memory write` lets a working agent add one item to the L0 buffer. It finds each `--quote` in the transcript of the session, applies the evidence checks and the write-lint of the Extractor, and stores the item in the same form as an extracted one. `--revises <id>` opens a conflict with the corrected item. The next extraction of the session is told about the item.[^write]
- `agentkit memory move <id> --to <page>` deletes an item once an existing doc page states its fact, so each fact lives in one place. With the three `--keep-*` options it keeps the item and replaces its text with what the page does not state. It writes through `publish()` and refuses items in an unresolved conflict.
- `agentkit-memory-write-guard`, a part of `agentkit-hooks-runner`, blocks file-edit tools and plain shell writes under the configured `synced` and `local` pool roots on `PreTool`. It is a [mistake guard, not a security boundary](guardrails.md). `agentkit memory hook agentkit` reports stale or redirected reads on `PromptSubmit`, repeats on `PostCompact` the full bodies of the items that the session opened with `read` since the last compaction and of the items that it has not received yet, and queues extraction nudges on `PromptSubmit` (lazy), `Stop`, and `PostCompact`.
- A tool-less Extractor appends source-grounded atomic items through a crash-safe write-ahead journal (`publish()`), with optional single-card soft write-lint. Built-in runners reuse the extraction session for corrections within one window, pass `prompt_caching=False` (setting `DISABLE_PROMPT_CACHING=1` on `claude` and a no-op on `codex` and `agy`) to avoid cache-write surcharges on one-shot windows, and start a fresh session for each new window.
- An offline agentic Compactor runs with pool-isolated MCP tools (`list_channels`, `read_channel`, `read_item`, `verify_source`, `apply_operations`) to absorb the L0 buffer, deduplicate, verify contradictions against primary sources with unforgeable receipts, prune obsolete facts, and commit changes through transactional `publish()` via `agentkit memory compact` or `agentkit memory drain --all`.

## Configuration (`~/.config/agentkit-memory/host.toml`)

```toml
[host]
id = "workstation"
tag = "a1"

[paths]
synced = "~/memory-synced"
local = "~/memory-local"
# synced_url = "http://memory-host:8766"  # only on a machine that keeps a copy of the pool
# state_dir = "~/.local/state/agentkit-memory"

[profiles.extractor]
runner = "claude"
model = "claude-haiku-5-5"
effort = "low"

[profiles.compactor]
runner = "claude"
model = "claude-sonnet-4-5"
effort = "high"

[profiles.write_lint]
runner = "claude"
model = "claude-haiku-5-5"
effort = "low"

[extractor]
profile = "extractor"
launches = ["interactive-cli", "acp", "t3-thread"]
delta_tokens_threshold = 30000
idle_fallback_seconds = 600
chunk_step_tokens = 30000
chunk_overlap_tokens = 10000
timeout_seconds = 300
max_concurrency = 4

[write_lint]
enabled = true
model_enabled = false
profile = "write_lint"
timeout_seconds = 15

[compactor]
enabled = true
profile = "compactor"
timeout_seconds = 1200
buffer_high = 20
buffer_max_age_hours = 6
buffer_batch_size = 30
drawer_soft_min = 10
drawer_soft_max = 100
patrol_interval_hours = 4
min_gap_minutes = 10

[sources]
transcript_roots = ["~/.claude/projects", "~/.codex/sessions"]
```

The values shown for `[extractor]`, `[write_lint]` and `[compactor]` are the defaults, apart from `profile`. Without a `[compactor]` table, compaction is off.[^types][^config]

Initialize pools (`v3/store.toml`, `items/`, `channels/global.md`, `conflicts.json`, `redirects.tsv`) before first use.

```bash
agentkit memory init
```

## CLI commands

`agentkit memory` has these commands:[^cli]

```bash
agentkit memory init [--pool synced|local]
agentkit memory list [--channel <slug> | --buffer | --tree] [--json]
agentkit memory read <id> --session <session_id> [--json]
agentkit memory write --session <session_id> --pool synced|local --keywords <text> --summary <text> --body <text> --quote <text>... [--revises <id>...] [--force-reason <text>] [--json]
agentkit memory move <id> --to <page> [--keep-body <text> --keep-summary <text> --keep-keywords <text>] [--json]
agentkit memory source show <id-or-ref> [--json]
agentkit memory lint [--repair-routing] [--json]
agentkit memory nudge --session <session_id> --reason "explicit request"
agentkit memory extract --session <session_id> (--transcript ./session.jsonl | --t3-thread <thread_id>)
agentkit memory compact [--pool synced|local] [--mode auto|flush|patrol] [--channel <slug>] [--push]
agentkit memory drain --all
agentkit memory serve --tokens <tokens.json> [--bind 127.0.0.1] [--port 8766]
agentkit memory stats [--days 7] [--json]
agentkit memory hook agentkit
```

## Share one pool between machines

One machine, the owner, holds the `synced` pool. Every other machine keeps a read-only copy of it and has its own `local` pool. Each machine extracts from its own sessions and decides which cards are shared. Only the owner of a pool compacts it.

The machines also share one `agentkit store`, because the owner checks a card against the transcript that the store holds. On the owner, issue one token for each machine and serve the pool with the same token file:

```bash
agentkit store token issue <name> --tokens tokens.json
agentkit store serve --data-dir <dir> --tokens tokens.json
agentkit memory serve --tokens tokens.json
```

On every machine, including the owner, save the store URL and the token with `agentkit store login --url <url>`, which reads the token from standard input. Both services speak plain HTTP and listen on `127.0.0.1`. To reach them from another machine, use a private network or a proxy with TLS. Any issued token gives access to the whole shared pool.[^server]

On each other machine, set `paths.synced_url` to the URL of the memory service and `paths.synced` to a new directory. Give each machine its own `host.tag`, because card IDs contain it. Then run `agentkit memory init` to fetch the copy.

- Extraction and `write` put a shared card in `<state_dir>/outbox`, upload the transcript of that session to the store (alias `native-trace:<session_id>` or `t3-trace:<thread_id>`), and then send the card. If the store or the owner cannot be reached, the card waits, and the next extraction or `write` with shared cards or `drain --all` sends it. Waiting cards go to the owner and store that the configuration names when they are sent. A card that the owner refuses goes to `<state_dir>/review_needed.jsonl`.
- `drain --all` and every extraction or `write` with shared cards update the copy. The machine sends the version of its copy and gets only the files that differ.
- Commands that change the shared pool, such as `move` and `compact --pool synced`, work only on the owner.
- `source show` and the Compactor read a session from the store if the machine does not have the cited lines. The Compactor deletes a card from another machine if the store does not have its sources either and all of them came with that card.[^compactor]

## Hooks and background helper

Run `agentkit sync global` with memory enabled to install the [memory hooks](../src/agentkit/assets/memory/hooks/) and [memory skill](../src/agentkit/assets/memory/skills/agentkit-memory/SKILL.md). The hooks, the write guard and the delivery of selected items need `agentkit-hooks-runner` (`cargo install --locked --path hooks-rs/program`).

Add this plugin to `~/.config/agentkit-helper/config.toml`:

```toml
[helper.memory]
workspace = "empty"
stateless = true
max_rounds = 3
request_parallelism = 6
launch = { runner = "claude", model = "claude-haiku-5-5", effort = "medium", timeout_seconds = 60, max_input_tokens = 95000, prompt_caching = false }
request_launches = { check = { runner = "claude", model = "claude-opus-5-6", effort = "low", timeout_seconds = 120, prompt_caching = "5m" } }
launches = ["interactive-cli", "acp", "t3-thread", "t3-delegate"]
scheduled_turns = false
when = [
  { events = ["PromptSubmit"], every_s = 60 },
  { events = ["PostTool"], growth_bytes = 20000, every_s = 60 },
]

[plugin.agentkit-memory]
entry = "agentkit.memory.helper_plugin"
helper = "memory"
[plugin.agentkit-memory.options]
rules_files = ["~/.claude/CLAUDE.md", "AGENTS.md"]
# max_channels = 12
# min_grade = 3
```

The helper must have `stateless = true` and no other plugin; otherwise the plugin logs an error and delivers no memory. With `max_rounds` below 3, the same happens in each selection that opens a matched channel.[^plugin]

- `scheduled_turns = false` [skips retrieval](helper.md#work-and-recovery) in turns that a T3 Code scheduled task started. A person's message in the same thread gets memory as usual.
- `request_launches.check` sets the model of the check. Without it, the check uses the model of `launch`.
- `prompt_caching` keeps cache writes cheap. The scans differ for each session, so they would write a cache that nothing reads. Checks share only the rules, and a [5-minute cache](agent.md) costs less to write than a 1-hour cache.
- `rules_files` lists the instruction files that the agent already follows, so that the check rejects items that repeat them. A relative path starts at the root of the repository of the session and must stay in it.
- One selection runs up to `request_parallelism` model calls at once, and all helpers share the [`max_concurrency` slots](helper.md#work-and-recovery), 4 by default. For the example, set `max_concurrency = 12` at the top of the file, before the first table. With 12 channels, two calls at once take about 67 s at the median and four about 47 s. On a small machine, use `max_concurrency = 8` and `request_parallelism = 4`.
- `max_channels` (1 to 16, default 12) is the number of matched channels that round 2 scans. A lower value costs less and misses more useful items.
- `min_grade` (0 to 10, default 3) is the lowest grade that is delivered. With 12 channels in the experiment, grade 3 delivered 7.2 items per run, 48% of them useful, and found 57% of the useful items. Grade 4 delivered 4.0 items, 63% of them useful, and found 42%.
- An invalid `max_channels` or `min_grade` logs a warning, and the default applies.

## Periodic drain and compaction

`agentkit memory drain --all` runs queue GC, reconciles pending snapshot commits, drains ready extraction nudges, and runs at most one due Compactor unit per pool.

Each session has a bookmark in `<state_dir>/bookmarks`. A hook, nudge or extraction writes a `.pending` marker beside the bookmark, and the marker stays until a read finds nothing left to extract. A drain checks every bookmark with a `.pending` marker and the next 8 unmarked ones in turn, so the number of sessions it reads does not grow with the number of old sessions.[^drain] The turn through the unmarked bookmarks finds text written without a hook, restores a missing `.pending` marker on any pending bookmark, and removes bookmarks whose transcript file is gone. A bookmark of a T3 server whose base directory is gone stays, and a drain does not start `t3` for it, so extraction continues if the directory comes back. With 2,400 unmarked bookmarks and the timer below, one full turn takes about 5 hours.

On systemd hosts, install the shipped user units:

```bash
mkdir -p ~/.config/systemd/user ~/.config/systemd/user/agentkit-memory-drain.service.d
cp systemd/agentkit-memory-drain.service systemd/agentkit-memory-drain.timer ~/.config/systemd/user/
```

Because `systemd --user` starts with a minimal `PATH`, add `~/.config/systemd/user/agentkit-memory-drain.service.d/path.conf` exposing `agentkit` and your runner CLIs (`agy`, `claude`, `codex`):

```ini
[Service]
Environment=PATH=/path/to/bin:/usr/local/bin:/usr/bin:/bin
```

Reload and enable the timer, which starts a drain 60 seconds after the previous one ends:

```bash
systemctl --user daemon-reload
systemctl --user enable --now agentkit-memory-drain.timer
```

On non-systemd hosts or for custom `--state-dir` roots, schedule `agentkit memory drain --all [--state-dir <dir>]` with `cron` or `launchd`.

[^types]: Memory types and defaults
[^config]: Memory host configuration parser
[^cli]: Memory command line
[^write]: Memory write command
[^compactor]: Compactor source checks
[^server]: Shared pool server
[^drain]: Session bookmarks and drain order
[^plugin]: Memory selector plugin
