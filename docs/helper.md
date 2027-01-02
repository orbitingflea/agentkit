---
type: Guide
title: "Background helpers"
description: "Configure helpers that react to session events, and write a plugin for them."
tags: [helper, hooks]
sources:
  - id: hook
    resource: "../hooks-rs/helper/src/lib.rs"
    title: "Helper hook"
  - id: config
    resource: "../src/agentkit/helper/_config.py"
    title: "Helper configuration"
  - id: batch
    resource: "../src/agentkit/helper/_batch.py"
    title: "Batch lifecycle"
  - id: stateless
    resource: "../src/agentkit/helper/_stateless.py"
    title: "Stateless helper runner"
  - id: reply
    resource: "../src/agentkit/helper/_reply.py"
    title: "Plugin reply handling"
  - id: sweep
    resource: "../src/agentkit/helper/_cli.py"
    title: "Sweep"
  - id: workers
    resource: "../src/agentkit/helper/_workers.py"
    title: "Worker slots"
  - id: talks
    resource: "../src/agentkit/helper/talks.py"
    title: "Recent talk reader"
  - id: example
    resource: "../examples/helper.toml"
    title: "Example helper configuration"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-02T01:24:57+00:00
status: stable
---

# Background helpers

`agentkit-helper-hook`, a part of `agentkit-hooks-runner`, reads a session event from standard input. It queues work for each matching helper and starts a worker. Plugins share that helper's workspace, launch settings and allowed tools.

## Setup

1. Copy [the example](../examples/helper.toml) to `agentkit-helper/config.toml` under `$XDG_CONFIG_HOME` (default `~/.config`).[^example]
2. Set the model, launch types and event rules in `[helper.<name>]`. Replace the example tracker with an installed plugin: in `[plugin.<name>]`, set `entry` to its module and `helper` to the helper. The package includes `agentkit.task.helper_plugin` and `agentkit.memory.helper_plugin`, which needs [its own stateless helper](memory.md).
3. Run `agentkit sync` to install [the hook](../src/agentkit/assets/helper/hooks/agentkit-helper.json) for enabled helpers. Run `agentkit helper sweep` every minute with cron, or install the [service](../systemd/agentkit-helper-sweep.service) and [timer](../systemd/agentkit-helper-sweep.timer) as user units and enable `agentkit-helper-sweep.timer`. Include `agentkit` and the agent CLIs in the service's `PATH`.

Install the runner with `cargo install --locked --path hooks-rs/program`. `agentkit-helper-hook` starts `agentkit helper run <dir>`, except for a helper with `work_tokens`, which only the sweep starts. The hook skips automated and subagent events.[^hook] Set `AGENTKIT_HELPER_BIN` to the path of the `agentkit` executable to override lookup.

## Work and recovery

The hook checks `launches`, `scheduled_turns` and `when` before loading plugins or the agent launcher. With `scheduled_turns = false` (default `true`), a helper ignores events with `scheduled_turn = true`, which T3 Code marks in turns that a scheduled task started. Such an event neither queues work nor starts a worker. In a shared thread, the helper's next run still reads those turns; fresh scheduled runs (`scheduled_fresh = true`) have separate sessions and T3 `runId` values, so skipped turns are not read by a later run. It queues events under `$XDG_STATE_HOME/agentkit-helper/` (default `~/.local/state/agentkit-helper/`). Normal T3 threads share one state directory across session rotations; scheduled fresh runs stay isolated per session and read only their T3 `runId` (requires T3 Code `runId` session records and view filtering; batches missing `t3_run_id` warn and drop). Only one worker drains a state directory and helper at a time.

`max_concurrency` (default 4, 0 for no limit) limits both the worker processes and the model calls that run at once in a state folder. Each worker holds one lock file in `workers/`.[^workers] The hook and the sweep claim a free lock file for each worker that they start. A claim ends when the worker takes a lock file, or after 30 seconds. When no lock file is free, the hook only queues the event, and the sweep waits up to 45 seconds for one. The sweep divides all pending helper folders between the workers that it starts.[^sweep]

A worker handles its folders in turn. It repeats a folder that keeps getting events for at most 30 seconds from its start, so that other folders get a turn. The next sweep continues with the events that remain.[^sweep]

`work_tokens` needs a positive `idle_s`. With both, optional `min_work_tokens` (`0 < min_work_tokens <= work_tokens`) keeps short sessions silent even after `idle_s`; once reached, normal `work_tokens` and `idle_s` tail checks apply.[^config]

Workers use `systemd-run --user` for an independent service; the `setsid` fallback stays in the caller's cgroup. Progress is saved before removing queued events once every plugin finishes or its skip is logged, decided by `agentkit-session-reader` (unreadable reader retries the batch). Sweep retries pending work and prunes stale files. When a batch fails, each event is timed separately from its first failure of any kind. An event becomes a `.dead` file in the queue folder once that time reaches 55 minutes, or two minutes when the failure is a missing transcript file, while newer events in the same batch remain queued.[^config][^batch]

`active/` in the state folder holds one empty file for each active session folder, with the name of that folder. A session is active when one of its helpers has queued events or state saved in the last six hours, or cannot be read. Sweep visits only these sessions. Once an hour, or when it cannot list `active/`, it visits every session instead, to prune stale files and to add sessions that `active/` lacks.[^sweep] To rebuild the index, remove only `active/.all-sessions`; the next sweep then visits every folder.

## Recent helper sessions

A program that deletes transcripts can ask which agent sessions the helpers used recently.[^talks]

```python
import time

from agentkit.helper.talks import recent_resume_ids

in_use = recent_resume_ids(time.time() - 7200)
```

`state_root` selects another state folder. The call raises `OSError` or `ValueError` when it cannot read a session folder or a state file, and the program must then delete nothing. It reads every helper folder when `since` is more than six hours ago, when the last full sweep is missing or more than two hours old, or when it cannot list `active/`.

## Plugins

A plugin exports `PLUGIN` with `preamble`, `prompt`, `handle`, `mcp_tools` and optional `requests`. `Ctx` supplies events, transcript position, options, input budget, recent delivery receipts and `final_round`.

Helpers share one bounded trace per batch. Standalone sessions point `cursor.path` at a local transcript; T3 threads and scheduled fresh runs set `cursor.path` to `None` with finalized text in `cursor.delta`. `cursor.requests` has the full text of each new user or agent message. A pending voice message keeps the batch queued. Their hook events omit `prompt` so plugins receive the transcription once.

Stateful helpers reuse an `agentkit.agent.Session` and rotate at `max_context` or `input_too_large`. Stateless helpers set `stateless = true` and use `agentkit.agent.run` for each turn. `requests(ctx)` can produce keyed requests for up to `max_rounds` rounds with `request_parallelism` concurrent calls.[^stateless] Both limits default to one.[^config] A request can name a launch with `launch`. The helper table `request_launches` defines each name in the same form as the helper's `launch`, and a name that it does not define uses the helper's `launch`.[^stateless] `handle(ctx, results)` can return an object with `agentkit_helper_control` set to `retry_batch`.[^reply] A stateless plugin with `requests` can also set it to `more_requests`.[^stateless] `requests(ctx)` can return an object with `agentkit_helper_control` set to `send_posts` and the saved `posts` to finish the batch without a model call, or `retry_batch` to retain the batch.[^stateless]

[^hook]: Helper hook
[^config]: Helper configuration
[^batch]: Batch lifecycle
[^stateless]: Stateless helper runner
[^reply]: Plugin reply handling
[^sweep]: Sweep
[^workers]: Worker slots
[^talks]: Recent talk reader
[^example]: Example helper configuration
