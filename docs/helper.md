# Background helpers

`agentkit-helper-hook` reads a session event from standard input. It queues work for each matching helper and starts a worker. Plugins share that helper's workspace, launch settings and allowed tools.

## Setup

1. Copy [the example](../examples/helper.toml) to `$XDG_CONFIG_HOME/agentkit-helper/config.toml`. The default is `~/.config/agentkit-helper/config.toml`.
2. Set the model, launch types and event rules in `[helper.<name>]`. Replace the example tracker with an installed plugin. Set `entry` to its Python module and `helper` to the helper name in `[plugin.<name>]`. The package includes `agentkit.task.helper_plugin` and `agentkit.memory.helper_plugin`. The memory plugin needs its own helper with `stateless = true`, as in [the memory setup](memory.md#hooks-and-background-helper).
3. Run `agentkit sync` to install [the hook](../src/agentkit/assets/helper/hooks/agentkit-helper.json) for enabled helpers. Run `agentkit helper sweep` every minute with cron, or install the [service](../systemd/agentkit-helper-sweep.service) and [timer](../systemd/agentkit-helper-sweep.timer) as user units and enable `agentkit-helper-sweep.timer`. Include `agentkit` and the agent CLIs in the service's `PATH`.

Build `agentkit-helper-hook` with `cargo build --release --manifest-path hooks-rs/Cargo.toml -p agentkit-helper-hook` and put it on `PATH`. It starts `agentkit helper run <dir>`. Set `AGENTKIT_HELPER_BIN` to the path of the `agentkit` executable to override lookup.

## Work and recovery

The hook checks `launches` and `when` before loading plugins or the agent launcher. It queues events under `$XDG_STATE_HOME/agentkit-helper/` (default `~/.local/state/agentkit-helper/`). Normal T3 threads share one state directory across session rotations; scheduled fresh runs (`scheduled_fresh = true`) stay isolated per session and read only their T3 `runId` (requires T3 Code `runId` session records and view filtering; batches missing `t3_run_id` warn and drop). Only one worker drains a state directory and helper at a time.

With `work_tokens` and `idle_s`, optional `min_work_tokens` (`0 < min_work_tokens <= work_tokens`) keeps short sessions silent even after `idle_s`; once reached, normal `work_tokens` and `idle_s` tail checks apply.

Workers use `systemd-run --user` for an independent service; the `setsid` fallback stays in the caller's cgroup. Progress is saved before removing queued events once every plugin finishes or its skip is logged, decided by `agentkit-session-reader` (unreadable reader retries the batch). Sweep retries pending work and prunes stale files.

## Plugins

A plugin exports `PLUGIN` with `preamble`, `prompt`, `handle`, `mcp_tools` and optional `requests`. `Ctx` supplies events, transcript position, options, input budget, recent delivery receipts and `final_round`.

Helpers share one bounded trace per batch. Standalone sessions point `cursor.path` at a local transcript; T3 threads and scheduled fresh runs set `cursor.path` to `None` with finalized text in `cursor.delta`. A pending voice message keeps the batch queued. Their hook events omit `prompt` so plugins receive the transcription once.

Stateful helpers reuse an `agentkit.agent.Session` and rotate at `max_context` or `input_too_large`. Stateless helpers set `stateless = true` and use `agentkit.agent.run` for each turn. `requests(ctx)` can produce keyed requests for up to `max_rounds` rounds with `request_parallelism` concurrent calls. Both limits default to one. `handle(ctx, results)` can return an object with `agentkit_helper_control` set to `more_requests` or `retry_batch`.
