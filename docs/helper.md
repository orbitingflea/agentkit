# agentkit-helper

Domain-free background helper runtime with a small plugin contract for coding agents.

## Architecture

`agentkit-helper` runs one hook command and one detached worker per session and helper. Each `[helper.<name>]` owns its workspace mode, launch config (one table or a weighted list with optional `weight`, default `1`), `launches`, `when` cadence, optional `max_context` rotation cap, and optional `stateless = true` mode. The hook evaluates triggers without importing plugins or `agentkit`, queues every due helper atomically (`fsync` + rename) under `$XDG_STATE_HOME/agentkit-helper/` before spawning, and spawns each worker whose non-blocking lock probe succeeds.

Worker spawning uses `systemd-run --user --no-block` so each worker runs in its own user service cgroup. When `systemd-run --user` is unavailable, spawning falls back to a detached `setsid` (`start_new_session`) child. A `setsid` fallback stays inside the caller cgroup, so cgroup teardown (`KillMode=control-group`) can `SIGKILL` it mid-batch; the periodic sweep recovers retained queue files.

External plugins bind via `[plugin.<name>]` (`entry`, `helper`, optional `options`) and export `PLUGIN` (`preamble`, `prompt`, `handle`, `mcp_tools`, optional `requests`) without importing `agentkit-helper`. `Ctx` exposes `events`, `cursor`, `options`, `max_input_tokens`, up to 32 recent keyed `delivered_receipts`, and `final_round`. Stateful helpers share one trigger mark, resumable `agentkit.Session` (reusing the chosen launch, forwarding `context_tokens`, and rotating on `max_context` or `input_too_large`), workspace, and MCP allowlist. Stateless helpers (`stateless = true`) skip resume, sample per call, run `agentkit.run(..., system_prompt=..., store_prompt=False)`, and advance from `mark["committed_line"]`. A stateless plugin with `requests(ctx)` runs `(key, system_prompt, prompt)` items across up to `max_rounds` waves (default `1`) using its held slot plus up to `request_parallelism - 1` spare slots (default `1`), passes `tuple[BatchResult, ...]` to `handle(ctx, results)`, and supports `agentkit_helper_control` returns (`"more_requests"`, `"retry_batch"`). Zero active prompts or requests skip at zero model cost; one runs directly; two or more merge into one JSON-routed turn. Workers commit state before unlinking queued files, retain failures under 60 s backoff, and dead-letter poison files (`*.dead`).

## Setup and CLI

Copy `config.example.toml` to `~/.config/agentkit-helper/config.toml`, configure `[helper.<name>]` and `[plugin.<name>]`, and load `hooks/agentkit-helper.json` in `agentkit`. Enable `systemd/agentkit-helper-sweep.service` and `systemd/agentkit-helper-sweep.timer` (set `Environment=PATH=...` in a user drop-in so `agentkit-helper` and agent CLIs resolve), or run `agentkit helper sweep` every minute from cron for retry wakeups and stale artifact pruning. For lower idle hook latency, build `hooks-rs` (`cargo build --release --manifest-path hooks-rs/Cargo.toml`), put `agentkit-helper-hook` on `PATH` (set `AGENTKIT_HELPER_BIN` if needed), and set `hooks/agentkit-helper.json` `command` to `["agentkit-helper-hook"]`.

- `agentkit helper hook` (or `agentkit-helper-hook`) reads event JSON from stdin, queues due helpers before spawning workers, prints nothing, and exits 0.
- `agentkit helper run <dir>` drains queued batches for `<dir>` under a non-blocking lock.
- `agentkit helper sweep` spawns due queued roots across `$XDG_STATE_HOME/agentkit-helper/` and prunes stale artifacts.

No domain plugins are bundled. Apache 2.0.
