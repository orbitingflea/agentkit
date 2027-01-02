# compactor-core

Formally verified Rattle core for the `agentkit.memory` Compactor scheduler and per-pool backoff state machine.

## Layout

- `backoff/`: per-channel and per-buffer exponential backoff schedules, min-gap gating, channel completion transitions, and stale-state pruning (`backoff/src/lib.rt`, `backoff/specs/`, `backoff/lemmas/Story.antt`).
- `scheduler/`: starvation-free R6 priority scheduler (`decide_stage`), lazy patrol selection (`pick_patrol_channel`), oversized channel selection (`pick_oversized_channel`), and deterministic oldest-first L0 buffer sorting and batching (`scheduler/src/lib.rt`, `scheduler/specs/`, `scheduler/lemmas/Story.antt`).
- `program/`: thin stateless stdin/stdout wire binary `agentkit-compactor-core` wrapping `backoff` and `scheduler` with unit tests (`program/src/main.rt`, `program/src/wire.rt`).

## Proved Properties

- **Backoff bounds and monotonicity** (`backoff/lemmas/Story.antt`): failure delays stay in `[10m, 6h]`, oversized no-progress delays stay in `[1h, 24h]`, and both are monotonically non-decreasing in attempt count.
- **Immediate-retry exclusion** (`backoff/lemmas/Story.antt`, `scheduler/lemmas/Story.antt`): recording a channel failure or buffer item failure strictly advances its retry deadline past `now`, excluding that channel from patrol/oversized selection and that item from eligible L0 batches at `now`.
- **Transient state hygiene** (`backoff/lemmas/Story.antt`): completing a channel clears its cursor, failure count, and retry deadline; `"global"` never accumulates `small_streak`; shrinking to `<= drawer_soft_max` resets no-progress backoff; remaining oversized after an oversized wake pushes `no_progress_until` strictly past `now`, letting L0 buffer flushes run.
- **Pruning completeness** (`backoff/lemmas/Story.antt`): pruning keeps every live entry and drops every stale entry.
- **R6 priority ordering** (`scheduler/lemmas/Story.antt`):
  1. Non-deferred due patrol preempts aged buffer, oversized channels, and high-count buffer.
  2. When patrol is deferred (or not due), aged eligible L0 buffer beats oversized channels, high-count buffer, and deferred patrol.
  3. Eligible oversized channels beat high-count buffer and deferred patrol.
  4. Deferred due patrol still runs as fallback when no urgent buffer or oversized work exists.
- **Deterministic tie-breaking & batch bounds** (`scheduler/lemmas/Story.antt`): `patrol_cmp`, `oversized_cmp`, and `buffer_cmp` are total orders; empty `"global"` is never patrol-eligible; every buffer batch has length `<= buffer_batch_size` and contains only eligible items from the oldest sorted prefix.

## External Assumptions

- Timestamps and intervals are passed as integer microseconds (`u64`) below `u64::MAX - 86_400_000_000`.
- The caller holds the per-pool compactor lock and persists updated state atomically.
- `pool_rank` reflects canonical item pool order (`0 = synced`, `1 = local`, `2 = other`).

## Wire Protocol

Lines are tab-delimited with percent-encoding (`%`, `\t`, `\n`, `\r` as `%25`, `%09`, `%0A`, `%0D`) on string fields and `u64` microseconds for timestamps/durations:

- `is_within_min_gap\t<last_at>\t<min_gap_us>\t<now>` -> `0` or `1`
- `record_channel_failure\t<prog:7>\t<now>\t<has_cursor>\t<cursor>` -> `channel\t<prog:7>`
- `record_channel_page_progress\t<prog:7>\t<new_cursor>` -> `channel\t<prog:7>`
- `record_channel_completed\t<prog:7>\t<member_count>\t<soft_min>\t<soft_max>\t<now>\t<was_oversized>` -> `channel\t<prog:7>`
- `record_buffer_failure\t<item_id>\t<flush_retry_after>\t<failures>\t<now>` -> `buffer\t<item_id>\t<flush_retry_after>\t<failures>`
- `prune` (+ `channel`, `live_channel`, `buffer`, `live_buffer` lines) -> kept `channel\t<slug>` / `buffer\t<item_id>` lines + `done`
- `select_flush\t<batch_size>` (+ `buf` lines) -> `ok\tbatch\t<id>...` or `ok\tidle`
- `select_patrol` (+ `cand` lines) -> `ok\tpatrol\t<slug>\t<checked>` or `ok\tidle`
- `next_unit\t<now>\t<last_run_at>\t<last_patrol_at>\t<min_gap_us>\t<patrol_interval_us>\t<buffer_max_age_us>\t<buffer_high>\t<buffer_batch_size>\t<drawer_soft_max>` (+ `ch` / `buf` lines + `end`) -> either `ok\t<aged_buffer|oversized|high_buffer|idle>...`, or `need_miss_counts` (caller sends `miss\t<slug>\t<count>` lines + `end`, binary replies `ok\tpatrol\t<slug>\t<checked>` or `ok\tidle`).

## Build and Verify

```bash
cd compactor-core
bazel build --jobs=2 //backoff:backoff //scheduler:scheduler //program:program
install -D bazel-bin/program/program out/agentkit-compactor-core
bazel test --jobs=2 //program:program_test
```
