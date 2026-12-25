# Decisions of shared memory pool synchronization

This program decides shared-pool role admission, CLI URL resolution, owner snapshot serving, copy journal updates, crash-safe idempotent card ingestion, and missing-source deletion for `agentkit memory`. It is written in [Rattle](https://github.com/anthropics/rattle). A proof checker verifies that the code obeys the specifications in `machine/specs/` and the end-to-end theorems in `machine/lemmas/Story.antt`.

The program keeps no files and performs no I/O beyond reading one question from standard input and writing one answer to standard output. `agentkit.memory` holds pool and ingest locks, reads on-disk facts and hashes, invokes `agentkit-memory-pool-sync`, and executes its decision.

## 1. Proven rules (`bazel test //... --jobs=1`)

- **CLI URL resolution (`resolve-url-exact`)**: `synced_url` is preserved if and only if the effective `synced` pool path equals the configured `paths.synced` path and a URL is configured.
- **Pool-role boundary (`copy-blocks-mutations`, `copy-without-url-blocks-extract`, `copy-without-url-blocks-sync`)**:
  - A marked copy (`Copy`) never allows owned mutations (journal writes, git fast-forward/merge, compaction, or serving).
  - A marked copy without `synced_url` refuses shared extraction and copy sync rather than silently queuing cards without a destination.
  - An owned pool (`Owned`) never accepts copy updates or copy initialization.
- **Owner snapshot health (`serve-requires-healthy-owner`)**: The owner serves a snapshot only when the pool is not a copy, its `v3/store.toml` fence is valid, there are no filesystem hazards, and pool contents pass H1–H5 lint.
- **Copy journal safety (`copy-update-requires-clean-copy`)**: A copy commits an owner snapshot diff to its WAL journal only when not owned, `synced_url` is configured, no local filesystem hazards exist, every path is a valid `v3/` path, and changes are non-empty.
- **Card ingestion safety & progress (`owner-always-sound`, `collision-always-rejected`, `crash-retry-recovers`, `legacy-retry-upgrades`, `json-retry-accepts`)**:
  - Across arbitrary sequences of appends, crashes between item commit and receipt write, retries, legacy SHA-256 receipt upgrades, and post-receipt compactions, at most one card hash is ever committed per item ID and every colliding card (`other != card`) is rejected (`reject_id_collision`).
  - After a crash between item commit and receipt write, the next retry of the same card recovers in one step (`write_receipt_and_accept`) and all subsequent retries accept idempotently (`accept_already_received`).
  - Retrying a card with a matching pre-upgrade SHA-256 receipt upgrades it to a JSON receipt in one step (`upgrade_receipt_and_accept`).
- **Missing-source safety (`missing-source-requires-json-receipt`)**: A card with unverified sources is marked for missing-source deletion only when a valid JSON receipt exists, every source failed with `source_not_in_store`, and every current source came from that receipt. Legacy SHA-256 receipts, absent receipts, and corrupt receipts never crash or trigger deletion.

## 2. Internal duties (Python wrapper in `src/agentkit/memory/`)

- Acquire `synced -> local` pool locks and the owner ingest lock before reading state or executing mutations.
- Report on-disk pool state, `verify_v3_store`, `snapshot_pool_v3_files` hazards, `lint_virtual_pool` results, receipt state, and item bytes truthfully.
- Execute the exact decision returned by `agentkit-memory-pool-sync` and fail loud on missing binary, non-zero exit, or unknown answers.
- Authenticate bearer tokens on HTTP endpoints, validate card schemas and `v3/` paths, and write receipts and WAL journals atomically with fsync.

## 3. Outside assumptions

- Normal local filesystem semantics (atomic rename, `flock`, regular files, honest reads).
- Truthful artifact store responses and monotonic system clock.
- Different canonical card payloads have different SHA-256 digests.
- Issued bearer tokens have not leaked.

## Build and test

```sh
(cd memory-pool-sync && bazel test //... --jobs=1)
(cd memory-pool-sync && bazel build //... --jobs=1 && install -D bazel-bin/program/program out/agentkit-memory-pool-sync)
export AGENTKIT_MEMORY_POOL_SYNC_BIN="$PWD/memory-pool-sync/out/agentkit-memory-pool-sync"
```
