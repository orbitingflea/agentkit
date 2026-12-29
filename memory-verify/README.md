# Verification models for agentkit memory

This Bazel module formally verifies the core stateful invariants of `agentkit.memory` in [Rattle](https://github.com/anthropics/rattle) and AnTT. It builds no runtime binary and adds no dependency to the Python package; `bazel build //conflicts:conflicts //journal:journal //drain:drain` runs the proof checker over every contract and multi-step theorem.

## What is proven

### Cross-pool conflict resolution and H7 receipt soundness (`conflicts/`)

Models `OpState._is_live_winner` and `OpState.apply_resolve_conflict` in `src/agentkit/memory/_compactor_plan.py` (dispatched by `_apply_op` in `src/agentkit/memory/_compactor_ops.py`) and `evaluate_conflict_gate`, `_Side.may_retire_for`, and `_require_receipts` in `src/agentkit/memory/_publish_gates.py`:

- Resolving a conflict with `keep_a` or `keep_b` deletes the losing card only if that card belongs to the compactor's pool and the chosen winner is live in its pool (or reachable through a live `synced` redirect target in cross-pool `local` resolution).
- In a cross-pool `local` conflict where the `synced` partner is absent and has no live redirect target, `keep_b` is rejected and never deletes the `local` card.
- In H7 conflict gating, for a previously recorded cross-pool conflict (or an explicitly listed `resolved_pairs` entry; newly recorded conflicts do not require receipts) that is not unchanged (metadata-only updates such as `status` or `recheck_after` with unchanged revisions, `partner_snapshot`, and card bytes are allowed without receipts), whenever a live `synced` partner exists, `effective_rev` selects the partner's live revision over any recorded revision, `find_valid_receipt` selects the newest matching receipt, and the gate allows the write only when that newest receipt matches `(partner.item_id, live_rev)`.
- When `synced_root` is provided and the `synced` partner is live, a stale receipt matching only `recorded_rev` when `live_rev != recorded_rev` is always blocked; local-only publishes without `synced_root` fall back to `recorded_rev`.
- In Python, `evaluate_conflict_gate` sets `is_resolved` only when the `synced` pool loaded cleanly and redirect resolution succeeded without errors, and checks resolved `synced` redirect targets individually only when every target is live; when some targets are missing, it falls back to checking the original partner (or orphaned-partner handling when `is_resolved` holds and neither the partner nor any target is live).

### WAL crash-recovery atomicity and idempotence (`journal/`)

Models `commit_and_apply_journal_locked`, `apply_committed_journal_locked`, and `recover_pending_tx` in `src/agentkit/memory/_journal.py` together with the distinct-path journal construction in `src/agentkit/memory/_publish.py`:

- Tracks both visible (`disk`) and durable (`durable`) store states across `Idle`, `JournalVisible`, `Committed`, `Unlinking`, and `Done` phases, separating volatile file mutations (`apply_op`) from parent-directory syncs (`sync_key`), process crashes, and sudden power losses (which revert `disk` to `durable`).
- For any transaction of unbounded length with distinct target paths matching the pre-transaction store, every reachable execution with arbitrary process crashes and power losses before journal sync, between file updates and `fsync_dir`, during replay, during journal unlink, or after journal unlink preserves `ValidWorld`.
- `step_value` and `replay` model syncing `target.parent` even on `SkipAlreadyApplied` ops (before unlinking the committed journal), so `recover_world` succeeds without a spurious external-mutation error and yields either the exact pre-transaction store or the exact post-transaction store in both `disk` and `durable` (`crash_recovery_atomicity`, `delete_crash_recovery_survives_power_loss`).
- Replaying the committed journal again after all operations are applied is idempotent and yields the exact post-transaction store in both `disk` and `durable`.

### Extraction bookmark and drainer wakeup liveness (`drain/`)

Models `_drain_transcript` and `drain_all` in `src/agentkit/memory/_drain.py`, `record_request`, `capture_batch`, and `TranscriptBatch.publish` in `src/agentkit/memory/_bookmarks.py`, and `_try_spawn_drainer` in `src/agentkit/memory/_spawn.py`:

- Every `publish_bookmark` call only acknowledges a request (`acknowledged`, `quiet`, clearing `stop_at` and `force_extract`) when `settled` holds and `disk_req_id == bm_req_id`; any newer concurrent `request_id` keeps its armed flags unacknowledged.
- Across arbitrary multi-step runs (`World` / `Step` / `Run`) with concurrent triggers arriving during claim, slot wait, capture, extraction, or lock release, `ValidWorld` is preserved and from every reachable `Idle` state with no spawned worker pending, the latest `request_id` is handled (never triggered, acknowledged, or explicitly boundedly deferred by below-threshold idle wait, quota breaker, unreadable stream, or failed extraction).
- A trigger arriving during slot wait forces `capture_decision` to return `RetryNewRequest`; a trigger arriving during extraction forces `after_extract_decision` to return `LoopNextRequest`; and a trigger arriving in the lock-release race window forces `after_unlock_decision` to return `TryReacquireLock`.

## What is assumed

- Python callers translate real pool snapshots, redirect tables, SHA-256 digests, and receipt logs faithfully into these decision rules.
- `publish()` holds `LOCK_EX` on the target pool (and `LOCK_SH` on `synced` for cross-pool `local` writes), deduplicates `FileOp.rel_path`, and verifies CAS preconditions before writing the journal.
- Every pending bookmark has a marker file that `drain_all` lists, so `drain_all` reaches it on each run. The model does not cover the marker or the turn through settled bookmarks.
- `atomic_write_json` and `atomic_write_bytes` fsync temp file contents before `os.replace`/`os.link`, `apply_committed_journal_locked` fsyncs the journal parent directory before applying ops and every skipped or deleted op's parent directory before unlinking the journal, and no external writer mutates pool files concurrently while a journal is pending.
- SHA-256 digests identify distinct file contents without collision.
- Rattle and AnTT are sound.

## Build

See [Development](../docs/development.md). Run the proof targets with:

```sh
cd memory-verify && bazel build --override_module="rattle=$RATTLE/rattle" //conflicts:conflicts //journal:journal //drain:drain
```
