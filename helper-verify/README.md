# Verification models for agentkit helper

This Bazel module formally verifies the core stateful invariants of `agentkit.helper` in [Rattle](https://github.com/anthropics/rattle) and AnTT. It builds no runtime binary and adds no dependency to the Python package; `bazel build //batch:batch` runs the proof checker over every contract and multi-step theorem.

## What is proven

### Coupled per-root batch state machine (`batch/`)

Models the coupled per-root `State` transition machine across `admit`, `deliver_post`, `run_stateful`, `read_snapshot`, `settle`, `retain`, and `_finish_files` in `src/agentkit/helper/_batch.py`, `_reply.py`, `_stateful.py`, `_transcript.py`, and `_root.py`:

- **Receipt key separation and `round_covers` coupling**:
  - Keyed `post.key` entries (including keys starting with `#<digits>`, escaped by shifting leading `#` depth) never collide with keyless ordinal receipt keys (`<plugin>:#<ordinal>`), distinct keyed keys encode injectively, and decoding round-trips keyed receipts while filtering keyless ordinals.
  - When `round_covers()` returns `false` on a new-content batch and invalidates `handled_plugins`, stale `delivered` receipts of invalidated plugins are dropped so their fresh posts are never suppressed, and persisted `handled_*` / `partial_*` metadata is cleared so a subsequent `retain()` cannot keep stale metadata.
  - Meanwhile, unfinished delivery-retry receipts for plugins not in `handled_plugins` are preserved across coalesced files so retry deduplication still holds.
- **Watermark and `talk`/`partial_turn` coupling (no transcript blind spot)**:
  - For a stateful `work_tokens` helper, across any reachable sequence of active turns, skipped rounds, partial failures, rotations (idle, fingerprint, launch, `MAX_TURNS`, `MAX_CONTEXT`), and crashes, `mark.line <= truly_seen_line` and `mark.line <= committed_line` hold invariantly.
  - On the next active turn (whether resumed or rotated to a fresh session), `stateful_cursor_seen` never skips unseen lines between `mark.line` and `committed_line`, and `transcript_context_after` requests backfill from `mark.line` whenever `mark.line < committed_line` (including when `mark.line == 0`).
- **Bounded crash quarantine and two-phase commit safety**:
  - Each `admit()` increments and persists the crash counter before plugin/model execution; `crashes <= max_tries` holds across all reachable executions, and reaching `max_tries` transitions `scan_action` to `QuarantineDead`.
  - Phase 1 of `_finish_files()` commits the bookmark, resets `crashes`, and clears partial-retry state while preserving every pending `delivered` receipt across `CommittedAwaitingUnlink` and `crash_before_unlink` so re-admission on the un-unlinked queue deduplicates (`SkipDuplicate`); Phase 2 unlinks queue files and clears receipts.

## What is assumed

- Python callers translate persisted JSON state, queue files, and `session-reader` answers faithfully into these decision rules.
- `session-reader` buffers at most `DEFAULT_TAIL_MAX_ITEMS` (500) shown entries / 2 MiB per read window (silent records such as progress entries do not consume shown-entry capacity); if more than 500 shown entries accumulate across skipped rounds, `session-reader` truncates older shown entries and prepends an omitted-entries notice.
- `Root.lock()` serializes workers and `Root.prune()` on the same per-root directory, and `atomic_write_json` performs atomic file replacement.
- Rattle and AnTT are sound.

## Build

```sh
cd helper-verify && bazel build --jobs=1 --disk_cache= //batch:batch
```
