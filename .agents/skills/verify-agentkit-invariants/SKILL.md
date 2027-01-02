---
name: verify-agentkit-invariants
description: Formally verify stateful invariants in agentkit using Rattle and AnTT proof targets across memory-verify/, review-verify/, chat-verify/, helper-verify/, store-core/, delivery-core/, compactor-core/, and session-reader/, plus lightweight Python boundary tests for store, chat, memory, review, helper, agent, and task. Use before merging or after editing store, chat router or WeCom bridge, memory conflict/H7/WAL/drainer/compactor scheduler, review gate/quorum/verdict, helper batch/root/stateful, session-reader, or task locking code.
---

# Verify agentkit invariants

This skill checks the formal proofs and Python boundary invariants of `agentkit`. Every proof-bearing Rattle library runs in Rattle and AnTT with zero proof escapes (`axiom`, `unproved`, `proved = False`, `sorry`, `unsafe`); the sole declared FFI escape is `reader::command::system` (`unsafe extern "C"`) in `session-reader/reader/src/command.rt`.

## Sync commit and drift check

```yaml
sync_commit: 48eb6bdf4c744a03e8e8652761d50f6a3e0e5cd9
```

Before trusting a clean pass on Python code that is modeled rather than compiled directly from Rattle, check committed, staged, unstaged, and untracked changes against `sync_commit`:

```sh
git diff --stat 48eb6bdf4c744a03e8e8652761d50f6a3e0e5cd9 -- \
  memory-verify/ review-verify/ chat-verify/ helper-verify/ \
  store-core/ delivery-core/ compactor-core/ session-reader/ src/agentkit/
git status --short -- \
  memory-verify/ review-verify/ chat-verify/ helper-verify/ \
  store-core/ delivery-core/ compactor-core/ session-reader/ src/agentkit/
```

Move `sync_commit` forward only after confirming that the Rattle models and specs still match the covered Python code at the new commit and every proof target passes fresh.

## Covered properties, harms, files, and functions

### 1. Memory cross-pool conflict resolution (`memory-verify/conflicts`)

- **Property:** Resolving a conflict with `keep_a` or `keep_b` deletes the losing card only when that card belongs to the compactor's pool and the chosen winner is live in its pool (or reachable via a live `synced` redirect target in a cross-pool `local` conflict).
- **Harm if broken:** A stale or orphaned `synced` card causes the `local` compactor to delete the only surviving `local` memory card, permanently losing user memory.
- **Python code:** `src/agentkit/memory/_compactor_plan.py` (`OpState._is_live_winner`, `OpState.apply_resolve_conflict`, `OpState.remove_item`), `src/agentkit/memory/_compactor_ops.py` (`_apply_op`).
- **Rattle / AnTT proof:** `memory-verify/conflicts/src/lib.rt` (`is_live_winner`, `resolve_conflict`), `memory-verify/conflicts/specs/Base.antt` (`card_live_winner`, `Resolves`), `memory-verify/conflicts/lemmas/Story.antt` (`keep_a_deletes_only_with_live_winner`, `keep_b_deletes_only_with_live_winner`, `cross_pool_keep_b_never_deletes_local_when_synced_absent`).

### 2. Memory H7 live-revision receipt soundness (`memory-verify/conflicts`)

- **Property:** For a previously recorded cross-pool conflict (or an explicitly listed `resolved_pairs` entry; newly recorded conflicts do not require receipts) that is not classified as unchanged (Python treats a previously recorded conflict as unchanged when the record stays present with the same `(rev_a, rev_b)`, `partner_snapshot`, and card bytes, so metadata-only updates such as `status` or `recheck_after` skip receipts), whenever a live `synced` partner exists, the H7 gate computes the partner's effective revision from its live bytes (never falling back to a stale `recorded_rev`), binds both presence and legacy-retirement checks to the newest matching receipt (`last_matching_receipt`), and allows the publish only if that receipt matches `(partner.item_id, live_rev)`.
- **Harm if broken:** A compactor resolves a conflict using a stale receipt from an older `synced` revision, overwriting or retiring cards against outdated facts.
- **Python code:** `src/agentkit/memory/_publish_gates.py` (`evaluate_conflict_gate`, `_Side.may_retire_for`, `_require_receipts`), `src/agentkit/memory/_source.py` (`find_valid_receipt`), `src/agentkit/memory/_conflicts.py` (`resolve_redirect`).
- **Rattle / AnTT proof:** `memory-verify/conflicts/src/lib.rt` (`effective_rev`, `find_valid_receipt`, `may_retire_for`, `lookup_side_receipt`, `h7_cross_pool_gate`), `memory-verify/conflicts/specs/Base.antt` (`effective_rev_of`, `last_matching_receipt`, `side_receipt`, `HasReceipt`, `SideHasReceipt`, `H7Gate`), `memory-verify/conflicts/lemmas/Story.antt` (`h7_live_partner_requires_live_receipt`, `h7_rejects_stale_recorded_rev`).

### 3. Memory WAL crash-recovery atomicity and idempotence (`memory-verify/journal`)

- **Property:** For any transaction of unbounded length with distinct target paths matching the pre-transaction store, across arbitrary process crashes and sudden power losses (modeling visible `disk` separately from `durable` storage across `Idle`, `JournalVisible`, `Committed`, `Unlinking`, and `Done`, including crashing after a file unlink or replace before `fsync_dir(target.parent)`), `recover_pending_tx` succeeds without a spurious external-mutation error, flushes parent directories for skipped ops before unlinking the journal, leaves either the exact pre-transaction store or the exact post-transaction store in both `disk` and `durable`, and stays idempotent across repeated replays.
- **Harm if broken:** A crash mid-publish (or a process crash before `fsync_dir(target.parent)` followed by recovery and power loss) leaves a half-applied pool (reappearing deleted files, dangling channel memberships, missing redirects, or partial merges) or bricks subsequent reads and publishes with false `ExternalMutationError` failures.
- **Python code:** `src/agentkit/memory/_journal.py` (`commit_and_apply_journal_locked`, `apply_committed_journal_locked`, `recover_pending_tx`, `write_locked_pool`, `read_locked_pools`), `src/agentkit/memory/_publish.py` (`publish`).
- **Rattle / AnTT proof:** `memory-verify/journal/src/lib.rt` (`decide_op`, `step_value`), `memory-verify/journal/specs/Base.antt` (`Decides`, `StepsVisible`, `StepsValue`, `DistinctKeys`, `MatchesPre`, `PartiallyApplied`, `apply_all`, `replay`), `memory-verify/journal/specs/World.antt` (`Phase`, `World`, `Step`, `Run`, `recover_world`), `memory-verify/journal/lemmas/Story.antt` (`steps_value_matches_apply_step_fn`, `replay_from_partial_yields_exact_post`, `always_valid`, `crash_recovery_atomicity`, `replay_idempotent_on_post`, `delete_crash_recovery_survives_power_loss`).

### 4. Memory extraction bookmark and drainer wakeup liveness (`memory-verify/drain`)

- **Property:** For immediate-spawn triggers (`Stop`, `PostCompact`, `nudge`), `publish_bookmark` acknowledges a request only when `settled` holds and `disk_req_id == bm_req_id`; across arbitrary multi-step runs with triggers arriving during claim, slot wait, capture, extraction, or lock release, the worker retries or re-acquires so no triggered `request_id` is stranded in an `Idle` state with no spawned worker pending unless explicitly deferred (below-threshold idle wait, quota breaker, unreadable stream, or failed extraction; the model proves no bound on deferral or eventual retry).
- **Harm if broken:** A trigger arriving while the active drainer waits for a concurrency slot or extracts an earlier batch is silently stranded because `_try_spawn_drainer` sees `run_lock` held and the active worker exits without re-checking the newer `request_id`.
- **Python code:** `src/agentkit/memory/_drain.py` (`_drain_transcript`, `drain_all`, `_claim_bookmark_locked`, `_has_newer_trigger`), `src/agentkit/memory/_bookmarks.py` (`record_request`, `capture_batch`, `TranscriptBatch.publish`), `src/agentkit/memory/_spawn.py` (`_try_spawn_drainer`).
- **Rattle / AnTT proof:** `memory-verify/drain/src/lib.rt` (`publish_bookmark`, `capture_decision`, `after_extract_decision`, `after_unlock_decision`), `memory-verify/drain/specs/Base.antt`, `memory-verify/drain/specs/World.antt`, `memory-verify/drain/lemmas/Story.antt` (`always_valid`, `no_lost_wakeup_when_idle`, `publish_never_acks_newer_request`, `slot_wait_trigger_forces_retry`, `extract_trigger_forces_loop`, `release_race_trigger_forces_reacquire`).

### 5. Review verdict monotonicity and fail-closed gate quorum (`review-verify/`)

- **Property:**
  - `verdicts`: Under arbitrary concurrent writes to ledger keys, a `fast` write fills only an empty row, a completed `recheck` supersedes either `fast` outcome (so a `recheck` leak blocks even if a concurrent `fast` check passes), both `recheck` outcomes persist across all later writes, transient push-recheck failures preserve the rebuttal budget, and writes touch only their own key.
  - `quorum`: Over an unbounded seat list, a security gate allows only with a nonempty quorum and a strict lead (`pass > block`; ties block regardless of choice order), and inline `input_too_large` escalation triggers only when an exhausted seat failed with `input_too_large` (never because a recovered fallback seat hit `input_too_large`).
- **Harm if broken:** A concurrent fast clean overrides a stronger recheck leak, a 1–1 classifier tie fails open and lets a secret push through, a recovered fallback error triggers spurious recheck escalation, or a transient failure burns a one-shot rebuttal.
- **Python code:** `src/agentkit/review/_store.py` (`save_privacy_verdict`), `src/agentkit/review/_workflow/flows.py` (`_tally_classify_reports`), `src/agentkit/review/_workflow/privacy.py`, `src/agentkit/review/_workflow/privacy_fast.py` (`run_fast_privacy_stage`), `src/agentkit/review/_egress/git_push_checks.py`.
- **Rattle / AnTT proof:** `review-verify/verdicts/src/lib.rt`, `review-verify/verdicts/specs/Base.antt`, `review-verify/verdicts/lemmas/Story.antt` (`policy_separation`, `transient_preserves_rebuttal`, `recheck_supersedes_fast`, `concurrent_upserts_monotone`, `recheck_is_final`, `leak_survives_late_writes`); `review-verify/quorum/src/lib.rt`, `review-verify/quorum/specs/Base.antt`, `review-verify/quorum/lemmas/Story.antt` (`allow_requires_quorum_and_strict_lead`, `ties_block`, `escalation_requires_failed_slot`, `no_quorum_no_decision`).

### 6. WeCom live-vs-history reconciliation and active-window bounds (`chat-verify/wecom`)

- **Property:** For each group message fingerprint and timestamp, replaying a known callback ID (whether already stored or previously matched to a polled copy across a restart) never creates a spurious unmatched live entry, a `Duplicate` callback store or any `Failed` store leaves coverage and pairing state unchanged (a `Duplicate` history poll can still advance `seen` or consume an unmatched live entry to complete a prior incomplete poll), each pairing consumes at most one eligible occurrence, messages outside the active window `[lo, hi]` never wake, eligible messages keep a pending wake obligation until acknowledged, and a stable history bucket settles its cursor in bounded steps assuming each remaining poll step succeeds.
- **Harm if broken:** A restart callback replay creates a false unmatched live entry that silently drops a distinct later history message, reverse-order poll-then-callback restart replay creates duplicates, or a delayed poll wakes the agent on messages sent after the active window expired.
- **Python code:** `src/agentkit/chat/wecom.py`, `src/agentkit/chat/_wecom_history.py`, `src/agentkit/chat/_core_outbox.py`.
- **Rattle / AnTT proof:** `chat-verify/wecom/src/lib.rt`, `chat-verify/wecom/specs/Base.antt`, `chat-verify/wecom/lemmas/Story.antt` (`replay`, `duplicate`, `failed_callback`, `failed_poll`, `matched_restart`, `pair_live_once`, `outside`, `eligible`, `until_ack`, `durable_replay`, `cannot_close_early`, `progress`).

### 7. Helper coupled batch receipts, watermarks, and crash recovery (`helper-verify/batch`)

- **Property:** Keyed post receipts (`post.key`, including `#<digits>`) never collide with keyless ordinal receipts (`<plugin>:#<ordinal>`); invalidating `handled_plugins` on `round_covers() == false` drops stale receipts only for invalidated plugins and clears partial metadata while preserving unfinished delivery-retry receipts across coalesced files; in stateful `work_tokens` mode, across arbitrary active turns, skipped rounds, partial failures, rotations, and crashes, `mark.line` never leaps past unseen lines (`mark.line <= truly_seen_line` and `mark.line <= committed_line`); and crash counters stay bounded (`<= max_tries` before quarantine) while Phase 1 of `_finish_files` preserves every pending delivery receipt across `crash_before_unlink` until queue unlink.
- **Harm if broken:** Re-run plugins after `round_covers() == false` silently lose new-content posts to stale receipts, a stateful `work_tokens` session rotating after a skipped round skips unseen transcript lines permanently, keyed `#0` posts suppress keyless posts, or crashing before queue unlink causes duplicate post deliveries.
- **Python code:** `src/agentkit/helper/_batch.py`, `src/agentkit/helper/_reply.py`, `src/agentkit/helper/_stateful.py`, `src/agentkit/helper/_transcript.py`, `src/agentkit/helper/_root.py`.
- **Rattle / AnTT proof:** `helper-verify/batch/src/lib.rt`, `helper-verify/batch/specs/Base.antt`, `helper-verify/batch/specs/World.antt`, `helper-verify/batch/lemmas/Story.antt` (`encode_receipt_keyed_never_collides_keyless`, `always_valid`, `invalidated_plugin_fresh_post_never_suppressed`, `unfinished_delivery_retry_deduplicates_across_coalesce`, `scheduled_stateful_no_blind_spot`, `rotation_after_skip_preserves_unseen_watermark`, `bounded_crash_quarantine`, `two_phase_commit_preserves_receipts_until_unlink`, `crash_before_unlink_prevents_duplicate_delivery`).

### 8. Artifact store catalog, reads, and cold-archive sync (`store-core/`)

- **Property:** Catalog mutations isolate owners and preserve artifact identity, token/read checks serve only matching sizes or verified hashes, and cold-archive syncs never delete a local file before a verified empty-cache read-back from the archive.
- **Harm if broken:** Cross-owner overwrites, serving corrupted artifacts, or deleting the sole good copy of an artifact during cold archiving.
- **Python glue:** `src/agentkit/_store_access/_core.py` (`ask`, `follow`), `src/agentkit/store/_storage.py` (`LocalStore`), `src/agentkit/store/_sync.py` (`sync`, `_Steps`), `src/agentkit/store/_server.py` (`StoreRequestHandler`).
- **Rattle / AnTT proof:** `store-core/catalog/` (`//catalog:catalog`), `store-core/reads/` (`//reads:reads`), `store-core/sync/` (`//sync:sync`), and `store-core/program/` (`//program:program`).

### 9. Chat router delivery, restart, and typing signs (`delivery-core/`)

- **Property:** An agent moves past an addressed message only after a completed turn, a post acknowledgement, or joining the thread after that message; every waiting thread has either an active session at work or a thread inspection still due (for example after a restart), except when the router is closed, after a failed turn, or when its log cannot be read (waiting for the next message or restart); restarts preserve these delivery and ownership invariants even if a restart occurs between a change and its save (reloading the last saved rows and clearing active jobs); and each thread has at most one active typing-sign call.
- **Harm if broken:** Silently dropped user messages, stuck threads with no worker, duplicate concurrent turns on one session, or stale typing indicators.
- **Python glue:** `src/agentkit/chat/_router.py` (`Router`), `src/agentkit/chat/_router_core.py` (`DeliveryCore`), `src/agentkit/chat/_router_engine.py`, `src/agentkit/chat/_router_store.py`, `src/agentkit/chat/_store.py`, `src/agentkit/chat/_log.py`.
- **Rattle / AnTT proof:** `delivery-core/history/` (`//history:history`), `delivery-core/desk/` (`//desk:desk`), `delivery-core/signs/` (`//signs:signs`), and `delivery-core/program/` (`//program:program`).

### 10. Session reader bookmarks, pagination, and helper settlement (`session-reader/`)

- **Property:** `bookmark` advances bookmarks monotonically with every prior entry finalized and accounted for (silent, delivered, or omitted) while stopping at pending entries; `pages` establishes strict position ordering across paginated T3 pages (`Follows` allows gaps between positions and does not prove pagination returns every entry); and `settle` advances helper round bookmarks only when every bound plugin completed a covering batch (or was explicitly skipped via `is_hopeless` or `MAX_TRIES`).
- **Harm if broken:** Dropped transcript entries across helper/memory cursors, skipping unfinalized entries, or advancing a helper bookmark past an unhandled plugin.
- **Python glue:** `src/agentkit/agent/_session_reader.py`, `src/agentkit/agent/_session_stream_file.py`, `src/agentkit/agent/_session_stream_t3.py`, `src/agentkit/helper/_batch.py`, `src/agentkit/helper/_transcript.py`.
- **Rattle / AnTT proof:** `session-reader/bookmark/` (`//bookmark:bookmark`), `session-reader/pages/` (`//pages:pages`), `session-reader/settle/` (`//settle:settle`, `Story.antt:none-lost`), and `session-reader/reader/` (`//reader:reader`).

### 11. Memory compactor scheduler and pool backoff (`compactor-core/`)

- **Property:** Per-channel and per-buffer exponential backoffs stay bounded and monotone (`[10m, 6h]` for failures, `[1h, 24h]` for oversized no-progress), immediately excluding a failed channel or buffer item from selection at `now`; completing a channel clears transient cursor/retry state, resets no-progress when `<= drawer_soft_max`, excludes unshrinkable oversized channels so L0 flushes can run, and never increments `small_streak` on `global`; pruning keeps every live entry and drops every stale entry; `decide_stage` obeys R6 priority order (non-deferred due patrol > aged eligible L0 buffer > eligible oversized channel > high-count eligible L0 buffer > deferred due patrol fallback > idle) with total-order tie-breaking, bounded eligible batches, and empty-`global` exclusion.
- **Harm if broken:** Failing channels or buffer items starve healthy peers via head-of-line blocking, an unshrinkable oversized channel starves L0 buffer flushes, deferred patrol starves urgent work or stops running altogether, or stale backoff state leaks forever.
- **Python glue:** `src/agentkit/memory/_compactor_scheduler.py`, `src/agentkit/memory/_compactor.py` (`select_unit`).
- **Rattle / AnTT proof:** `compactor-core/backoff/` (`//backoff:backoff`), `compactor-core/scheduler/` (`//scheduler:scheduler`), and `compactor-core/program/` (`//program:program`, `//program:program_test`).

### 12. Python boundary and glue invariants (`src/agentkit/{store,chat,memory,review,helper,agent,task}`)

- **Property:** Python wrappers honor locking, wire-protocol, redirect-cycle, git-push option/tag parsing, ambiguous save fail-closed handling, synchronous turn-prep locking, `Root.prune` TOCTOU safety, and file-locking duties assumed by the formal models or outside Rattle.
- **Harm if broken:** Even with sound Rattle cores, a broken lock order, `--end-of-options` push-gate bypass, unpeeled nested tag, ambiguous save split-brain, `Root.prune` race, or missing file lock breaks safety at the OS or subprocess boundary.
- **Python code:** `src/agentkit/store/`, `src/agentkit/chat/`, `src/agentkit/memory/`, `src/agentkit/review/` (`_workflow/`, `_egress/`, `_pr/`, `_store.py`), `src/agentkit/helper/` (`_root.py`, `_batch.py`, `_stateful.py`, `_transcript.py`, `_reply.py`), `src/agentkit/agent/`, `src/agentkit/task/` (`_store.py`, `_fs.py`).

## Run the checks

Always verify the Rattle proof targets alone **before** running unit tests, so a passing unit test never hides a weakened or skipped proof. Use `--jobs=2` (or `--jobs=1` on memory-constrained hosts) and keep at most 2 concurrent Bazel builds on shared hosts. If `RATTLE` is set to a local Rattle checkout and not already configured in `~/.bazelrc`, pass `--override_module="rattle=$RATTLE/rattle"` to each Bazel command.

### Step 1: Rattle proof targets alone

```sh
(cd memory-verify && bazel build --jobs=2 //conflicts:conflicts //journal:journal //drain:drain && bazel shutdown) &&
(cd review-verify && bazel build --jobs=2 //verdicts:verdicts //quorum:quorum && bazel shutdown) &&
(cd chat-verify && bazel build --jobs=2 //wecom:wecom && bazel shutdown) &&
(cd helper-verify && bazel build --jobs=2 //batch:batch && bazel shutdown) &&
(cd store-core && bazel build --jobs=2 //catalog:catalog //reads:reads //sync:sync && bazel shutdown) &&
(cd delivery-core && bazel build --jobs=2 //history:history //desk:desk //signs:signs && bazel shutdown) &&
(cd compactor-core && bazel build --jobs=2 //backoff:backoff //scheduler:scheduler && bazel shutdown) &&
(cd session-reader && bazel build --jobs=2 //bookmark:bookmark //pages:pages //settle:settle && bazel shutdown)
```

To force a genuinely fresh proof run (bypassing both Bazel's local action cache and any shared disk cache), run `bazel clean` inside a module and build with `--disk_cache=` on a host with >4 GiB available per command:

```sh
(cd review-verify && bazel clean && bazel build --jobs=2 --disk_cache= //verdicts:verdicts //quorum:quorum)
```

On hosts capped at 4 GiB per command where rebuilding upstream `@rattle//library/core` uncached exceeds memory, note that `bazel clean` alone still reuses matching entries from a shared `--disk_cache` for unchanged project files; verify in Bazel's execution log or status output that each modified project contract, theorem, and typing action executed locally (`processwrapper-sandbox`) rather than hitting the cache.

Verify zero proof escapes across all Rattle modules (excluding `session-reader/reader/src/command.rt` and `session-reader/reader/BUILD.bazel`, which declare the sole C FFI binding `reader::command::system`):

```sh
rg -n '\baxiom\b|\bunproved\b|proved\s*=\s*False|\bsorry\b|\bunsafe\b' \
  --glob '!session-reader/reader/src/command.rt' \
  --glob '!session-reader/reader/BUILD.bazel' \
  memory-verify/ review-verify/ chat-verify/ helper-verify/ \
  store-core/ delivery-core/ compactor-core/ session-reader/
```

Expected result: exit status `1` (zero matches).

### Step 2: Build Rattle executables and run Rattle program tests (after proof targets pass)

```sh
(cd store-core && bazel build --jobs=2 //program:program && install -D bazel-bin/program/program out/agentkit-store-core && bazel test --jobs=2 //program:program_test) &&
(cd delivery-core && bazel build --jobs=2 //program:program && install -D bazel-bin/program/program out/agentkit-delivery-core && bazel test --jobs=2 //program:program_test) &&
(cd compactor-core && bazel build --jobs=2 //program:program && install -D bazel-bin/program/program out/agentkit-compactor-core && bazel test --jobs=2 //program:program_test) &&
(cd session-reader && bazel build --jobs=2 //reader:reader && install -D bazel-bin/reader/reader out/agentkit-session-reader && bazel test --jobs=2 //archive:archive_test //events:events_test //json:json_test //views:views_test //reader:reader_test)
```

(`memory-verify/`, `review-verify/`, `chat-verify/`, and `helper-verify/` build no runtime binaries and have no separate `*_test` targets; Step 1 checks every contract and AnTT theorem in those four modules.)

### Step 3: Lightweight Python boundary and glue tests

Point the Python tests at the freshly built `store-core`, `delivery-core`, `compactor-core`, and `session-reader` executables and unset `AGENT_LAUNCH_HOOK` so local launch hooks do not interfere with test subprocesses:

```sh
env -u AGENT_LAUNCH_HOOK \
  AGENTKIT_STORE_CORE_BIN="$PWD/store-core/out/agentkit-store-core" \
  AGENTKIT_DELIVERY_CORE_BIN="$PWD/delivery-core/out/agentkit-delivery-core" \
  AGENTKIT_COMPACTOR_CORE_BIN="$PWD/compactor-core/out/agentkit-compactor-core" \
  AGENTKIT_SESSION_READER_BIN="$PWD/session-reader/out/agentkit-session-reader" \
  python -m pytest -q \
  tests/store/test_store_core.py \
  tests/store/test_cold_archive.py \
  tests/chat/test_delivery_core.py \
  tests/chat/test_router_invariants.py \
  tests/chat/test_store_invariants.py \
  tests/chat/test_wecom_history.py \
  tests/chat/test_wecom_history_e2e.py \
  tests/memory/test_compactor_core.py \
  tests/memory/test_v3_cross_pool_cas_h7.py \
  tests/memory/test_v3_publish_and_git.py \
  tests/memory/test_v3_review_fixes_publish.py \
  tests/memory/test_v3_slice2_followups.py \
  tests/memory/test_v3_slice4_review_fixes_queue_and_gates.py \
  tests/memory/test_v3_ids_and_locks.py \
  tests/memory/test_v3_routing_and_lint.py \
  tests/memory/test_v3_drainer_lifecycle_invariants.py \
  tests/review/test_push_gate.py \
  tests/review/test_panel_quorum.py \
  tests/review/test_gate_invariants.py \
  tests/review/test_egress_git_push_commits.py \
  tests/helper/test_stateful_invariants_regressions.py \
  tests/helper/test_settle_matrix.py \
  tests/helper/test_f7_partial_retry_regressions.py \
  tests/helper/test_prune_archive_io.py \
  tests/agent/test_session_stream.py \
  tests/task/test_locking.py \
  tests/task/test_store.py
```

## Bounds, assumptions, and exclusions

- **Unbounded properties:** `memory-verify/journal` proves WAL crash-recovery atomicity and idempotence for arbitrary transaction lengths (`List JournalOp`), arbitrary key spaces (`ℕ`), and arbitrary crash counts; `memory-verify/conflicts` proves newest-match receipt lookup over arbitrary receipt list lengths (`List Receipt`); `memory-verify/drain`, `review-verify/verdicts`, `chat-verify/wecom`, `helper-verify/batch`, `store-core/`, `delivery-core/`, and `session-reader/` prove their `World`/`Run`/list theorems over arbitrary step sequences and unbounded seat/item lists; `compactor-core/` proves individual backoff transitions, single-step scheduling decisions (`decide_stage`), pruning, and deterministic sorting/selection over unbounded channel and buffer lists (not multi-run trace induction over arbitrary step sequences).
- **Assumptions outside the proofs:**
  - Python callers faithfully translate pool files, SHA-256 digests, redirect tables, receipt logs, ledger rows, ballots, WeCom callbacks/history buckets, and helper state JSON into the modeled rules (`memory-verify/`, `review-verify/`, `chat-verify/`, `helper-verify/`), and faithfully execute subprocess decisions (`store-core/`, `delivery-core/`, `compactor-core/`, `session-reader/`).
  - `publish()` acquires `LOCK_EX` on the target pool (and `LOCK_SH` on `synced` in `synced -> local` order when `synced_root` is provided; local-only publishes with `synced_root=None` take no `synced` lock and fall back to recorded snapshot revisions), rejects duplicate `FileOp.rel_path`, and verifies CAS preconditions before writing `committed.json`.
  - `atomic_write_json` and `atomic_write_bytes` fsync temp file contents before atomic `os.replace`/`os.link`, and `apply_committed_journal_locked` fsyncs the journal directory before applying ops and every skipped or deleted op's parent directory before unlinking the journal (note `helper/_fs.py` fsyncs the temp file before rename without parent-directory `fsync`; process-crash safe, not sudden-power-loss durable), and no external writer mutates pool files concurrently during replay.
  - SQLite serializes per-key privacy/push verdict upserts, `Root.lock()` serializes helper workers and `Root.prune()`, and WeCom group updates are serialized per group.
  - SHA-256 hashes do not collide on distinct file contents.
  - Rattle and AnTT are sound.
- **Exclusions:**
  - `h7_cross_pool_gate` models the `conflicts(before_files)` check for one partner side per check, taking `conflict_unchanged` and `synced_resolved` as Boolean inputs. Computing `conflict_unchanged` (including `partner_snapshot` equality) and rejecting snapshot tampering is checked by `tests/memory/test_v3_review_fixes_publish.py`; unchanged pairs that are also listed in `resolved_pairs` are gated separately by Python's second `resolved_pairs` loop and are not modeled or exercised by the listed checks. In Python (`evaluate_conflict_gate`), `is_resolved` is `True` only when the `synced` pool loaded cleanly and `resolve_redirect` succeeded without cycle errors; resolved `synced` redirect targets are checked individually only when every target is live (`all(t.before is not None for t in targets)`), otherwise Python falls back to the original `rec.id_b` partner (or orphaned-partner handling when `is_resolved` holds and neither `partner.before` nor any target is live). Multi-target split-redirect receipt enforcement (including blocking partially live split redirects when the original partner receipt is missing, even with local and surviving-target receipts) is checked by `tests/memory/test_v3_slice2_followups.py` and `tests/memory/test_v3_slice4_review_fixes_queue_and_gates.py`, and redirect chain resolution and cycle detection in `resolve_redirect` are checked by `tests/memory/test_v3_routing_and_lint.py`.
  - `memory-verify/drain` models immediate-spawn triggers (`Stop`, `PostCompact`, `nudge`); `PromptSubmit` hooks intentionally queue without spawning and rely on periodic `drain --all` sweeps, which are outside the `World.antt` transition set.
  - `review-verify/verdicts` treats ledger keys as opaque integers and assumes distinct keys; how Python derives privacy vs. push-gate keys (classifier name + raw Git change records without rule text or remote URLs), along with Git option parsing, nested tag peeling, snapshot files, and SQLite I/O, is checked by `tests/review/test_gate_invariants.py`, `tests/review/test_push_gate.py`, and `tests/review/test_egress_git_push_commits.py`.
  - `chat-verify/wecom` models one group's fingerprint/timestamp reconciliation with matching candidates, time bounds, and store outcomes as inputs; it does not model media identity, the 30-second candidate search, wall clocks, poll scheduling, or router delivery (covered by `tests/chat/test_wecom_history.py` and `tests/chat/test_wecom_history_e2e.py`).
  - `helper-verify/batch` models logical `mark.line` and `committed_line` watermarks; for file transcripts, `session-reader` bounds shown entries per read window at 500 items / 2 MiB (silent progress records do not consume shown-entry capacity; overflow prepends an omitted-entries notice), whereas for T3 transcripts, `session-reader` counts silent events toward the caller-specified item limit and passes zero byte size per event (so the 2 MiB byte cap does not constrain T3 reads).
  - Network/HTTP transport, LLM prompts, git push mechanics, and `task` business logic outside the listed boundary tests are not formally proved in Rattle.
  - Rattle targets Linux x86-64 only; macOS is excluded.

## Deliberate-fault verification

When changing a spec, proof, or modeled rule, prove that the Rattle proof targets alone still catch breaks. Back up each file you plan to mutate (one file, or both `.rt` and `.antt` when planting matching implementation-and-spec faults) to unique files in `/tmp` via `mktemp` so unrelated edits, in-progress proof changes, and concurrent checkouts cannot collide; run Step 1 only (never relying on unit tests), confirm rejection, and restore every backup:

1. **Cross-pool live-winner check (`memory-verify/conflicts`):** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/conflicts/src/lib.rt "$bak"`. Remove `if !is_live_winner(compactor_pool, card_b) { return ResolveOutcome::Rejected; }` from `resolve_conflict`, run `(cd memory-verify && bazel build --jobs=2 //conflicts:conflicts)`, and confirm Rattle rejects `resolve_conflict` with an unprovable `Resolves` goal. Restore with `cp "$bak" memory-verify/conflicts/src/lib.rt && rm -f "$bak"`.
2. **H7 live-revision receipt check (`memory-verify/conflicts`):** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/conflicts/src/lib.rt "$bak"`. Change `effective_rev` so `Some(_)` returns `Some(recorded_rev)`, run `(cd memory-verify && bazel build --jobs=2 //conflicts:conflicts)`, and confirm Rattle rejects `effective_rev`. Restore with `cp "$bak" memory-verify/conflicts/src/lib.rt && rm -f "$bak"`.
3. **WAL idempotence & durability checks (`memory-verify/journal`):** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/journal/src/lib.rt "$bak"`. Remove `if current == new_val { return OpAction::SkipAlreadyApplied; }` from `decide_op` (or change `durable: state.visible` to `durable: state.durable` in the `OpAction::SkipAlreadyApplied` arm of `step_value`), run `(cd memory-verify && bazel build --jobs=2 //journal:journal)`, and confirm Rattle rejects the mutation. Restore with `cp "$bak" memory-verify/journal/src/lib.rt && rm -f "$bak"`.
4. **Drainer lost-wakeup check (`memory-verify/drain`):** Save `bak=$(mktemp /tmp/memory-verify-drain-XXXXXX.rt)` and `cp memory-verify/drain/src/lib.rt "$bak"`. Change `capture_decision` so a `request_id` mismatch exits instead of returning `RetryNewRequest` (or remove the `disk_req_id == bm_req_id` guard in `publish_bookmark`), run `(cd memory-verify && bazel build --jobs=2 //drain:drain)`, and confirm rejection. Restore with `cp "$bak" memory-verify/drain/src/lib.rt && rm -f "$bak"`.
5. **Review verdict & tie-break checks (`review-verify/`):** Save backups via `mktemp`. Make the `FastVerdict` arm of `save` ignore `Finish` in `review-verify/verdicts/src/lib.rt` (confirm `//verdicts:verdicts` fails), or change `pass > block` to `pass >= block` in `review-verify/quorum/src/lib.rt` (confirm `//quorum:quorum` fails). Restore and rebuild.
6. **WeCom active-window check (`chat-verify/wecom`):** Save backups via `mktemp`. Remove `stamp <= end` from `history` in `chat-verify/wecom/src/lib.rt` (and also from `classify` in `chat-verify/wecom/specs/Base.antt`), run `(cd chat-verify && bazel build --jobs=2 //wecom:wecom)`, and confirm `outside` rejects the change. Restore and rebuild.
7. **Helper receipt & watermark checks (`helper-verify/batch`):** Save backups via `mktemp`. Mutate `helper-verify/batch/src/lib.rt` (and `specs/Base.antt`) to preserve invalidated receipts on `round_covers == false` or leap `stateful_cursor_seen` past `mark.line` on rotation, or clear `delivered` before queue unlink in `specs/World.antt`, run `(cd helper-verify && bazel build --jobs=2 //batch:batch)`, and confirm rejection. Restore and rebuild.

8. **Compactor scheduler & backoff checks (`compactor-core/`):** Save backups via `mktemp`. Drop `!defer` in `decide_stage` in `compactor-core/scheduler/src/lib.rt` (confirm `//scheduler:scheduler` rejects `StageResult`), or set `failure_delay` at `0` to `0` in both `compactor-core/backoff/src/lib.rt` and `compactor-core/backoff/specs/Base.antt` (confirm `//backoff:backoff` rejects `failure_delay_bounds` and `channel_failure_blocks_immediate_retry`). Restore and rebuild.

After restoring the backup file, re-run Step 1 to confirm a clean pass.

## Real bug vs. modeling mismatch

1. **Proof fails after editing `.rt` or `.antt`:** Run `bazel run --jobs=2 //PACKAGE:NAME.dev` inside the failing module to inspect the open goal and counterexample values.
   - If the counterexample represents a real sequence of steps in `src/agentkit/` (for example, `KeepB` deleting a local card when the synced partner is absent, a stale `recorded_rev` receipt passing H7, a tied gate failing open, a WeCom replay dropping a message, or a helper rotation skipping unseen lines), it is a **real bug**. Report the counterexample as a short sequence of steps in the Python code's terms and fix the code, not the property.
   - If the counterexample relies on an impossible state that Python already forbids (for example, a mutated synced file during a local publish), strengthen the explicit precondition in the model and document the corresponding Python boundary test.
2. **Python code changed while proofs still pass:** Inspect `git diff <sync_commit>` and `git status --short` on the covered Python files.
   - If the Python change violates a stated property (such as weakening `_is_live_winner`, falling back to `recorded_rev` when `before` is present, letting `fast/clean` override `recheck/leak`, or dropping the `current_sha == new_sha` check in `apply_committed_journal_locked`), it is a **real bug** in Python. Do not weaken the proof or model.
   - If the Python change intentionally extends or refactors behavior while preserving the invariant, update the corresponding `.rt` function and `.antt` spec/proof to match the new code, verify a deliberate fault fails the updated proof target, re-run Steps 1–3, and update `sync_commit` to the confirmed commit SHA.
