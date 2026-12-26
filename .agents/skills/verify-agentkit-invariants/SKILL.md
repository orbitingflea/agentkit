---
name: verify-agentkit-invariants
description: Formally verify stateful invariants in agentkit using Rattle and AnTT proof targets across store-core/, delivery-core/, and memory-verify/, plus lightweight Python boundary tests for store, chat, memory, review, and task. Use before merging or after editing store, chat router, memory conflict/H7/WAL, review gate, or task locking code.
---

# Verify agentkit invariants

This skill checks the formal proofs and Python boundary invariants of `agentkit`. Every formal proof runs in Rattle and AnTT with zero proof escapes (`axiom`, `unproved`, `proved = False`, `sorry`, `unsafe`).

## Sync commit and drift check

```yaml
sync_commit: aac206e4329bef9c3cc72a34520325a7d392ab8f
```

Before trusting a clean pass on Python code that is modeled rather than compiled directly from Rattle, check committed, staged, unstaged, and untracked changes against `sync_commit`:

```sh
git diff --stat aac206e4329bef9c3cc72a34520325a7d392ab8f -- \
  memory-verify/ store-core/ delivery-core/ src/agentkit/
git status --short -- \
  memory-verify/ store-core/ delivery-core/ src/agentkit/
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

- **Property:** For any transaction of unbounded length with distinct target paths matching the pre-transaction store, crashing at any step of `commit_and_apply_journal_locked` or `apply_committed_journal_locked` and running `recover_pending_tx` succeeds without a spurious external-mutation error, leaves either the exact pre-transaction store or the exact post-transaction store, and stays idempotent across repeated replays.
- **Harm if broken:** A crash mid-publish leaves a half-applied pool (dangling channel memberships, missing redirects, or partial merges) or bricks subsequent reads and publishes with false `ExternalMutationError` failures.
- **Python code:** `src/agentkit/memory/_journal.py` (`commit_and_apply_journal_locked`, `apply_committed_journal_locked`, `recover_pending_tx`, `write_locked_pool`, `read_locked_pools`), `src/agentkit/memory/_publish.py` (`publish`).
- **Rattle / AnTT proof:** `memory-verify/journal/src/lib.rt` (`decide_op`, `step_value`), `memory-verify/journal/specs/Base.antt` (`Decides`, `StepsValue`, `DistinctKeys`, `MatchesPre`, `PartiallyApplied`, `apply_all`, `replay`), `memory-verify/journal/specs/World.antt` (`Phase`, `World`, `Step`, `Run`, `recover_world`), `memory-verify/journal/lemmas/Story.antt` (`steps_value_matches_apply_step_fn`, `replay_from_partial_yields_exact_post`, `always_valid`, `crash_recovery_atomicity`, `replay_idempotent_on_post`).

### 4. Artifact store catalog, reads, and cold-archive sync (`store-core/`)

- **Property:** Catalog mutations isolate owners and preserve artifact identity, token/read checks serve only matching sizes or verified hashes, and cold-archive syncs never delete a local file before a verified empty-cache read-back from the archive.
- **Harm if broken:** Cross-owner overwrites, serving corrupted artifacts, or deleting the sole good copy of an artifact during cold archiving.
- **Python glue:** `src/agentkit/_store_access/_core.py` (`ask`, `follow`), `src/agentkit/store/_storage.py` (`LocalStore`), `src/agentkit/store/_sync.py` (`sync`, `_Steps`), `src/agentkit/store/_server.py` (`StoreRequestHandler`).
- **Rattle / AnTT proof:** `store-core/catalog/` (`//catalog:catalog`), `store-core/reads/` (`//reads:reads`), `store-core/sync/` (`//sync:sync`), and `store-core/program/` (`//program:program`).

### 5. Chat router delivery, restart, and typing signs (`delivery-core/`)

- **Property:** An agent moves past an addressed message only after a completed turn, a post acknowledgement, or joining the thread after that message; every waiting thread has either an active session at work or a thread inspection still due (for example after a restart), except when the router is closed, after a failed turn, or when its log cannot be read (waiting for the next message or restart); restarts preserve these delivery and ownership invariants even if a restart occurs between a change and its save (reloading the last saved rows and clearing active jobs); and each thread has at most one active typing-sign call.
- **Harm if broken:** Silently dropped user messages, stuck threads with no worker, duplicate concurrent turns on one session, or stale typing indicators.
- **Python glue:** `src/agentkit/chat/_router.py` (`Router`), `src/agentkit/chat/_router_core.py` (`DeliveryCore`), `src/agentkit/chat/_router_engine.py`, `src/agentkit/chat/_router_store.py`, `src/agentkit/chat/_store.py`, `src/agentkit/chat/_log.py`.
- **Rattle / AnTT proof:** `delivery-core/history/` (`//history:history`), `delivery-core/desk/` (`//desk:desk`), `delivery-core/signs/` (`//signs:signs`), and `delivery-core/program/` (`//program:program`).

### 6. Python boundary and glue invariants (`src/agentkit/{store,chat,memory,review,task}`)

- **Property:** Python wrappers honor the locking, wire-protocol, redirect-cycle, push-gate quorum, and file-locking duties assumed by the formal models or outside Rattle.
- **Harm if broken:** Even with sound Rattle cores, a broken lock order, symlink bypass, or missing push-gate check breaks safety at the OS or subprocess boundary.
- **Python code:** `src/agentkit/store/`, `src/agentkit/chat/`, `src/agentkit/memory/`, `src/agentkit/review/` (`_workflow/`, `_egress/`, `_pr/`), `src/agentkit/task/` (`_store.py`, `_fs.py`).

## Run the checks

Always verify the Rattle proof targets alone **before** running unit tests, so a passing unit test never hides a weakened or skipped proof. Use `--jobs=1` on memory-constrained machines. If `RATTLE` is set to a local Rattle checkout and not already configured in `~/.bazelrc`, pass `--override_module="rattle=$RATTLE/rattle"` to each Bazel command.

### Step 1: Rattle proof targets alone

```sh
(cd memory-verify && bazel build --jobs=1 //conflicts:conflicts //journal:journal) &&
(cd store-core && bazel build --jobs=1 //catalog:catalog //reads:reads //sync:sync) &&
(cd delivery-core && bazel build --jobs=1 //history:history //desk:desk //signs:signs)
```

To force a genuinely fresh proof run (bypassing both Bazel's local action cache and any shared disk cache), run `bazel clean` inside the module before building with `--disk_cache=`:

```sh
(cd memory-verify && bazel clean && bazel build --jobs=1 --disk_cache= //conflicts:conflicts //journal:journal)
```

Verify zero proof escapes across all three Rattle modules:

```sh
rg -n '\baxiom\b|\bunproved\b|proved\s*=\s*False|\bsorry\b|\bunsafe\b' \
  memory-verify/ store-core/ delivery-core/
```

Expected result: exit status `1` (zero matches).

### Step 2: Build Rattle executables and run Rattle program tests (after proof targets pass)

```sh
(cd store-core && bazel build --jobs=1 //program:program && install -D bazel-bin/program/program out/agentkit-store-core && bazel test --jobs=1 //program:program_test) &&
(cd delivery-core && bazel build --jobs=1 //program:program && install -D bazel-bin/program/program out/agentkit-delivery-core && bazel test --jobs=1 //program:program_test)
```

(`memory-verify/` builds no runtime binary and has no separate `*_test` target; Step 1 checks every contract and AnTT theorem in `memory-verify/`.)

### Step 3: Lightweight Python boundary and glue tests

Point the Python tests at the freshly built `store-core` and `delivery-core` executables and unset `AGENT_LAUNCH_HOOK` so local launch hooks do not interfere with test subprocesses:

```sh
env -u AGENT_LAUNCH_HOOK \
  AGENTKIT_STORE_CORE_BIN="$PWD/store-core/out/agentkit-store-core" \
  AGENTKIT_DELIVERY_CORE_BIN="$PWD/delivery-core/out/agentkit-delivery-core" \
  python -m pytest -q \
  tests/store/test_store_core.py \
  tests/store/test_cold_archive.py \
  tests/chat/test_delivery_core.py \
  tests/chat/test_router_invariants.py \
  tests/chat/test_store_invariants.py \
  tests/memory/test_v3_cross_pool_cas_h7.py \
  tests/memory/test_v3_publish_and_git.py \
  tests/memory/test_v3_review_fixes_publish.py \
  tests/memory/test_v3_slice2_followups.py \
  tests/memory/test_v3_slice4_review_fixes_queue_and_gates.py \
  tests/memory/test_v3_ids_and_locks.py \
  tests/memory/test_v3_routing_and_lint.py \
  tests/review/test_push_gate.py \
  tests/review/test_panel_quorum.py \
  tests/task/test_locking.py \
  tests/task/test_store.py
```

## Bounds, assumptions, and exclusions

- **Unbounded properties:** `memory-verify/journal` proves WAL crash-recovery atomicity and idempotence for arbitrary transaction lengths (`List JournalOp`), arbitrary key spaces (`ℕ`), and arbitrary crash counts; `memory-verify/conflicts` proves newest-match receipt lookup over arbitrary receipt list lengths (`List Receipt`); `store-core/` and `delivery-core/` prove their `World`/`Run` theorems over arbitrary step sequences.
- **Assumptions outside the proofs:**
  - Python callers faithfully translate pool files, SHA-256 digests, redirect tables, and receipt logs into the modeled rules (`memory-verify/`), and faithfully execute subprocess decisions (`store-core/`, `delivery-core/`).
  - `publish()` acquires `LOCK_EX` on the target pool (and `LOCK_SH` on `synced` in `synced -> local` order when `synced_root` is provided; local-only publishes with `synced_root=None` take no `synced` lock and fall back to recorded snapshot revisions), rejects duplicate `FileOp.rel_path`, and verifies CAS preconditions before writing `committed.json`.
  - `atomic_write_json` and `atomic_write_bytes` perform atomic rename with file and parent-directory `fsync`, and no external writer mutates pool files concurrently during replay.
  - SHA-256 hashes do not collide on distinct file contents.
  - Rattle and AnTT are sound.
- **Exclusions:**
  - `h7_cross_pool_gate` models the `conflicts(before_files)` check for one partner side per check, taking `conflict_unchanged` and `synced_resolved` as Boolean inputs. Computing `conflict_unchanged` (including `partner_snapshot` equality) and rejecting snapshot tampering is checked by `tests/memory/test_v3_review_fixes_publish.py`; unchanged pairs that are also listed in `resolved_pairs` are gated separately by Python's second `resolved_pairs` loop and are not modeled or exercised by the listed checks. In Python (`evaluate_conflict_gate`), `is_resolved` is `True` only when the `synced` pool loaded cleanly and `resolve_redirect` succeeded without cycle errors; resolved `synced` redirect targets are checked individually only when every target is live (`all(t.before is not None for t in targets)`), otherwise Python falls back to the original `rec.id_b` partner (or orphaned-partner handling when `is_resolved` holds and neither `partner.before` nor any target is live). Multi-target split-redirect receipt enforcement is checked by `tests/memory/test_v3_slice2_followups.py` and `tests/memory/test_v3_slice4_review_fixes_queue_and_gates.py`, and redirect chain resolution and cycle detection in `resolve_redirect` are checked by `tests/memory/test_v3_routing_and_lint.py` (`test_redirects_chain_resolution_and_cycle_detection`).
  - Network/HTTP transport, LLM extractor/selector/compactor prompts, git push mechanics, and `review`/`task` business logic outside the listed boundary tests are not formally proved in Rattle.
  - Rattle targets Linux x86-64 only; macOS is excluded.

## Deliberate-fault verification

When changing a spec, proof, or modeled rule, prove that the Rattle proof targets alone still catch breaks. Back up only the single file you plan to mutate to a unique file in `/tmp` via `mktemp` so unrelated edits, in-progress proof changes, and concurrent checkouts cannot collide; run Step 1 only (never relying on unit tests), confirm rejection, and restore that backup:

1. **Cross-pool live-winner check:** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/conflicts/src/lib.rt "$bak"`. Remove `if !is_live_winner(compactor_pool, card_b) { return ResolveOutcome::Rejected; }` from `resolve_conflict`, run `(cd memory-verify && bazel build --jobs=1 //conflicts:conflicts)`, and confirm Rattle rejects `resolve_conflict` with an unprovable `Resolves` goal. Restore with `cp "$bak" memory-verify/conflicts/src/lib.rt && rm -f "$bak"`.
2. **H7 live-revision receipt check:** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/conflicts/src/lib.rt "$bak"`. Change `effective_rev` so `Some(_)` returns `Some(recorded_rev)`, run `(cd memory-verify && bazel build --jobs=1 //conflicts:conflicts)`, and confirm Rattle rejects `effective_rev`. Restore with `cp "$bak" memory-verify/conflicts/src/lib.rt && rm -f "$bak"`.
3. **WAL idempotence check:** Save `bak=$(mktemp /tmp/memory-verify-XXXXXX.rt)` and `cp memory-verify/journal/src/lib.rt "$bak"`. Remove `if current == new_val { return OpAction::SkipAlreadyApplied; }` from `decide_op`, run `(cd memory-verify && bazel build --jobs=1 //journal:journal)`, and confirm Rattle rejects `decide_op`. Restore with `cp "$bak" memory-verify/journal/src/lib.rt && rm -f "$bak"`.

After restoring the backup file, re-run Step 1 to confirm a clean pass.

## Real bug vs. modeling mismatch

1. **Proof fails after editing `.rt` or `.antt`:** Run `bazel run --jobs=1 //PACKAGE:NAME.dev` inside the failing module to inspect the open goal and counterexample values.
   - If the counterexample represents a real sequence of steps in `src/agentkit/` (for example, `KeepB` deleting a local card when the synced partner is absent, or a stale `recorded_rev` receipt passing H7), it is a **real bug**. Report the counterexample as a short sequence of steps in the Python code's terms and fix the code, not the property.
   - If the counterexample relies on an impossible state that Python already forbids (for example, a mutated synced file during a local publish), strengthen the explicit precondition in the model and document the corresponding Python boundary test.
2. **Python code changed while proofs still pass:** Inspect `git diff <sync_commit>` and `git status --short` on the covered Python files.
   - If the Python change violates a stated property (such as weakening `_is_live_winner`, falling back to `recorded_rev` when `before` is present, or dropping the `current_sha == new_sha` check in `apply_committed_journal_locked`), it is a **real bug** in Python. Do not weaken the proof or model.
   - If the Python change intentionally extends or refactors behavior while preserving the invariant, update the corresponding `.rt` function and `.antt` spec/proof to match the new code, verify a deliberate fault fails the updated proof target, re-run Steps 1–3, and update `sync_commit` to the confirmed commit SHA.
