# Review gate proofs

These two Rattle libraries check models of [review](../src/agentkit/review). Neither builds a runtime executable. The Python package has no dependency on them.

## Verdicts

`World` maps ledger keys to rows. A privacy key identifies the input, policy digest and repository. A push key identifies the classifier and raw Git change records. Editing rule text leaves a push key unchanged. `Run` permits any sequence of writes, including late results from concurrent checks. SQLite serializes each update at the row in [the store](../src/agentkit/review/_store.py).

A fast write fills an empty row. A completed recheck supersedes either fast result. An inline size failure may lead directly to a recheck on an empty row. A recheck that detects a leak blocks even when a concurrent fast check passes, whichever result arrives first. Both recheck outcomes persist through every later write. For push checks the first pass writes nothing, and only a block offers a rebuttal. A temporary failure leaves that block available for retry. A completed rebuttal settles it. Writes leave all other keys alone.

## Quorum

Each entry in the unbounded list represents one seat after its fallback chain runs. A ballot carries a choice and a flag for an earlier size error. An exhausted chain carries only that flag. [The classifier](../src/agentkit/review/_workflow/flows.py) keeps all errors for diagnostics and counts at most one ballot per seat.

The decision compares the highest count for a passing choice with the highest count for a blocking choice, taking an absent side as zero. The proofs apply to any pair of choice counts. A pass needs a nonempty quorum and a strict lead. A tie at quorum blocks. Without quorum, [inline privacy](../src/agentkit/review/_workflow/privacy_fast.py) can escalate a runtime size error only if at least one chain with that error exhausted its fallbacks.

## Boundaries and checks

The models assume distinct ledger keys, atomic database updates and faithful conversion of Python reports into slots and counts. They abstract away Git, prompts, snapshot files and database I/O. [Gate tests](../tests/review/test_gate_invariants.py) and [push tests](../tests/review/test_egress_git_push_commits.py) exercise these boundaries.

On Linux x86-64, check out [Rattle](https://github.com/anthropics/rattle) at the revision pinned in [MODULE.bazel](MODULE.bazel). Follow its [compiler build instructions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source) and set `RATTLE` to the checkout root. Bazel needs the built compiler at `$RATTLE/rattle/build/rattle`.

Run from this directory.

```sh
bazel build --jobs=2 --override_module="rattle=$RATTLE/rattle" //verdicts:verdicts //quorum:quorum
```

To check the proofs independently, make the `FastVerdict` arm of `save` ignore `Finish`, or change `pass > block` to `pass >= block` in `decide`. Each corresponding target must fail. Restore the changed file and rebuild both targets.
