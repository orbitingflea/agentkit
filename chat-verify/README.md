# WeCom reconciliation proofs

`//wecom:wecom` checks a model of [group history](../src/agentkit/chat/_wecom_history.py). It builds no executable. The Python bridge has no dependency on this module.

## State and scope

`Group` tracks one group's eligible copies for a single message fingerprint and timestamp. `live` counts unmatched callbacks. `polled` counts addressed history copies waiting for callbacks. `seen` is the number of occurrences covered from the fetched list. `cursor` is the last settled second. A poll considers one new occurrence at a time. `Settle` checks that the bucket is complete before moving the cursor.

`known` represents the checkpointed callback IDs, including those matched to a prior poll. [Core](../src/agentkit/chat/_core_outbox.py) also detects a replay after a live write that preceded a crash. `Stored` means the message has a durable copy, including a match. `Duplicate` on a live store leaves the proposed pairing state unchanged. A repeated history write can complete a prior incomplete poll. `Failed` leaves coverage unchanged.

`pending` represents addressed input that still needs delivery. Multiple messages can share one wake. `BeforeAck` permits arbitrary callbacks, polls, settlements and restarts. Acknowledgement clears the obligation. The progress proof counts successful steps needed to cover a stable history bucket and settle its timestamp.

The model takes the matching candidates, time bounds, store outcomes and complete history counts as inputs. It assumes serialized updates within a group and readable committed state. It does not check Python execution, media identity, the 30-second candidate search, wall clocks, file writes, poll scheduling or router delivery. [Tracker tests](../tests/chat/test_wecom_history.py) and [bridge tests](../tests/chat/test_wecom_history_e2e.py) exercise the Python boundary.

## Check

On Linux x86-64, build [Rattle](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source) at the revision in [MODULE.bazel](MODULE.bazel). Set `RATTLE` to its checkout root and run from this directory.

```sh
bazel build --jobs=2 --override_module="rattle=$RATTLE/rattle" //wecom:wecom
```

To check the upper bound, remove `stamp <= end` from `history`. The contract must fail. Also remove the upper bound from `classify` and the independent `outside` theorem must fail. Restore both files and rebuild.
