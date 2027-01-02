---
type: Record
title: "Memory selector precision"
description: "Why the memory selector checks its picks against the session goal and the standing rules, with precision, recall, speed and cost results."
tags: [memory, experiment]
sources:
  - id: template
    resource: "../../src/agentkit/templates/memory/selector.md"
    title: "Selector prompts"
  - id: check
    resource: "../../src/agentkit/memory/_selector_check.py"
    title: "Check of the picked items"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-31T21:30:00+00:00
status: stable
---

# Memory selector precision

## Question

In one week of real use, agents opened 3.6% of the delivered items. For the always-scanned `global` channel, it was 0.8%. The goal was that at least 30% to 50% of the delivered items are useful, and then to miss as few useful items as possible, without a special rule for any channel.

## Method

- **Cases:** windows of one to three consecutive selector runs from real sessions, replayed on one frozen copy of the item pool. No thread is in two sets. Development used 17 windows. A first held-out set of 31 windows failed, because its best design had 33% precision and 15% recall. It then became development data. The final set has 50 new windows with 129 runs.
- **Judge:** a model that sees the full session up to that moment, the standing rules and the bodies of all items that any design proposed. An item is useful if the agent needs it for its current work and does not know it yet. Opus 5.6 is the main judge, and GPT-6.3 Astra is the second judge.
- **Hand audit:** the agent that ran the experiment judged 40 delivered items without seeing the model labels and agreed with Opus on 32 and with Astra on 31.
- **Precision** is the share of useful items among the delivered ones. **Recall** is the share of delivered items among all useful ones that any design proposed.
- The prompts, thresholds and decision rule were fixed before the first call on the final set.

## Result on the final set

| Design | Precision, Opus (90% interval) | Recall, Opus | Precision, Astra | Recall, Astra | Items per run | Runs with no item |
|---|---:|---:|---:|---:|---:|---:|
| Two-grade scan, replayed | 18% (15 to 20) | 32% | 37% | 28% | 9.4 | 5% |
| Scan and check, grade 3 or higher | 48% (44 to 53) | 43% | 78% | 28% | 4.5 | 16% |
| **Scan and check, grade 4 or higher** | **62% (56 to 67)** | **34%** | **84%** | **19%** | **2.8** | **26%** |
| Scan of two channels, check by Sonnet 5.6 | 39% | 34% | 70% | 24% | 4.4 | 15% |

The selector in the package was then run end to end on the same windows with new model calls. It had 64% precision (58 to 70), 31% recall and 29% of runs with no item with Opus, and 81% and 16% with Astra. The numbers for the two-grade scan and the chosen design moved by at most 2 points, because the end-to-end run added items to the set that recall counts.

## Decision

[A later experiment](2027-01-02-memory-selector-recall.md) replaced the limit of four channels and the lowest grade.

Haiku 5.5 at medium effort scans with a short and wide prompt and opens up to four channels. Opus 5.6 at low effort then reads the bodies of all picked items in one call and grades them. Items of grade 4 or higher are delivered.[^template][^check]

- **Why a second stage:** a scan sees only one line per item and only its own channel, so it cannot tell a useful item from one that shares the topic. No scan prompt alone reached the goal.
- **Why the prompt asks for the step:** the most common error was an item for a situation that had not come up yet. The check must name the step that the item changes, and an item for a later situation is offered again then.
- **Why the check sees the goal and the rules:** without the session goal, precision fell to 52% and recall to 29%. Without the standing rules, they were 59% and 32%. Without both, they were 50% and 28% (Opus).
- **Why grade 4:** the decision rule preferred designs with at least 50% precision. Grade 3 finds more useful items and is the alternative if too much is missed.

## Costs and limits

- One selection takes 21 s at the median and 28 s at the 90th percentile, against 8 s and 9 s before.
- One selection uses 4.7 Haiku calls and one Opus call, against 3.8 Haiku calls before.
- The strict judge sees no loss of recall, but the lenient judge does (28% to 19%).
- The final set has no sessions of recurring automation, because every such thread was already in an earlier set.
- Opus is both the check and the main judge. The second judge gives the same order of the designs by precision.
- Recall counts only items that some design proposed, so the true recall is lower.

[^template]: Selector prompts
[^check]: Check of the picked items
