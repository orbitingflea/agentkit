---
type: Record
title: "Memory selector recall"
description: "Why the memory selector ranks 16 channels, opens 12 and delivers from grade 3, with precision, recall, speed and cost results."
tags: [memory, experiment]
sources:
  - id: template
    resource: "../../src/agentkit/templates/memory/selector.md"
    title: "Selector prompts"
  - id: parse
    resource: "../../src/agentkit/memory/_selector_parse.py"
    title: "Channel limits"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-02T12:48:32+00:00
status: stable
---

# Memory selector recall

## Question

The [two-stage selector](2026-12-31-memory-selector-precision.md) opened at most four matched channels and delivered items from grade 4. It missed most useful items. Which change finds more of them while about half of the delivered items stay useful?

## Method

The cases, the judges and the definition of a useful item are those of the earlier experiment. Designs were tuned on its 48 older windows and compared on its 50 final windows (129 runs). A needed item is a useful item that the judge calls necessary. New designs added items to the set that recall counts, so compare recall only within this page. Brackets are 90% intervals.

## Cause

Of the useful items that the scan missed, 59% were in a channel that it did not open. The root call could name 0 to 4 channels and named 2.5 on average. A higher limit alone changed little. The prompt must ask for a full list. Share of useful items whose channel is opened, on the older windows:

| Root call | 4 channels | 8 | 12 | 16 |
|---|---:|---:|---:|---:|
| Haiku 5.5, may name up to 4 | 61% | | | |
| Haiku 5.5, may name up to 8 | 60% | 66% | | |
| **Haiku 5.5, must rank 16** | 68% | 84% | **90%** | 93% |
| Gemini Helium low, must rank 16 | 73% | 88% | 91% | 94% |

## Result on the final windows

| Channels, lowest grade | Precision, Opus | Recall of useful, Opus | Recall of needed, Opus | Precision, Astra | Recall of useful, Astra | Recall of needed, Astra | Items per run |
|---|---:|---:|---:|---:|---:|---:|---:|
| At most 4, grade 4 | 62% [57, 67] | 29% [25, 33] | 38% [26, 50] | 84% [80, 88] | 16% [14, 18] | 33% [27, 39] | 2.8 |
| At most 4, grade 3 | 48% [44, 53] | 36% [31, 42] | 42% [29, 54] | 78% [73, 82] | 24% [21, 27] | 38% [32, 44] | 4.5 |
| 8, grade 4 | 60% [54, 65] | 37% [34, 40] | 35% [26, 44] | 81% [78, 84] | 21% [18, 23] | 39% [33, 46] | 3.7 |
| 8, grade 3 | 47% [43, 51] | 52% [48, 56] | 43% [32, 54] | 75% [72, 79] | 34% [30, 38] | 50% [45, 57] | 6.7 |
| 12, grade 4 | 63% [59, 68] | 42% [38, 46] | 39% [29, 49] | 84% [82, 87] | 23% [20, 26] | 42% [35, 51] | 4.0 |
| **12, grade 3** | **48% [44, 52]** | **57% [53, 61]** | **51% [39, 62]** | **77% [74, 81]** | **38% [33, 42]** | **55% [48, 62]** | **7.2** |

## Decision

Haiku 5.5 ranks 16 channels, the selector opens the first 12, and items from grade 3 are delivered.[^template][^parse]

- **Why 12 channels:** at the same grade, precision stays the same and recall of useful items rises with both judges.
- **Why grade 3:** it doubles the recall of useful items against the earlier design (29% to 57%) and raises the recall of needed items from 38% to 51% (Opus). Its precision of 48% misses the rule of at least 50%, which was fixed before the test, by two points. Under that rule, grade 4 wins. Grade 3 was chosen because recall came first.
- **Why Opus 5.6 stays for the check:** with four channels and grade 4, Gemini Helium at low effort had 7 points less recall (Opus). At medium effort it was equal or slightly better with Astra, but 10 points less precise with Opus, and its selections took 30 s at the median against 21 s. With 12 channels on the older windows, it failed the rule for a final test.
- **Why no agent that searches by itself:** on the older windows, Gemini Helium at medium effort with an Opus check had the best recall, at twice the cost of 12 channels and with lower precision (Opus). Haiku as the searching agent was worse than the wide scan.

## Costs and limits

- At API prices, one selection costs $0.18 against $0.10 before. The check is over 90% of it.
- A delivery holds about 2,060 tokens of item bodies per run against 830 before.
- The time depends on how many model calls run at once. These times are composed from saved call times, so they are rough:

| Calls at once | At most 4 channels, p50 / p90 | 12 channels, p50 / p90 |
|---|---:|---:|
| 2 | 23 / 32 s | 67 / 81 s |
| 4 | 20 / 28 s | 47 / 59 s |
| 12 | 20 / 28 s | 34 / 43 s |

- Opus is both the check and the main judge. Astra agrees on the direction of each gain in useful items.
- Recall counts only items that some design proposed, so the true recall is lower.
- The Gemini Helium scans and all searching agents were tested on the older windows only.

[^template]: Selector prompts
[^parse]: Channel limits
