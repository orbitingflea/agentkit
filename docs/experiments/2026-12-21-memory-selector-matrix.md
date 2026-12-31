---
type: Record
title: "Memory selector prompt and model matrix"
description: "Why claude-haiku-5-5 at medium effort with the two-grade prompt was chosen for the memory selector, with quality, latency and cost results."
tags: [memory, experiment]
sources:
  - id: h8
    resource: "commit 98f511c (#134)"
    title: "Untruncated grade 2+ delivery"
  - id: ship
    resource: "commit b5f0942 (#142)"
    title: "Switch to the two-grade prompt"
  - id: litellm
    resource: "https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json"
    title: "LiteLLM price list"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T09:33:17+00:00
status: deprecated
---

# Memory Selector Prompt & Model Matrix Experiment (2026-12-21)

[Memory selector precision](2026-12-31-memory-selector-precision.md) replaces the decision of this record.

**Date:** 2026-12-21  
**Scope:** Two-wave memory selector (`agentkit.memory.helper_plugin`) prompt families, reasoning effort (`claude-haiku-5-5` low/med/high, `gemini-helium` med/high), `agy` prompt caching, and LiteLLM API-equivalent cost.  
**Decision:** Ship `claude-haiku-5-5` (`medium`) + `B1_2grade`, superseding the `haiku_low x H8` rollout (PR #134).[^ship][^h8]

## 1. Dataset and Evaluation Setup

All arms replayed one frozen store snapshot (3,919 items, 83 channels: 1 always-scanned `global` with 84 items, 82 non-empty matched channels, 26 unfiled L0 buffer items) in an isolated empty workspace with tools disabled.

- **Single-turn (N = 30):** 24 read-verified turns with 154 real `agentkit memory read` events (89 routine-task + 65 bulk cleanup-log reads; 151 in matched channels for Wave 0 routing) plus 6 high-bloat routine turns.
- **Multi-turn replay (4 x 4 = 16 turns):** 4 real sessions x 4 sequential turns with per-session deduplication (and deferred carryover for `A0_prod_cap`).
- **Telemetry:** `Rte` = share of 151 matched-channel reads whose channel Wave 0 nominated; `E2E(NL)` = end-to-end recall across 154 real reads (and 89 non-cleanup-log reads); `Ora` = oracle-routed recall (forcing ground-truth channels into Wave 1).
- **Blinded Opus audit (1,406 judgments):** 8 stratified turns (7 read-verified + 1 bloat) scored blindly by `claude-opus-5-5` (`medium`) over the shuffled union of all items picked by any cell plus real reads (`2` = Must-Know, 106 total / 25 in `global`; `1` = helpful; `0` = noise).
- **Calibration (77 stratified anchors across 8 turns):** 79.2% exact (61/77), 98.7% within-1 (76/77), 89.6% binary useful (`>=1`, 69/77), 88.3% Must-Know (`=2`, 68/77).

## 2. Prompt Families

Wave 0 runs `root` (channel routing + L0 buffer) and `global` (`scan: always`); Wave 1 scans up to 2 matched channels. All non-legacy variants deliver grade 2+ picks uncapped.

- `A0_prod_cap` / `A1_nocap`: Legacy 3-grade broad-recall prompts delivering grade 1+, with 8,500-char cap + deferred carryover (`A0_prod_cap`) or uncapped (`A1_nocap`).
- `A_base`: Legacy 3-grade broad-recall prompts; grade 1 dropped in code.
- `H8`: Hybrid shipped in PR #134 (`A_base` root + matched channels; `C1_3grade_sink` dedicated `global` prompt).
- `C1_3grade_sink`: `A_base` root; explicit 3-grade sink prompts for `global` and matched channels (grade 1 = noise sink).
- `C2_balanced_2g`: Balanced 2-grade prompts protecting guardrails/conventions without counterfactual wording.
- `B1_2grade`: Concise 2-grade (3 = required rule/blocker, 2 = directly relevant; omit background).
- `B2_causal`: Strict counterfactual 2-grade ("ONLY if ignoring it on THIS turn would risk a mistake").
- `B3_split`: Counterfactual root + trigger-only `global` prompt and narrowed matched-channel prompt.

## 3. Round 1 & 2 Findings and Grade-Deflation Reversal

1. **Legacy untruncated bloat:** Removing the cap (`A1_nocap`) inflated volume 44.8 -> 78.7 items/turn (p90 128, max 181, 65.8% noise, MK F1 14.2). On 4x4 replay, `A0_prod_cap` overflowed 79 items (mean 27.1 on turns 2–4, 127.2 cumulative).
2. **`haiku_low` grade deflation:** Dropping grade 1 on `haiku_low` depressed scoring across the board (`B1_2grade`: 35.8% MK recall [-17.0 pts vs `H8`], 27.9% E2E, 46.8% Ora, 64.9% Rte; `B2_causal` 60.3% Rte; `B3_split` 33.0% MK / 12.0% global MK).
3. **Untruncated `H8` rollout (PR #134):** Keeping 3-grade `A_base` on root/domain channels preserved routing (68.9%) and MK recall (52.8%), while `C1_3grade_sink` cut `global` volume 81% (31.0 -> 6.0 items/turn). On 4x4 replay, `H8` had 0 overflows, 14.0 mean items on turns 2–4, and 62.8 cumulative (-51% vs `A0_prod_cap`).
4. **Full-matrix reversal:** Testing higher effort proved grade deflation was a **`haiku_low` reasoning-depth artifact**. Moving `B1_2grade` from `haiku_low` to `haiku_med` lifted MK recall 35.8% -> 56.6% (+20.8 pts), MK precision 19.7% -> 33.5%, MK F1 25.4 -> 42.1, useful precision 51.3% -> 74.3%, and routing 64.9% -> 73.5%. Conversely, raising effort on broad-recall `H8` inflated volume (29.7 -> 34.3 -> 37.7) and lowered MK F1 (29.1 -> 26.6 -> 24.8).

## 4. Full 7 Prompt Families x 5 Model/Effort Matrix

Single-turn benchmark (N = 30) and unified 1,406-judgment Opus audit. `Wall` = two-wave p50/p90 turn latency; `U/>60` = rejected hallucinated IDs / calls exceeding 60s.

### Legacy `haiku_low` Baselines (Grade 1+ Delivered)

|Model|Prompt|Mean(p90)|Tok|Rte|E2E(NL)|Ora|P>=1|P=2|MKR|F1|Wall p50/90|OK/Prs|U/>60|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|haiku_low|A0_prod_cap|44.8(47)|4875|68.9|43.5(38.2)|59.1|52.7|14.2|49.1|22.0|8.5/10.2s|100/98.3|67/0|
|haiku_low|A1_nocap|78.7(128)|8507|68.9|53.2(44.9)|83.8|34.2|8.2|53.8|14.2|8.5/10.2s|100/98.3|67/0|

### 7 Prompt Families x 5 Model/Effort Configs (Grade 2+ Delivered, Untruncated)

|Model|Prompt|Mean(p90)|Tok|Rte|E2E(NL)|Ora|P>=1|P=2|MKR|F1|Wall p50/90|OK/Prs|U/>60|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|haiku_low|H8|29.7(69)|3324|68.9|38.3(32.6)|65.6|60.6|20.1|52.8|29.1|9.5/13.9s|100/98.3|33/0|
|haiku_low|A_base|36.8(83)|4065|68.9|39.6(34.8)|66.9|60.2|17.4|52.8|26.2|8.5/10.2s|100/98.3|67/0|
|haiku_low|C1_3grade_sink|33.7(65)|3727|62.3|32.5(27.0)|60.4|51.5|17.3|48.1|25.4|9.5/14.4s|100/100|28/0|
|haiku_low|C2_balanced_2g|33.9(57)|3772|68.2|30.5(25.8)|54.5|49.5|18.3|50.9|26.9|8.0/9.7s|99.2/97.5|43/1|
|haiku_low|B1_2grade|22.3(37)|2500|64.9|27.9(25.8)|46.8|51.3|19.7|35.8|25.4|7.3/8.5s|100/100|28/0|
|haiku_low|B2_causal|21.7(40)|2428|60.3|24.7(24.7)|52.6|51.3|18.0|38.7|24.6|8.3/9.9s|100/100|26/0|
|haiku_low|B3_split|18.2(27)|2059|63.6|24.0(18.0)|47.4|61.4|26.5|33.0|29.4|6.8/8.3s|100/100|28/0|
|haiku_med|H8|34.3(61)|3777|62.9|40.9(30.3)|70.8|64.1|17.6|53.8|26.6|14.1/18.9s|100/99.2|34/0|
|haiku_med|A_base|40.0(69)|4381|62.9|42.2(32.6)|72.1|61.3|16.6|54.7|25.5|12.0/19.0s|100/100|55/0|
|haiku_med|C1_3grade_sink|36.6(76)|4040|66.9|42.9(34.8)|65.6|66.2|20.2|51.9|29.1|13.5/17.4s|100/99.2|38/0|
|haiku_med|C2_balanced_2g|35.8(52)|3954|71.5|39.6(36.0)|62.3|52.8|16.4|51.9|24.9|9.1/11.0s|100/100|30/0|
|**haiku_med**|**B1_2grade**|**21.1(33)**|**2370**|**73.5**|**31.2(32.6)**|**47.4**|**74.3**|**33.5**|**56.6**|**42.1**|**10.3/12.5s**|**100/100**|**14/0**|
|haiku_med|B2_causal|19.8(38)|2229|58.3|17.5(15.7)|39.0|61.7|29.8|39.6|34.0|11.0/13.1s|100/100|26/0|
|haiku_med|B3_split|21.0(52)|2380|51.0|24.0(20.2)|45.5|57.3|20.1|37.7|26.2|12.1/30.7s|100/100|19/0|
|haiku_high|H8|37.7(63)|4165|68.9|47.4(42.7)|73.4|59.6|16.3|51.9|24.8|18.0/24.8s|100/100|22/0|
|haiku_high|A_base|44.5(71)|4898|68.9|48.7(43.8)|74.0|58.4|15.6|55.7|24.4|17.2/25.9s|100/100|37/0|
|haiku_high|C1_3grade_sink|33.2(57)|3673|66.9|37.0(31.5)|62.3|60.3|18.0|50.9|26.6|15.8/19.4s|100/100|34/0|
|haiku_high|C2_balanced_2g|27.7(51)|3064|66.9|39.6(32.6)|60.4|66.8|24.2|55.7|33.7|15.0/19.6s|100/100|19/0|
|haiku_high|B1_2grade|19.6(34)|2194|72.2|31.8(27.0)|53.2|76.3|32.4|52.8|40.1|13.4/17.2s|100/100|11/0|
|haiku_high|B2_causal|15.5(31)|1756|62.3|18.8(15.7)|37.7|80.0|34.4|40.6|37.2|15.1/19.7s|100/100|6/0|
|haiku_high|B3_split|15.9(25)|1793|64.2|24.7(21.3)|48.1|80.1|32.9|45.3|38.1|14.7/18.9s|100/100|12/0|
|helium_med|H8|31.8(48)|3477|70.2|46.1(47.2)|74.7|86.5|28.7|67.9|40.3|25.9/33.4s|99.1/99.1|2/3|
|helium_med|A_base|37.6(57)|4101|70.2|46.1(47.2)|74.7|83.1|25.3|70.8|37.3|24.9/33.6s|99.1/99.1|2/2|
|helium_med|C1_3grade_sink|35.0(49)|3796|76.8|55.2(60.7)|76.6|85.7|28.3|78.3|41.6|24.2/30.6s|100/100|4/2|
|helium_med|C2_balanced_2g|25.5(38)|2795|71.5|43.5(46.1)|65.6|86.8|32.4|67.0|43.7|22.3/28.6s|100/100|3/0|
|helium_med|B1_2grade|17.5(23)|1956|79.5|40.3(43.8)|53.2|92.7|44.2|68.9|53.9|22.2/36.1s|99.1/99.1|0/1|
|helium_med|B2_causal|14.2(18)|1592|76.8|30.5(37.1)|44.2|93.8|54.6|67.0|60.2|21.1/31.0s|99.1/99.1|1/2|
|helium_med|B3_split|17.1(25)|1911|74.2|40.3(48.3)|57.8|91.4|46.7|67.0|55.0|23.0/30.9s|100/100|0/0|
|helium_high|H8|39.1(58)|4248|71.5|51.3(50.6)|81.2|79.4|23.3|71.7|35.2|47.6/60.8s|100/100|1/3|
|helium_high|A_base|49.3(75)|5355|71.5|51.3(50.6)|81.2|74.0|19.7|73.6|31.1|42.1/58.1s|100/100|1/3|
|helium_high|C1_3grade_sink|41.0(66)|4431|66.9|50.0(46.1)|81.2|79.9|24.0|69.8|35.7|49.7/75.0s|100/100|0/4|
|helium_high|C2_balanced_2g|32.6(50)|3553|74.2|50.6(55.1)|66.2|88.4|32.6|79.2|46.2|43.6/58.4s|100/100|0/2|
|helium_high|B1_2grade|21.7(34)|2412|73.5|42.9(46.1)|58.4|90.6|38.5|69.8|49.7|43.7/99.7s|100/100|1/5|
|helium_high|B2_causal|20.3(28)|2250|66.9|32.5(37.1)|55.8|87.0|37.0|64.2|46.9|45.3/62.6s|100/100|0/2|
|helium_high|B3_split|20.9(37)|2308|66.9|40.9(39.3)|64.3|89.5|36.6|59.4|45.3|37.9/49.9s|100/100|0/2|

**Aggregate reliability (all unique single-turn calls incl. oracle scans):** `haiku_low` 1,115 calls (1 fail, 327 unk IDs, 1 `>=60s`, max 60.6s); `haiku_med` 1,104 (0 fail, 250 unk, 0 `>=60s`, max 31.9s); `haiku_high` 1,113 (0 fail, 165 unk, 0 `>=60s`, max 20.3s); `helium_med` 1,125 (4 fail, 21 unk, 17 `>=60s` [1.5%], 4 at 120s cap, max 121.8s); `helium_high` 1,133 (0 fail, 6 unk, 24 `>=60s` [2.1%], 3 `>=120s`, max 142.2s).

## 5. Antigravity (`agy`) 0% Prompt-Cache Root Cause & Live Verification

Haiku hit 56.9%–87.5% prompt-cache reads, whereas `gemini-helium` via `agy` recorded **0.0%** across all 2,258 calls (~33.2k–34.2k uncached input tokens/turn).

**Root cause:** `agy` embeds per-session metadata (conversation ID, working directory, session/account path) at the start of the system prompt. Because selector calls are stateless one-shots (and sandboxes also use ephemeral `HOME` directories), the prefix diverges before the shared catalog starts.

**Live verification (identical 21.8k-token prefix):**
1. Two stateless new-session calls sharing one stable real `HOME`: **0 / 21,841** cached tokens (0.0%) — stable `HOME` alone does not restore cross-session caching.
2. Two turns inside the same `agy` session: **19,779 / 22,084** cached tokens (**89.6%**) on turn 2.

Recovering `agy` caching requires either stateful per-channel session pooling (managing history growth and resets) or direct Gemini API calls without session-ID prefixes.

## 6. API Cost Comparison (LiteLLM Catalog Prices)

Verified LiteLLM (`model_prices_and_context_window.json`)[^litellm] rates per 1M tokens (selector turns use 33k–41k input tokens, below Haiku's 100k 5x tier):
- `claude-haiku-5-5` (`<=100k`): input `$0.10`, output `$0.50`, cache read `$0.01`, cache write 5m `$0.125`, 1h `$0.20` (1h rate applied below to match observed writes).
- `gemini-helium`: input `$1.50`, output `$7.50`, cache read `$0.075` (implicit cache misses billed at `$1.50`, no cache-write surcharge).

Cost per 1,000 turns (and per 2,500 turns/day, observed traffic) at observed/0% vs repaired 85% and 90% cache:

|Config|In/Out|Obs Hit|Obs/0% /1k (day)|85% /1k (day)|90% /1k (day)|Out Floor/1k|
|---|---:|---:|---:|---:|---:|---:|
|haiku_low x H8|41.0k/2.0k|63.9%|$4.23 ($10.6)|$2.59 ($6.5)|$2.20 ($5.5)|$1.01|
|**haiku_med x B1_2grade**|**40.7k/2.2k**|**58.8%**|**$4.67 ($11.7)**|**$2.64 ($6.6)**|**$2.26 ($5.6)**|**$1.08**|
|haiku_med x H8|40.9k/3.2k|61.5%|$4.97 ($12.4)|$3.15 ($7.9)|$2.76 ($6.9)|$1.58|
|haiku_high x B1_2grade|40.3k/3.7k|84.5%|$3.46 ($8.7)|$3.42 ($8.6)|$3.04 ($7.6)|$1.87|
|helium_med x B1_2grade|33.2k/6.1k|0.0%|$95.86 ($239.7)|$55.61 ($139.0)|$53.24 ($133.1)|$46.01|
|helium_med x H8|33.4k/8.0k|0.0%|$110.18 ($275.4)|$69.67 ($174.2)|$67.29 ($168.2)|$60.02|
|helium_med x C1_3grade_sink|34.2k/8.5k|0.0%|$114.91 ($287.3)|$73.54 ($183.8)|$71.10 ($177.8)|$63.68|
|helium_high x B1_2grade|33.2k/14.8k|0.0%|$160.89 ($402.2)|$120.74 ($301.8)|$118.38 ($295.9)|$111.17|

**Why output tokens dominate Helium:** `gemini-helium` costs 15x per token and emits 3x–4x more output tokens (thinking + JSON replies) at `medium` (6.1k–8.5k vs 2.0k–2.2k/turn). Caching only discounts input, so 85%–90% cache cuts Helium cost by just 36%–44%: uncacheable output tokens alone (`$46–$64`/1k, 83%–87% of the 85%-cached bill) keep `helium_med` **21x–28x** costlier than `haiku_med x B1_2grade`.

## 7. Why `haiku_med x B1_2grade` Was Chosen to Ship

- **Stronger quality/volume balance over `haiku_low x H8` at matched-cache cost parity:** Cuts volume 29% (29.7 -> 21.1, p90 69 -> 33, max 86 -> 50), lifts routing +4.6 pts (73.5%), useful precision +13.7 pts (74.3%), MK precision +13.4 pts (33.5%), MK recall +3.8 pts (56.6%), and MK F1 +13.0 pts (42.1), with 100% parse rate, 0 calls >60s, and lower p90 latency (12.5s vs 13.9s). Tradeoffs: p50 latency rises slightly (10.3s vs 9.5s), observed-cache batch cost is $4.67 vs $4.23/1k (matching at equal 85% cache: $2.64 vs $2.59/1k), and overall read recall drops (31.2% vs 38.3%) solely in bulk cleanup logs (19/65 vs 30/65) while routine non-log recall ties (29/89 = 32.6%).
- **`haiku_high` trades latency and F1 for little gain:** Although `haiku_high x B1_2grade` had slightly lower mean volume (19.6 vs 21.1), slightly higher useful precision (76.3% vs 74.3%), and lower observed batch cost ($3.46 vs $4.67/1k due to 84.5% vs 58.8% batch cache hits), at equal 85% cache it costs more ($3.42 vs $2.64/1k), runs slower (p50 13.4s vs 10.3s), and scores lower on MK recall (52.8% vs 56.6%) and F1 (40.1 vs 42.1).
- **`helium_med` tradeoffs:** Clearly higher quality (`B1_2grade` F1 53.9, 92.7% useful precision, 79.5% routing, 0 unknown IDs; `C1_3grade_sink` 78.3% MK recall, 55.2% E2E; `helium_high` doubles latency and drops F1), but ~2.2x slower (p50 22.2s, p90 36.1s), 1.5% calls `>=60s`, 0% stateless `agy` cache, and 21x–28x costlier even with repaired caching. Lower-output candidates (e.g. `helium_low` or Flash-tier models) remain the next follow-up if higher precision is needed later.

[^h8]: Untruncated grade 2+ delivery
[^ship]: Switch to the two-grade prompt
[^litellm]: LiteLLM price list
