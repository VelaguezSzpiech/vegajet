# DeepSeek-V4.1-Flash-1017 Coder — expert hotness and trim plan (80346f, 2026-11-12)

Status: ANALYSIS (CPU only). No model was run. Data: `results/dsv41-expert-hotness-80346f.json`.

## Inputs
- ISTA `expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json` (repo rev `54229d38`):
  192 of 384 base experts kept per layer, 40 layers; Coder expert j of layer L = base expert `kept[L][j]`.
- Community ranking `rank.bin` from `kaushikvira/DeepSeek-V4.1-Flash-1017-GSQ-agentic-strata` rev `7aa29158`
  (sha256 `e77ca111…`, `.ok`): 15,360 little-endian u32 pairs (layer, base expert), hot → cold, calibrated by
  that author on agentic + coding tokens (their README: "the first 8 GiB covers 29.9 % of routed tokens").
  **EXTERNAL** calibration, not measured here.

## Results (computed here from the two files)
| Question | Answer |
|---|---|
| Median global hotness rank (0 = hottest of 15,360): ISTA-kept vs ISTA-dropped | 6,311 vs 9,338.5 |
| Share of the hottest 25 % (layer, expert) pairs that ISTA kept | **62.0 %**: ISTA's code-calibrated pruning and this agentic ranking disagree on 38 % of the hottest experts |
| Cut coldest 9 per layer (360 experts, ≈3.1 GB) | hottest expert cut is rank 11,198; **0 cuts inside the hottest half** |
| Cut coldest 20 per layer (800, ≈6.9 GB) | hottest cut rank 9,282; 0 inside the hottest half |
| Cut coldest 29 per layer (1,160, ≈10.0 GB) | hottest cut rank 8,407; 0 inside the hottest half |

(GB per expert-per-layer ≈ 0.344 GB, from `results/dsv41-placement-model-80346f.md`.)

## What follows (INFERENCE)
1. The user's "cut ~3 GB" removes only experts this ranking calls cold; even a 10 GB cut stays in the cold half.
   Quality cost is still unmeasured: gate any trimmed pack with the logits/KL check (`results/dsv41-test-harness-80346f.md`).
2. The same order is the VRAM/RAM placement order: hottest in VRAM, coldest ≈20 per layer (6.9 GB) in host RAM
   or on the PCIe lane, with no expert removed. Prefer placement first, trimming second.
3. Because ISTA dropped 38 % of the hottest-quarter agentic experts, a custom 192-expert selection made from the
   unpruned ISTA IQ2_XXS set (138.2 GB download) using an agentic ranking could beat the Coder for agent work.
   This is a later experiment; it needs disk space and a quality A/B.

The JSON holds, per layer, the Coder-local expert indices hot → cold, plus `trim_9`, `trim_20` and `trim_29` drop lists.
