# Fused plan: Neon's single-token step + the claude lane's MTP (2026-12-22)

Owner goals since 12:17: 280 tok/s raw, 500 with MTP, fast prefill, prefix cache (`tools/q4/q4_cache.hpp`). See the end of `fused/work/forecast.txt`.

Branch `qwen4/fused`, folder `fused/src`, base neon `dd132e1`. Calculator: `fused/work/plan_fused.py`. All totals are FORECASTS; no three-card run exists.

| Case | raw tok/s | MTP, 3 drafts, 3.20 tokens/step | same, 2.45 tokens/step |
|---|---:|---:|---:|
| merged launches, exchange as slow as in Nano (9.8 us) | 235 | 463 | 354 |
| + exchange overlapped with the product (6.0 us) | 253 | 486 | 372 |
| + weights loaded ahead instead (1.8 us per launch) | 252 | 485 | 371 |
| + both | 273 | 510 | 390 |

Every row also assumes that the merged launch works with 0.5 us per wait on the card (ESTIMATE).
3.20 tokens per step is MEASURED on one chat of 96 tokens only. The kernel times are MEASURED on one card and scaled to a third (DERIVED).

## Taken from each lane
- Neon: three-card runtime, merged launches (its steps 2-5), rollback without copying state, grouped experts.
- Claude: the measured fast kernels (whichever is faster on the card wins, kernel by kernel), choice of experts by the last group,
  chained drafts without copies of the hidden state, tokens written straight to host memory.

## Order (one commit each; emulator, strict gate, then card)
1. MTP path without copies. 2. Neon steps 2 and 3. 3. Neon steps 4 and 5, once the wait's failure path is fixed (COMMON.md update 13).
4. Kernel by kernel comparison Neon / claude on the card. 5. Baseline from three equal runs, then `iron-rule compose` on the measured plan.

## What refutes it
- wait on the card > 1.5 us, or merged launch > 25 us per site: 250 is out of reach this way.
- exchange > 9.8 us and no gain from loading ahead: about 235 raw.
- fewer than 2.4 tokens per step over at least 8 different texts: MTP stays under about 390.

## Correction after the gate's review (2026-12-22, replaces the totals above)
Gate verdict on the plan as claimed: DISPROVED (one-card baseline; three cards: NO_MEASURED_BASELINE). Recount, DERIVED:

| Case | first plan | corrected | goal |
|---|---:|---:|---:|
| raw, merged launches, exchange 6.0 us | 253 | 219 | 280 |
| raw, also weights loaded ahead | 273 | 234 | 280 |
| MTP, 3 drafts, 3.20 tokens per step | 510 | 379 | 500 |

Left out before, us per step: host work between steps 294, router + choice 176, attention layers with 8 launches 79, best token 33, last mix 20, start 11.
MTP rows 2-4 cost about 2.54 ms, not 1.57. Not in the table: 60 groups may be too few to use the memory fully (+168 to +656 us).
Order of attack: (1) host time: record the next step while the card runs, card reads the chosen token itself; (2) merged launch with more waves per
unit; (3) merged sites for 2-4 rows; (4) router and choice; (5) attention layers.
