# Official benchmarks: DeepSeek-V4.1-Flash on 3x MI50
Updated 2026-12-22. The only table to quote. Every number is measured and read from a saved `summary.json`; predictions are not allowed in the first two tables.

**The number: raw decode is 115 tok/s with the new fast setup** (T3, one token at a time, no guessing ahead). It exists only in the test engine `math_engine_workers/w19_verify_fast/frozen/fb8f70db`. The live engine still runs at 66 and has the two faults below.

**Long contexts.** Older builds become very slow above 512 tokens (prompt plus answer): raw 51 tok/s after 560 prompt tokens, 13 after 3,083. Fixed and measured in the test engine on 22 Dec with identical text: 97-102 tok/s after about 550 tokens, 96 after 867, 96-99 after 1,461, 94-97 after 3,083 (table "After a long prompt" below). All other numbers on this page were measured below 512 tokens unless stated.

**Read this with it:** 115 is the average of first passes and repeats of the same prompts. On text the engine sees for the first time it is **110.5 tok/s** (prose 106, code 111, repeated text 115); on a repeat 119.6. Quote the first-pass number for new text. The old setup measured the same way: 64.1 first pass, 66.3 repeat. Measured cause: on a first pass the Engram rows come from the SSD (about 82 reads per token), on a repeat from main memory; that costs 0.94 ms per token.

## Raw decode
Average over 6 runs (prose, code, repeat; each first pass and warm; 64-128 new tokens), averaged in ms per token.

| Setup | tok/s | ms/token | Lowest-highest | Status |
|---|---:|---:|---|---|
| **T3, standard** | **66** | **15.2** | 64.5-68.0 | the reference; 3 separate sessions gave 65.8, 65.9, 65.9 |
| **T3, new fast setup, norm fault fixed** | **110** | **9.1** | 103.3-116.6 | one run, 22 Dec 2026; output identical to the old setup on the same fixed engine, which ran at 65.2 |
| **Same + lane moves + merged shared-expert kernel** (`VJ_DS41_RAW_SHARED_MEGA=1`) | **115** | **8.7** | 105.7-123.2 | two runs, 114.5 and 115.1; switch off in between: 109.5 and 109.1; output identical |
| Same + attention lane moves | 109 | 9.1 | 103.1-115.5 | one run; no measurable gain |
| T3, new fast setup, norm fault still in | 109.5 and 107.6 | 9.1 and 9.3 | 100.2-116.5 | two runs |
| Q2 experts | 89 | 11.3 | 85.1-92.2 | **failed quality**: KL 0.228, 84.7% same top choice vs T3 |

What made it faster (22 Dec, one run each, fault still in): kernel code moved from main memory to card memory 63.6 -> 97.8 tok/s; merged big kernel 106.3; attention v2 pair 109.5. Flags: `VJ_CODE_VRAM=1`, `VJ_DS41_RAW_WOB_V2=1`, `VJ_DS41_FITQ_RAW_FUSE_STAGE0=1`, `VJ_DS41_SOL_CSA_V2=1`, `VJ_DS41_SOL_DUAL_V2=1`.

## Two faults that affect older numbers
1. **Missing weight:** `attn_norm.weight` was never applied, in all 40 layers, with the 4-bit trunk. All T3 and Q2 results before 22 Dec have this fault, including the first 82.8% quality score. Fixed in `w18_combined`. Rescored with the weight restored: still 82.8% same top word as the original model (KL 0.381, was 0.399), so this fault is not what costs the quality. The same pack run on the CPU without our engine scores 83.7% (KL 0.367): the loss is in the pack, not the engine.
2. **Batched prompt pass:** below position 512 it reads the wrong compressed attention rows. This affects the guessing-ahead speeds below (76, 132, 290). Fixed by `math_engine_workers/w12_verify/fix/prompt_sel_fix.patch` and tested on the cards; not in the live engine. With both fixes, guessing-ahead text is bit-identical to the same path without rejected guesses (10 of 10 prompts) and as close to the original model as raw (90.5% against 89.0% same top word, 401 positions). It can still differ from raw text, because the two paths round differently.

## Raw is not what a user sees
| Case | tok/s | Note |
|---|---:|---|
| Through the HTTP server today | 52 | guessing ahead off; one run per prompt |
| Guessing ahead (lossless), new prose | 76 | `live_baseline_w33` |
| Same, code | 132 | |
| Same, repeated text | 290 | not normal use |
| Reading a long prompt | 181-218 | 3,427 tokens took 18.9 s |

## Guessing ahead on the fixed fast engine (interim, 22 Dec 2026)
Measured, first pass, raw in the same load, 300 new tokens. Interim: DFly2 on 6 of 10 texts, DSpark on 3 of 10. These replace the 76 and 132 above, which come from the faulty engine.

| Text | Raw | DFly2, pausing when unsure | Ratio |
|---|---:|---:|---:|
| Story | 105.0 | 99.0 | 0.94 |
| Advice | 105.0 | 100.0 | 0.95 |
| Train | 104.9 | 108.1 | 1.03 |
| Essay | 102.5 | 104.9 | 1.02 |
| German | 105.2 | 125.8 | 1.20 |
| **Prose, mean of 5** | **104.5** | **107.5** | **1.03, not a proven gain** |
| Code (CSV) | 111.3 | 166.7 | 1.50 |

DSpark, the built-in head, prose only (story, advice, train): 97.1 tok/s with the 32k shortlist, 96.5 without, raw 110. Slower than raw on all three texts; work on it for prose has ended.

DSpark on code, no shortlist, tuned stop rule, measured on first passes (two runs each):

| Text | Raw | DSpark | DFly2, same text |
|---|---:|---:|---:|
| Code (CSV) | 111.4 / 114.9 | 186.0 / 181.8 | 162.5-179.4 (newest run 179.4, raw 110.9) |
| Code (SQL) | 111.4 / 107.7 | 139.8 / 138.1 | 131.2 (one run, raw 108.8) |

On the CSV text all 138 speculative rows are bit-identical to the same path without guessing. The raw fallback steps (24 on SQL) are not covered by that check.

The advertised 3x is not reachable on prose with this DFly2 head: it gets 2.17 tokens per step there (4.20 on code).

## Final test engine (22 Dec 2026)
`math_engine_workers/w22_final`: DSpark with one stop rule for prose and code, both faults fixed, Engram scales in main memory (6.1 GB), split raw step, table move, batched prompt reading. Measured, first pass, one run per text, short contexts, raw and guessing in the same load. Not the live engine.

| Text | Raw | With guessing | Ratio |
|---|---:|---:|---:|
| Sleep | 110.3 | 111.7 | 1.01 |
| Review | 111.8 | 111.9 | 1.00 |
| Code (CSV) | 117.0 | 185.8 | 1.59 |
| Code (SQL) | 113.1 | 133.5 (check dumps on) | 1.18 |

Essay, German and bread, on an earlier build without the split raw step: raw 108.8 / 110.1 / 109.9, with guessing 108.6 / 109.1 / 108.4. Text check on SQL: 281 of 281 guessed rows and 18 of 18 raw rows bit-identical to one-by-one calculation; that check stays below 512 tokens.

### After a long prompt
Engine `5b0a351b`, 128 new tokens, two runs each (code: 200 tokens, one run).

| Prompt tokens | Raw before the fix | Raw | With guessing |
|---|---:|---:|---:|
| 548, prose | - | 97.0 / 101.2 | 110.2 / 112.6 |
| 560, prose | 51.4 | 98.3 / 102.0 | 116.1 / 118.1 |
| 1,461, prose | - | 95.7 / 98.7 | 107.7 / 109.2 |
| 3,083 (merged engine) | 12.9 | 93.9 / 97.0 | 121.8 / 126.3 |
| 743, code | - | 95.4 | 142.5 |

Text check above 512 (code after 743 tokens): 195 of 195 guessed rows and 4 of 4 raw rows bit-identical to one-by-one calculation.

### Reading a prompt
| Case | Result |
|---|---:|
| 560 tokens, new | 2.4 s (230 tok/s) |
| 3,083 tokens, new | 15.6 s (197 tok/s), peak junction 76 C |
| 560 tokens, from the prompt cache | 0.03 s |
| 3,083 tokens, from the prompt cache | 0.09 s |

The cache is cleared in the merged engine `08c4a71e` (start script `w22_final/final_merge.sh`): the fault that could mix two runs is fixed and tested on the cards. Saving costs 2.9% of raw speed while answering. Older engines with the cache stay blocked. The wide path (128 rows) reads 600 tokens at 285-289 tok/s without heat pauses; it is not switched on, because its heat pause is unproven.

## Why other raw numbers were around
| Number seen | What it was |
|---|---|
| 60-63 (and 56) | T3 with the `RAW_DOWN_H128` option that Q2 needs. It makes T3 slower. Not the standard setup. 56 was an older build of it. |
| 64.5 | T3 with an experimental fused build. Not faster. |
| 65-68 | Standard T3. The spread is prompt to prompt. |
| 67.78 | The single best standard run (warm prose, 14.753 ms). Used as the Iron Rule baseline; too flattering as a headline. |
| 72-82 "prose" | Guessing ahead was on. Not raw. |
| 75-81 raw | Withdrawn predictions; the kernels were slower on the cards. |
| 98-140, 160-217, 200+ | Predictions and goals. |

## Kernels measured and rejected
**Correction, 22 Dec:** `sol_csa_v2` and `sol_dual_v2` are identical in output and faster in a later one-card test (65.1 -> 60.7 us for the four attention kernels) and in the engine once kernel code is in card memory. They are now part of the fast setup. The table is the earlier test.

One card, standalone, old and new alternated 4 times (22 Dec 2026). Microseconds per call; not a tok/s figure.

| Kernel | Old | New | Output | Verdict |
|---|---:|---:|---|---|
| `sol_csa_v2` | 19.2 | 27.8 | identical | slower, rejected |
| `fitq_shared_gu_v2` | 24.1 | 27.8 | **wrong** | rejected |
| `sol_dual_v2` | 22.9 | 27.2 | identical | slower, rejected |

Neon had predicted 2.1-2.4 ms/token saved; measured 0.66 ms/token lost. The 77-81 tok/s prediction is withdrawn. Data: `math_engine_workers/w5_dense_trunk_neon/live_fair.json`, `live_fair_abba.txt`.

## Rules from now on
1. "Raw decode" means the first table: standard flags, no guessing ahead, all 6 runs, mean ms per token. No best-run numbers.
2. A new kernel is compared with standard T3 run back to back on the same binary.
3. Every quoted number says measured or predicted. A prediction never goes in the first two tables.
4. Q2 speed is always quoted with its quality result.

Sources for guessing ahead: `math_engine_workers/w11_dfly2/data/f3*`, `math_engine_workers/w21_dspark/live`.

Sources for the fast setup: `math_engine_workers/w20_raw_mega/live/sm-*`, `math_engine_workers/w18_combined/live/fixA-*`, `math_engine_workers/w5_dense_trunk_neon/live/code*`. Older: `s3_lanes_w36/live_raw_m1_base`, `math_engine_workers/opus_rung12_q2_dynk_bytediet/live/live_raw_m1_base`, `math_engine_workers/opus_q2_ffn_wiring/live/{live_raw_m1_base,live_raw_m1_h128_w38,live_raw_m1_q2_overlay}`, `math_engine_workers/astra_megabuild_fuse_and_build/live_raw_B_pillar_R`, `s3_lanes_w36/{live_raw_m1_h128_w38,live_baseline_w33}`, `s3_lanes_w38/live_multislot_4_v4`.
