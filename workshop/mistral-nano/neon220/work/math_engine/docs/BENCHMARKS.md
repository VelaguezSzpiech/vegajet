# Official benchmarks: DeepSeek-V4.1-Flash on 3x MI50
Written 2026-12-21. The only table to quote. Every number is measured and read from a saved `summary.json`; predictions are not allowed in the first two tables.

**The number: raw decode is 66 tok/s** (T3, one token at a time, no guessing ahead).

## Raw decode
Average over 6 runs (prose, code, repeat; each first pass and warm; 64-128 new tokens), averaged in ms per token.

| Setup | tok/s | ms/token | Lowest-highest | Status |
|---|---:|---:|---|---|
| **T3, standard** | **66** | **15.2** | 64.5-68.0 | the reference; 3 separate sessions gave 65.8, 65.9, 65.9 |
| Q2 experts | 89 | 11.3 | 85.1-92.2 | **failed quality**: KL 0.228, 84.7% same top choice vs T3 |

## Raw is not what a user sees
| Case | tok/s | Note |
|---|---:|---|
| Through the HTTP server today | 52 | guessing ahead off; one run per prompt |
| Guessing ahead (lossless), new prose | 76 | `live_baseline_w33` |
| Same, code | 132 | |
| Same, repeated text | 290 | not normal use |
| Reading a long prompt | 181-218 | 3,427 tokens took 18.9 s |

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

Sources: `s3_lanes_w36/live_raw_m1_base`, `math_engine_workers/opus_rung12_q2_dynk_bytediet/live/live_raw_m1_base`, `math_engine_workers/opus_q2_ffn_wiring/live/{live_raw_m1_base,live_raw_m1_h128_w38,live_raw_m1_q2_overlay}`, `math_engine_workers/astra_megabuild_fuse_and_build/live_raw_B_pillar_R`, `s3_lanes_w36/{live_raw_m1_h128_w38,live_baseline_w33}`, `s3_lanes_w38/live_multislot_4_v4`.
