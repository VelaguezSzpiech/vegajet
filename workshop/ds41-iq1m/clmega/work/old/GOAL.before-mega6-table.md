# GOAL (user, 2026-12-24 23:46): at least 150 tok/s raw decode, 170 tok/s on prose with drafts, 1,000 input tok/s in prefill
All experts kept, exact results, real model. A goal counts as reached only when MEASURED on the merged build and repeated.
- Raw 150 = 6.67 ms per one-row step. Today 10.52 (pos 16, exact); 12.35 at pos 1200 (exact). Floor about 6.0 (DERIVED, clunlock/work/LIMITS.md): every part has to come close to its limit.
- Prose with drafts 170: at 2.9 tokens per step (384 anchors, CPU) draft + six-row step must take 17 ms: draft 2.2, step about 15. Today 37. More accepted tokens per step count just as much.
- Prefill 1,000 = 1.0 ms per token. Today 2.76 (tile path, not merged). Floor 0.8 to 1.3 from passes of 1,024 tokens on.

**mega6-exact1200 (01:35, clmega f174b892, 20 pairs, EXACT PASS one and six rows): at 1,200 tokens one row 16.896 -> 12.350 ms (81 tok/s), six rows 42.200 -> 33.849.** Selection one row 0x6497ffe, six rows 0x44b5ffe. At 16 tokens (mega6-exact16, 01:58, EXACT PASS): 13.764 -> 10.520 ms one row (95 tok/s), 35.545 -> 29.048 six rows. Second queue on this build: no gain at 1,200 (flow_aux_tp3_p1200b, queue proven active, EXACT PASS: one row 12.720 -> 12.711 ms, six rows 33.891 -> 33.970); position 16 not measured. New baseline for proofs.
**Latest combined check, mega5-p16 (00:54, r15, 16 tokens, 8 arms in one load, 40 rounds, EXACT PASS for one and six rows in every arm):** all on 11.071 ms one row (90 tok/s), 30.269 six rows; all off 13.582 / 35.647. Alone, one row / six rows in ms: codevram -1.579 / -3.199, kavram -0.225 / -0.243, routerx -0.157 / -0.146, prep -0.071 / -0.063, mix +0.389 / -0.523, posty +0.804 / +0.499. At 1,200 tokens (mega5-p1200, 01:20, stopped by the heat guard before EXACT): one row 17.070 -> 13.126 ms (76 tok/s), six rows 42.666 -> 35.760; codevram alone -3.06 / -3.68. EXACT at 1,200 open. Without mix and posty MEASURED 10.967 one row at 16 (oneattn_ab16), single gains do not add up. Router fault solved (window offset, 50b67416).

## Time budget per step, ms (targets ESTIMATE)
MEASURED packet traces clstep/work/{tl16a,tl1200_cv0}.arm0.tsv, 8e886b4b (same tree as 81e9bdae; only eviction check differs from 1e041ffd). DERIVED exclusive path means of fastest 6/8 traced steps; not clean speed grades. Reproduce: `python3 clmri/src/tools/vj_step_budget.py gate/math_engine/catalogs/critpath`. Rounding independent.

| part | 1 @16 | 1 @1200 | 1 target | 6 @16 | 6 @1200 | 6 target | owner |
|---|---:|---:|---:|---:|---:|---:|---|
| dense projections | 4.679 | 4.767 | 2.0 | 11.001 | 11.075 | 4.3 | dsdense and dsmoe (race on one row), dsdense (six rows) |
| experts gate/up | 1.737 | 1.779 | 0.75 | 6.501 | 6.879 | 2.5 | clunlock |
| experts Down | 1.499 | 1.523 | 0.65 | 6.094 | 6.297 | 2.3 | clunlock |
| state: post_y, hc_mix, prepare | 2.187 | 2.889 | 0.8 | 4.834 | 5.042 | 1.8 | flow |
| overlapping launches | 0.966 | 2.133 | 0.3 | 3.305 | 5.940 | 1.0 | flow |
| host | 0.736 | 1.299 | 0.3 | 2.019 | 2.044 | 0.7 | flow |
| router, bf16 | 0.480 | 1.004 | 0.5 | 1.057 | 1.701 | 0.9 | flow |
| copies, publishing, waiting | 1.242 | 0.892 | 0.4 | 1.895 | 1.967 | 0.7 | flow |
| sparse attention, rest | 0.356 | 1.342 | 0.25 | 0.257 | 2.382 | 0.25 | flow |
| **sum** | **13.881** | **17.626** | **5.95** | **36.961** | **43.326** | **14.45** | |

Overlap is the earlier packet’s busy prefix up to the next start, not a dispatch gap. Already counted above (M1/M6 @16 → @1200): CSA→hc_mix 0.413/2.264 → 1.610/4.771; dense→hc_mix 0.374/0.873 → 0.344/1.000; publish→copy 0.179/0.168 → 0.179/0.168. No idle tail. `[routed]` denotes a phase, not a router kernel: routed copies, publishing and post now follow their symbols. Biggest @16 gaps: dense 2.679/6.701, GU 0.987/4.001, Down 0.849/3.794, state 1.387/3.034. At @1200 M6 overlap alone is 4.940 over budget.

**Dense budget check (DERIVED, GGUF headers):** `(105,070,592 Q5_K + 9,748,480 Q8_0) × 40 + 455,065,600 head + 216,268,800 Engram KV = 5,264,097,280 B`. Streaming once even at perfectly balanced 3 × 842 GB/s costs 2.084 ms; rank 0 trunk alone is 48,136,192 B × 40 / 842 GB/s = 2.287 ms. The 2.0 ms target is exclusive critical-path time, not achievable standalone read time under those assumptions. Hide work behind other ranks or phases; don't count the same saving twice.

## What follows
1. The known ideas add up to about 2 to 2.5 ms for one row. That is not enough: each owner needs a structural change, not another 2 %.
2. One row runs six-row kernels today (post_y, hc_mix, prepare, gate/up, Down) and reads at 25 to 40 % of the memory bandwidth. A complete one-row path of its own is the largest lever.
3. 11 dependent launches per layer at about 5 us cost 2.2 ms. Fusing neighbours that wait for each other saves twice: launch and cold start.
4. The part that is largest AFTER the last merge goes first. No work on parts under 0.2 ms.

## The loop (runs without end until the goal is measured)
One loop for all ten lanes, kept by `loop.py LANE`: MEASURE > RANK > LOOKUP > PROVE > CPU > CARD or JOIN > LEARN > MEASURE. DROP sends an unproven idea back to RANK. card.sh accepts a speed test only for proofs that went through these steps. clmega measures the combined build and renews the table above; its result is the diagnostics for everybody's next cycle. What was learned: LEARNED.tsv.
