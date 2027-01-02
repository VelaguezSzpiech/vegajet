# PARKED by the user, 26 Dec 20:11. Everything below is history until the user resumes. State: HANDOFF.md

# USER GOAL, 26 Dec 18:13: "[quote removed]"
Read by the coordinator as: real prose WITH drafts at 1M, 100 tok/s on the scoreboard average (today 81.9 = 12.2 ms per word; 100 = 10.0 ms). Plain decode stays lossless, scoreboard rules unchanged. The 20,000-word TEST of draft training is started on this (user was asked and answered with the goal); full training, a trained draft as default, and anything that loosens what counts as a right word still need the user.

# USER ORDERS, 26 Dec 11:17 (replace the speed goals in GOAL.md, GOAL-PATHS.md, COMMON.md, TRACK.md)
1. NORTH STAR: real-prose DRAFTED speed at 1M, as high as it will cleanly go. The goal of 150 tok/s raw is DROPPED; plain decode stays 100 % lossless.
2. SCOREBOARD: real prose only, short context and 1M, plain and drafted. Repeated-step speeds are out of targets and status tables. Every 1M run on real prose logs RAM expert fetches per token and wait in ms per token.
3. Merge the new default once its audit passes. Right after that: clear what keeps 188 slots + 8-bit matrices (p8, exact) from being the default.

# GOAL (user, 2026-12-24 23:46): at least 150 tok/s raw decode, 170 tok/s on prose with drafts, 1,000 input tok/s in prefill
All experts kept, exact results, real model. A goal counts as reached only when MEASURED on the merged build and repeated.
- Raw 150 = 6.67 ms per one-row step. Today 10.52 (pos 16, exact); 12.35 at pos 1200 (exact). Floor about 6.0 (DERIVED, clunlock/work/LIMITS.md): every part has to come close to its limit.
- Prose with drafts 170: at 2.9 tokens per step (384 anchors, CPU) draft + six-row step must take 17 ms: draft 2.2, step about 15. Today 37. More accepted tokens per step count just as much.
- Prefill 1,000 = 1.0 ms per token. Today 2.76 (tile path, not merged). Floor 0.8 to 1.3 from passes of 1,024 tokens on.

**mega6-exact1200 (01:35, clmega f174b892, 20 pairs, EXACT PASS one and six rows): at 1,200 tokens one row 16.896 -> 12.350 ms (81 tok/s), six rows 42.200 -> 33.849.** Selection one row 0x6497ffe, six rows 0x44b5ffe. At 16 tokens (mega6-exact16, 01:58, EXACT PASS): 13.764 -> 10.520 ms one row (95 tok/s), 35.545 -> 29.048 six rows. Second queue on this build: no gain at 1,200 (flow_aux_tp3_p1200b, queue proven active, EXACT PASS: one row 12.720 -> 12.711 ms, six rows 33.891 -> 33.970); position 16 not measured. New baseline for proofs.
**Latest combined check, mega5-p16 (00:54, r15, 16 tokens, 8 arms in one load, 40 rounds, EXACT PASS for one and six rows in every arm):** all on 11.071 ms one row (90 tok/s), 30.269 six rows; all off 13.582 / 35.647. Alone, one row / six rows in ms: codevram -1.579 / -3.199, kavram -0.225 / -0.243, routerx -0.157 / -0.146, prep -0.071 / -0.063, mix +0.389 / -0.523, posty +0.804 / +0.499. At 1,200 tokens (mega5-p1200, 01:20, stopped by the heat guard before EXACT): one row 17.070 -> 13.126 ms (76 tok/s), six rows 42.666 -> 35.760; codevram alone -3.06 / -3.68. EXACT at 1,200 open. Without mix and posty MEASURED 10.967 one row at 16 (oneattn_ab16), single gains do not add up. Router fault solved (window offset, 50b67416).

## Time budget per step, ms (targets ESTIMATE)
Renewed 02:44 by clmega on mega6. MEASURED packet trace clmega/work/traces/mega6-trace.{p16,p1200}.tsv, build f174b892, selection 0x6497ffe / 0x44b5ffe; the same state is in overnight/staging b66507d7 (switches off by default). DERIVED critical-path means of only those traced steps within 2 % of the untraced medians 10.520 / 12.350 / 29.048 / 33.849 ms: 4, 4, 2 and 3 of 8 steps (few, so blocks under 0.1 ms are noise). Reproduce: `python3 clmri/src/tools/vj_step_budget.py gate/math_engine/catalogs/critpath`. gate/critpath and DIAGNOSIS.md hold the same path. Old table: clmega/work/old/GOAL.before-mega6-table.md.

| part | 1 @16 | 1 @1200 | 1 target | 6 @16 | 6 @1200 | 6 target | owner |
|---|---:|---:|---:|---:|---:|---:|---|
| dense projections (mixpair included) | 4.392 | 4.126 | 2.0 | 9.873 | 9.793 | 4.3 | dsdense and dsmoe (race on one row), dsdense (six rows) |
| experts gate/up | 1.206 | 1.194 | 0.75 | 5.634 | 5.825 | 2.5 | clunlock |
| experts Down | 1.285 | 1.306 | 0.65 | 5.846 | 6.027 | 2.3 | clunlock |
| state: post_y, mix, prepare | 0.464 | 0.618 | 0.8 | 1.768 | 2.372 | 1.8 | flow |
| overlap (attention that hides the mix) | 0.071 | 0.113 | 0.3 | 0.801 | 3.659 | 1.0 | flow |
| host | 0.643 | 0.913 | 0.3 | 0.834 | 1.136 | 0.7 | flow |
| router, bf16 | 0.434 | 0.727 | 0.5 | 0.690 | 1.181 | 0.9 | flow |
| copies, publishing, waiting | 1.426 | 1.450 | 0.4 | 3.094 | 2.413 | 0.7 | flow |
| sparse attention, rest | 0.547 | 2.066 | 0.25 | 0.583 | 1.359 | 0.25 | flow |
| **sum** | **10.468** | **12.513** | **5.95** | **29.121** | **33.765** | **14.45** | |

Sparse attention with its overlap, all on card 0's path: six rows 1.3 ms at 16, **4.8 ms at 1,200** (csa_m6 beside state_mix 3.572, union, scores); one row 0.5 and 2.0 (csa_m1 1.587). It is the only block that grows with the context.
Card 0 holds the others up. Work / waiting for another card / idle in ms: one row @16 card 0 9.76/0.05/0.66, card 1 7.39/2.73/0.35, card 2 7.50/2.33/0.63; six rows @16 28.08/0.12/0.92, 23.20/5.36/0.57, 23.26/4.76/1.10; one row @1200 11.73/0.03/0.75, 8.77/3.50/0.24, 8.74/3.16/0.61; six rows @1200 32.55/0.11/1.11, 25.77/7.24/0.75, 26.34/6.05/1.39. Moving work from card 0 to cards 1 and 2 is worth more than any kernel under 1 ms (DERIVED, not priced).

**Dense budget check (DERIVED, GGUF headers):** `(105,070,592 Q5_K + 9,748,480 Q8_0) × 40 + 455,065,600 head + 216,268,800 Engram KV = 5,264,097,280 B`. Streaming once even at perfectly balanced 3 × 842 GB/s costs 2.084 ms; rank 0 trunk alone is 48,136,192 B × 40 / 842 GB/s = 2.287 ms. The 2.0 ms target is exclusive critical-path time, not achievable standalone read time under those assumptions. Hide work behind other ranks or phases; don't count the same saving twice.

## What follows
1. The known ideas add up to about 2 to 2.5 ms for one row. That is not enough: each owner needs a structural change, not another 2 %.
2. One row runs six-row kernels today (post_y, hc_mix, prepare, gate/up, Down) and reads at 25 to 40 % of the memory bandwidth. A complete one-row path of its own is the largest lever.
3. 11 dependent launches per layer at about 5 us cost 2.2 ms. Fusing neighbours that wait for each other saves twice: launch and cold start.
4. The part that is largest AFTER the last merge goes first. No work on parts under 0.2 ms.

## The loop (runs without end until the goal is measured)
One loop for all ten lanes, kept by `loop.py LANE`: MEASURE > RANK > LOOKUP > PROVE > CPU > CARD or JOIN > LEARN > MEASURE. DROP sends an unproven idea back to RANK. card.sh accepts a speed test only for proofs that went through these steps. clmega measures the combined build and renews the table above; its result is the diagnostics for everybody's next cycle. What was learned: LEARNED.tsv.
