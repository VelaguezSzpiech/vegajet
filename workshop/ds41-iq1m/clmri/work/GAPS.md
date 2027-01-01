# GAPS — archived 22:45 calculation, superseded by GOAL.md and clmri/work/RANKING.md

Correction 00:02: the 8e886b4b tree is now merged as 81e9bdae. The old 2 ms dense floor below omitted rank skew: rank 0 reads 48,136,192 B per layer before head/Engram (2.287 ms at 842 GB/s). The old router row included `[routed]` copies/post. Use the symbol split in GOAL.md and `vj_step_crit.py --pairs` instead. Do not book all parallel time to one owner.

MEASURED rows: clstep's dispatch timeline of all three cards on the flow chain with prebuilt lists (8e886b4b, NOT yet in staging; clstep/work/tl16a.arm0.tsv and tl1200_cv0.arm0.tsv, split by clstep/work/crit.py; same numbers as ../DIAGNOSIS.md). Parts add up to the traced step.
Floor (DERIVED): HBM bytes from the GGUF headers split over three cards at 842 GB/s; PCIe from clunlock/work/LIMITS.md. No compute or launch time in it (LIMITS adds 2.2 ms of launches). Routed experts at six rows assume 22 distinct experts per layer.

| block, us per step (measured / floor / gap) | 1 row pos 16 | 6 rows pos 16 | 1 row pos 1200 | 6 rows pos 1200 | lead (package) |
|---|---|---|---|---|---|
| dense: q_b, o_a, o_b, shared expert, q_a/kv, head | 4679 / 2000 / **2680** | 11000 / 2000 / **9000** | 4767 / 2000 / **2770** | 11075 / 2000 / **9075** | clkern, attn (P1) |
| routed gate/up | 1737 / 375 / 1360 | 6501 / 1375 / **5125** | 1779 / 375 / 1405 | 6878 / 1375 / **5505** | clunlock, experts (P2) |
| routed Down | 1499 / 230 / 1270 | 6094 / 845 / **5250** | 1522 / 230 / 1290 | 6297 / 845 / **5450** | clunlock, xdown (P2) |
| state: post_y, hc_mix, prepare | **2187** / 60 / 2125 | 4834 / 60 / 4775 | **2889** / 60 / 2830 | 5042 / 60 / 4980 | clstate (P3) |
| overlapping launches (NOT ASSIGNED to a block) | 966 / 0 / 966 | 3305 / 0 / 3305 | 2135 / 0 / 2135 | 5940 / 0 / 5940 | clstep, csa (P4, P5) |
| host | 736 / 0 / 736 | 2018 / 0 / 2018 | 1299 / 0 / 1299 | 2044 / 0 / 2044 | clstep, flow (P4) |
| router and bf16 | 904 / 110 / 795 | 1946 / 110 / 1835 | 1432 / 110 / 1320 | 2614 / 110 / 2505 | clstate (P3) |
| copies and publishing | 452 / 480 / ~0 | 980 / 2900 / ~0 | 428 / 480 / ~0 | 1030 / 2900 / ~0 | clstep (P4) |
| sparse attention, index, union | 280 / - / 280 | 180 / - / 180 | 1266 / - / 1266 | 2304 / - / 2304 | clkern, csa (P5) |
| engram, head tail, rest | 69 / - | 70 / - | 68 / - | 70 / - | - |
| waiting for another card | 374 / 0 / 374 | 33 / 0 / 33 | 41 / 0 / 41 | 31 / 0 / 31 | clstep (P4) |
| **traced step (sum)** | **13881** | **36961** | **17626** | **43325** | |
| plain step, same run | 13750 | 36900 | 17090 | 43210 | |
| tracing costs | +1.1 % | +0.3 % | +4.5 % | +0.35 % | |

The "copies" floor is a PCIe bound that can overlap kernels, so measured below it only means the copies are hidden under other work.

## Staging build itself (clmri/work/traces/a.tsv, 26c75802, one row pos 16, 5 traced steps)
Plain 15.44 ms, traced 15.74 ms (+1.9 %). Card 0 computes alone for 4.6 ms, all three together for 8.4 ms; 801 launches on the critical path. Block table: `python3 -I clmri/src/tools/vj_mri_timeline.py clmri/work/traces/a.tsv`.

## What no timeline or sweep shows (not in any row above)
| hidden cost per token | size | source |
|---|---|---|
| Engram rows of new text from disk | 1.1 ms (all at once) to 12 ms (one by one) | MEASURED, cldraft, DIAGNOSIS.md |
| experts that live in RAM: the sweep repeats one step, so they are cached and copied bytes read 0 | 1.48 % of routed experts outside the cards, 23 MB per token, about 1.7 to 3.3 ms at 14 to 7 GB/s if not overlapped | dsdense/work/NOTES.md (in-sample), time ESTIMATE |
| cold instruction cache, launch start and tail | 5 to 8 us per launch inside each kernel's time | MEASURED attn (UPDATE 63), not separable in a timeline |

## Prefill
No new correct whole path yet: clprefill's tile kernels pass one-card checks only. Present batched path (lane astra): 14.6 ms per input token = attention 4.90, ffn 4.60, prepare 2.85, router 1.50; floor about 0.8 to 1.3 ms (LIMITS.md, DERIVED). No timeline of it yet; take one when the tile path is correct.

## New text (added 2026-12-24 ~23:30)
Not in the tables above, which are sweeps. DERIVED cost of RAM experts for new text, S315, 36 cache slots: +206 us per token,
+553 us per six-row step (refitted placement: +62 / +109). Engram reads: cldraft MEASURED 1.1 ms (all at once) per token, fully
exposed in today's flow path. Measured whole-step column: still missing, commands in REAL-TOKEN.md. Staging was 26c75802 here.
