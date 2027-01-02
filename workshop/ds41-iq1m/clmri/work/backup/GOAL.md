# GOAL (user, 2026-12-24 23:46): at least 150 tok/s raw decode, 170 tok/s on prose with drafts, 1,000 input tok/s in prefill
All experts kept, exact results, real model. A goal counts as reached only when MEASURED on the merged build and repeated.
- Raw 150 = 6.67 ms per one-row step. Today 13.8 (pos 16), 17.1 (pos 1200). Floor about 6.0 (DERIVED, clunlock/work/LIMITS.md): every part has to come close to its limit.
- Prose with drafts 170: at 2.9 tokens per step (384 anchors, CPU) draft + six-row step must take 17 ms: draft 2.2, step about 15. Today 37. More accepted tokens per step count just as much.
- Prefill 1,000 = 1.0 ms per token. Today 2.76 (tile path, not merged). Floor 0.8 to 1.3 from passes of 1,024 tokens on.

## Time budget of one step, ms (critical path; the parts add up). "Now" is the trace of 22:23, target = ESTIMATE of what must be reached
| part | 1 row now | 1 row target | 6 rows now | 6 rows target | owner |
|---|---:|---:|---:|---:|---|
| dense projections | 4.68 | 2.0 | 11.0 | 4.3 | clkern (one row), dsdense (six rows) |
| experts gate/up | 1.74 | 0.75 | 6.5 | 2.5 | clunlock, lane experts |
| experts Down | 1.50 | 0.65 | 6.1 | 2.3 | clunlock |
| state: post_y, hc_mix, prepare | 2.19 | 0.8 | 4.8 | 1.8 | clstate |
| overlapping launches | 0.97 | 0.3 | 3.3 | 1.0 | csa |
| host | 0.74 | 0.3 | 2.0 | 0.7 | flow |
| router, bf16 | 0.90 | 0.5 | 1.9 | 0.9 | flow, clstate |
| copies, publishing, waiting | 0.83 | 0.4 | 1.0 | 0.7 | flow |
| sparse attention, rest | 0.35 | 0.25 | 0.25 | 0.25 | csa |
| **sum** | **13.9** | **5.95** | **36.9** | **14.5** | |

## What follows
1. The known ideas add up to about 2 to 2.5 ms for one row. That is not enough: each owner needs a structural change, not another 2 %.
2. One row runs six-row kernels today (post_y, hc_mix, prepare, gate/up, Down) and reads at 25 to 40 % of the memory bandwidth. A complete one-row path of its own is the largest lever.
3. 11 dependent launches per layer at about 5 us cost 2.2 ms. Fusing neighbours that wait for each other saves twice: launch and cold start.
4. The part that is largest AFTER the last merge goes first. No work on parts under 0.2 ms.

## The loop (runs without end until the goal is measured)
MEASURE clmri: trace of the newest combined build, critical path, table above renewed -> RANK clmri with gate: largest gap to target first, forecast corrected by measured history -> PROVE owner: Iron Rule proof before code, CPU equality on real weights -> CARD one-card probe -> JOIN clmega: all switches in one run, alternating -> MERGE clint -> back to MEASURE.
After each whole-step result clmri compares forecast and measurement, corrects the gate model and writes the reason of the largest miss in one line. A refuted idea goes to docs/kb dead ends.
