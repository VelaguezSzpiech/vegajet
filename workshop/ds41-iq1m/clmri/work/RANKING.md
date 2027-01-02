# Remaining critical-path gaps, ms/step (DERIVED, 8e886b4b ≡ 81e9bdae)

## mega4 pre-result ESTIMATE, 23:59, not a proof or a per-switch measurement

From clmega/work/{FIXES.md,pair.py}, all vs none, M1/M6 @16 then @1200. Savings in us: **1348 / 3551 / 1954 / 4634**. Score only the bundle; paired clean exact arms required. Do not fit unisolated knobs.
- Chain ×0.90: Engram+tap capped at host (670/2018/670/2044), head (410/1120), taskdirect (350, no extra parcopy), long-context rawsel/union (480/750). 1430/3488/1910/4264 booked. Taskdirect targets task-table traffic, not the head copy.
- Few-layer probe ×0.185: GU 330/740 (530+210). Kernel forecast ×0.641: csanew 0/429, long-context idxfast 271/600. Factors from engine.step_model. No second charge for dense layout common to both arms, per-process planar, withdrawn nofence, idxpar dependent on it, or sub-10 us kernel deltas. Unpriced code/argument placement, collapse and interactions can move either way.

## Priorities

Measured path minus GOAL.md target. Negative means within budget. Ordered by six-row gap @16, not by promise of speedup. Totals exclude new-text disk/cache costs. Times in GOAL.md; regenerate with `python3 ../src/tools/vj_step_budget.py ../../gate/math_engine/catalogs/critpath`.

| work | 1@16 | 6@16 | 1@1200 | 6@1200 | lead |
|---|---:|---:|---:|---:|---|
| dense | 2.679 | 6.701 | 2.767 | 6.775 | clkern / dsdense |
| gate/up | 0.987 | 4.001 | 1.029 | 4.379 | experts / clunlock |
| Down | 0.849 | 3.794 | 0.873 | 3.997 | clunlock |
| state | 1.387 | 3.034 | 2.089 | 3.242 | clstate |
| parallel prefix | 0.666 | 2.305 | 1.833 | 4.940 | csa / dense / flow |
| host | 0.436 | 1.319 | 0.999 | 1.344 | flow |
| copy/pub/wait | 0.842 | 1.195 | 0.492 | 1.267 | flow |
| bf16 | -0.020 | 0.157 | 0.504 | 0.801 | flow / clstate |
| sparse/rest | 0.106 | 0.007 | 1.092 | 2.132 | csa |

Raw priority: dense then state at both lengths. For M6@1200 CSA alone has 4.771 ms inside the parallel row plus 1.033 outside (including union), not the entire 5.940 parallel row. Prefixes are earlier packet work, not dispatch latency. Old clgate/work/RANKING.md is pre-merge: do not sum overlapping ideas or use its withdrawn no-fence forecast. IQ1_S held-out absolute error at 00:10 is 308 us with correction vs 268 booked (10 points including confounded runs); use ranges, not the midpoint as a grade. Chain factor 0.88, historical range 0.58–1.33. Keep the earlier mega4 prediction frozen. The later standalone kavram result is not added retroactively.
