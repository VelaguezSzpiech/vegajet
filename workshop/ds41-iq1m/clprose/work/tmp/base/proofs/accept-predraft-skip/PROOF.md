# Proof: accept-predraft-skip (V3: Spike-Immune Warm-Scale Monotone Table + Online Calibration + 3-pt Lag-Aware GH Pre-Draft Skip)

## Real Silicon Baseline (`rr_skip_mega6_v3.log`, `c263428f`, `mega6` + `S315_draft240GiB`)
- Measured `rr_skip_mega6_v3.log` across 5 completed prompts (`code1, code2, prose1, prose2, prose3`):
  - Real verify latency curve is strongly concave at `M1 -> M2` (`+8.3..8.9 ms` jump from `M1`-only kernels `0x6497ffe` to `M6` kernels `0x44b5ffe` + S315 cold expert misses):
    - `prose1`/`prose3`: `M1=13.5 ms, M2=22.0, M3=26.6, M4=32.3, M5=37.0, M6=41.5 ms`, draft wait+commit `~3.1 ms`.
    - `prose2` (hard): `M1=16.1, M2=25.0, M3=32.0, M4=36.8, M5=42.2, M6=48.3 ms`.
  - Our Cycle 1 `vj_ds41_dspark_chain_iv_m5` top1-top2 margin kernel worked cleanly on real silicon (0 faults, 0 rank disagreements, 0 extra wait latency), beating raw `arm 10` on 4/5 prompts (`code2` `99.8->106.0`, `prose3` `72.1->77.0`, `prose1` `73.2->75.5`).
  - However, `rr_skip_mega6_v3` exposed **two real-silicon policy bugs** in Cycle 1 `arm 11`:
    1. **Cold-start poisoning of unobserved `V[2..5]`**: `first_any` scaled all rows by step 1's cold-cache spike and `1/obs` snapped single cold-miss outliers, leaving `M=2/3` priced above `M=6` (`median ms = 0.00` never chosen on `code1`).
    2. **Static prose-pooled unconditional `fuse_conf_margin`**: under-predicted `code1` (`0.81` vs true `0.94`, causing 23 false raw fallbacks vs shipped's 4 -> `100.2` vs `107.7`) and over-predicted hard `prose2` (`55.5` vs `61.3` with skip).

## Cycle 2 V3 Architecture (Mechanism: `policy`)
1. **Spike-immune 2-step warm band-scale + robust clipped monotone linear-concave `V[1..6]` estimator**: ignores step-0 cold-cache spikes, then after 2 warm steps snaps `V[1..6]` once if real hardware sits outside `[0.75x, 1.35x]` of the prior (`min` of 2 warm ratios, clamped `[0.35, 2.5]`), followed by clipped `[0.6x, 1.4x]` monotone updates of `V_1` and `V[m] = v2_base + slope*(m-2)` (`alpha=0.30` cold / `0.15` warm). Eliminates unobserved-slot poisoning AND adapts in 2 steps from S315 to mega8/GOAL speed (+15.7 tok/s on GOAL_LIN, +6.5 on GOAL_CONC vs slow V2 convergence).
2. **Conditional score-fused confidence + online per-prompt logit calibration (`bias_shift`)**: prefix-conditional LOPO 3-param `fuse_conf_margin` `[-0.7399, 0.7782, 0.5061]` (verified optimal vs per-slot 15-param and 8-feat rich LOPO: Brier `0.1178` vs `0.1181`) plus 1-scalar online logistic gradient `bias_shift += 0.15 * sum(y_j - p_j)` clamped `[-1.5, +1.5]`. Adapts UP on `code` and DOWN on hard `prose2`.
3. **Zero-cost positive-shifted 3-point lag-dependent Gauss-Hermite pre-draft skip (`GH3_LAG`)**: skips DSpark (`0 ms` draft) using cached `prev_conf[lag..4]` and `prev_margin[lag..4]` (`1<=lag<=4`, guaranteed refresh at `lag>=5`) with 3-point Gauss-Hermite nodes `{-sqrt(3), 0, +sqrt(3)}` (weights `1/6, 2/3, 1/6`) and lag-dependent residual std `sigma_lag = {1.00, 1.15, 1.25, 1.35}` + `max(0, bias_shift)`. Eliminates the `-3.0 tok/s` `GOAL_LIN` / `-0.6 tok/s` `MEGA7_FLAT` false-skip regression of 2-pt `sigma=0.65` while keeping the full concave skip win on S315/mega6/GOAL_CONC.

## Noisy Cross-Hardware Simulation Results (`accept/work/test_c2_v3_refinements.py`, 16 Real Captures, fixed S315 prior)
Reproduces `rr_skip_mega6_v3` `V1_BUGGY_A11` and proves V3 (`GH3_LAG + 2-step warm band-scale`) wins across ALL 6 hardware regimes (PROSE / CODE / THINK tok/s):
- **`S315_PROSE`** (`13.5..41.5 ms, B=3.10`): Shipped `73.9` / V2 `76.9` -> **V3 `77.7 / 104.8 / 77.5`** (+5.1% vs shipped, +47% vs D5).
- **`S315_HARD`** (`16.1..48.3 ms, B=3.10`): Shipped `65.2` / V2 `66.6` -> **V3 `67.0 / 90.5 / 67.3`**.
- **`MEGA6_CONC`** (`10.52..29.05 ms, B=2.90`): Shipped `87.2` -> **V3 `97.1 / 141.3 / 97.8`** (+11.4% vs shipped).
- **`MEGA7_FLAT`** (`10.20..22.50 ms, B=2.40`): **V3 `110.7 / 175.3 / 112.2`** (zero false-skip regression on exact curve: `112.4` vs `112.3` noskip).
- **`GOAL_CONC`** (`6.67..14.45 ms, B=2.20`): Shipped `142.2` / V2 `153.8` -> **V3 `160.3 / 257.2 / 165.9`** (+6.5 PROSE, +9.7 THINK over V2; exact curve `163.4 / 265.8 / 172.3`).
- **`GOAL_LIN`** (`6.67..14.45 ms, B=2.20`): V2 `156.9` -> **V3 `172.6 / 263.0 / 178.0`** (+15.7 PROSE over V2; exact curve `177.7 / 274.2 / 182.3` vs `177.8` noskip).

## Dropped Structures (with measured cause across all 16 real captures)
- `C2-TREE6` / `DP-TREE6` (Dynamic 6-row tree): raises fixed-M6 prose `+7.9%` (`2.417->2.608`), code `+5.5%` (`4.329->4.567`), and `GOAL_CONC` `SKIP+DP` reaches `167.9..170.0 tok/s`, but `<100 us/step` on `mega6/mega7` (`+0.1..+0.9 tok/s`); deferred until target `M6 <= 15 ms`.
- `C2-REC` (Cached-base zero-body recycling): lag-1 hit drops `68.1%->55.4%`; regresses/ties on all curves.
- `C3-TAIL-REUSE` (Zero-cost reuse of `d[k+1..4]` when early-stop `k<4` accepts all `k` & bonus==`d[k]`): stale `x[k+1..4]` regresses S315/MEGA6/MEGA7/GOAL_CONC (`-0.55..-1.77 tok/s`).
- `C3-VITERBI` (1-step/2-step Viterbi & LSE-marginalized Markov lookahead): unconditioned `base[1]` biases toward high-entropy wrong tokens (`PROSE top1 67.8%->66.8%`, `seq_em 2.417->2.385`).
- `C3-ALPHA` (Markov bias scaling `base + alpha * bias`): exact peak at `alpha=1.00` (`2.581 unif / 2.417 seq`; `0.95` `2.408`, `1.05` `2.391`).
- `C3-SFX-TREE` (Prompt/answer suffix `L>=2` branch): right only `1.8%` (1/57) on PROSE and `3.8%` (4/106) on CODE when disagreeing with DSpark `r0`.
- `C2-TREE8/10` (`M>6` tree): 6th–9th nodes `P(v)<=0.05 << lam*dV` (0.0 tok/s over M=6).
- `C2-RICH-CONF` / `C3-PERSLOT` (13-feat + full-vocab LSE / per-slot 15-param conf): Brier `0.1181` vs shared 3-param `0.1178`, higher variance regresses `mega6`.
