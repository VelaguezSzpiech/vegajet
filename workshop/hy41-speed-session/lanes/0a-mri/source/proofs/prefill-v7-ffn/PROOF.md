# IronGate Proof: `prefill-v7-ffn` — Structural FFN Redesign (Pure Exact FP32)

## 1. Measurement & Ranking
From MEASURED 64-row v6 runs (`prefill/work/cards/v6-64-c0.log`, `v6-64-c2b.log`), FFN is the #1 bottleneck (58% of 42-layer prefill, `2750.8 us/layer` on card 0, `2748.4 us/layer` on card 2 = 112.8 ms per 64 tokens across 41 MoE layers, 0.188 of FP32 peak):
- `up_iq4xs` (5 classes `t16/t8/t4/t2/t1`): `1208.1 us` (`t16` has only 9 tasks = 36 WGs on 60 CUs, `arithm=12%`, 18 KiB `LDS_ACC`, `head_half`, `sched_barrier` -> `309.6 us`; `t4/t2/t1` are 60–78% LDS bank-conflict bound on `ds_read_b64`).
- `down_iq4xs` (5 classes): `660.6 us` (same `t16` under-occupancy + 56–80% LDS bank conflicts).
- MoE plumbing (`router` 125.9 + `plan` 30.8 + `gather`×5 87.7 + `act`×5 66.8 + `combine` 96.2): `407.4 us` (13 launches; `router` uses O(512²) rank loop on 64 waves; `combine` uses only 12 WGs on 60 CUs; `gather`/`act` launch 5 sequential grids with up to 97% empty WGs).

## 2. Structural Changes (All Pure Exact FP32, `hy41_fp_check.py` PASS)
1. **Eliminate `T=16` (`LDS_ACC`) class**: `vj_hy41_pre_plan_v2` splits experts into 4 tile classes `T={8,4,2,1}` (`r = n & 7; c0 = n/8 + (r>4)`) with vectorized `VjU4` `ids` lookup.
2. **Zero-LDS, batched-`s_load_dwordx16`, persistent 256-th `IQ4_XS` experts** (`vj_hy41_pre_{up,down}_iq4xs_v7_t{8,4,2,1}`): decodes 4 nibbles at once in registers via `v_perm_b32` + `(m << 8) - m` mask (`0` LDS, `0` bank conflicts, `0` `__syncthreads()`), batches `x` loads into 2–4 `s_load_dwordx16` per `s_waitcnt`, uses persistent strided grid (`a.pad = gx`, never `gridDim.x` on KFD). Persistent 4-class `v7` entrypoints also added for `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`.
3. **High-occupancy MoE plumbing**: `vj_hy41_pre_router_v2` (16-round wave `__shfl_xor` max with exact NaN/`-inf`/tie total order), unified 1-launch `vj_hy41_pre_gather_all` & `vj_hy41_pre_act_all`, and 96-WG `vj_hy41_pre_combine_v2` (`6 x (N/32)*8`).

## 3. `irongate/sim/forecast` Pre-Card Forecast (`sim_ffn_light_v6.log` vs `sim_ffn_light_v7b.log`)
- MoE + Experts L30: **2,061.2 us -> 1,360.3 us (-700.9 us/layer, 1.52×)**:
  - `router`: `86.1 -> 21.5 us`; `plan`: `44.2 -> 8.1 us`; `gather`: `49.3 -> 16.7 us`; `act`: `29.4 -> 11.9 us`; `combine`: `79.0 -> 14.5 us`.
  - `up_iq4xs`: `1168.8 -> 868.0 us` (`local` 27–78% -> **0%**, `arithm` **68–87%**).
  - `down_iq4xs`: `604.5 -> 419.6 us` (`local` 20–80% -> **0%**, `arithm` **77–90%**, `memory` **39–90%**).
- Expected real-card FFN L30 (adding ~10% sim margin on experts + real-card plumbing savings): **2,750.8 -> ~1,970 us (-781 us/layer = -500 us/tok DERIVED across 41 MoE layers)**.

## 4. Refutation Criterion
Refuted if v7 fails accuracy (`relL2 > 2e-6` or wrong IDs) or repeat determinism, or in alternating 64-row A/B on card 0 FFN L30 v7 > 2,200 us (saving < 550 us/layer).
