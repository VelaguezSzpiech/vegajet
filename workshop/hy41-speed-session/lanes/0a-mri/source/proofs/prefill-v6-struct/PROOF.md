# Prefill v6 Structural Parallelization (N=64 A/B)

## Measured v5-64 Baseline (`cards/v5-64-c0.log`, `cards/v5-64-c2.log`)
- Attention L2 (window, pos 5120, 64 tok): **3907.0 us** (pre_site `676.7 + 995.0 = 1671.7 us`, pre_values `395.2 us`, pre_score `409.7 us`, small GEMMs `1106.9 us`).
- Attention L1 (sparse, pos 1984, 64 tok): **4916.1 us** (pre_site `683.7 + 980.4 = 1664.1 us`, pre_values `1746.1 us`, pre_score `530.3 us`, small GEMMs `883.8 us`).
- FFN L30 (64 tok): **3245.8 us** (dense GEMMs `router 213.1 + rd 203.8 + sh_g 189.5 + sh_u 190.2 + sh_d 189.8 + ru 200.3 = 1186.7 us`).
- Derived 42-layer 64-tok baseline (without exchange): **4832.5 us/tok** (~207 tok/s).

## Four Structural Changes
1. **Parallel wait-free HC site (`vj_hy41_pre_site_{part,mix,out,norm}`)**: replaces 2-workgroup serial `vj_hy41_pre_site` (58/60 CUs idle) with 48xG workgroups (384 waves = 6.4 waves/CU at N=64), `s_load_dwordx16` broadcast of `fn`/`post_norm`/`next_norm`, and wait-free last-to-arrive deterministic fixed-order reduction. `irongate/judge.py parallelize`: 7/7 faster, usual gain 1361 us/layer.
2. **Parallel single-pass `vj_hy41_pre_values_v2`**: root cause of 1746 us at pos 1984 was (a) only 176 waves (2.9 waves/CU) looping serially over all W=32 waves, (b) `half=0..1` double-pass reading cache 2x, (c) `__builtin_amdgcn_sched_barrier(0)` forcing `s_waitcnt lgkmcnt(0)` on every `s_load_dwordx16` and `s_waitcnt vmcnt(0)` on every `global_load`, (d) 8 separate waves reading 5.77 MB `a.e` independently. v2 splits W into K<=8 chunks (1408 waves = 23.5 waves/CU), uses 256-thread WGs (4 waves sharing CU K-cache for `a.e`), single-pass 32 tokens (62 VGPRs, 0 spills, 0 LDS), and 3-deep `s_load` pipelining with wait-free last-to-arrive join.
3. **Single-pass batched-load `vj_hy41_pre_score_v2`**: eliminates `half=0..1` double-pass and 1,152 per-dimension `s_waitcnt vmcnt(0) lgkmcnt(0)` stalls; issues all 8 `global_load_ushort`s in one clause and pipelines 3 `s_load_dwordx16`s (48 VGPRs, 0 spills, 0 scratch).
4. **Fused independent Q8 GEMMs (`vj_hy41_pre_gemm_q8_multi`) + adaptive `choose_chunk`**: fuses `q_a+gate` and `routed_down+sh_gate+sh_up` sharing `cur` into single launches, and picks K-chunk <= 512 so every small GEMM reaches >= 480 waves (8-21 waves/CU) instead of stalling at 88-192 waves (~190 us single-wave floor).

## Forecast & Refutation
- Forecast: window attn `3907 -> ~1398 us`, sparse attn pos 1984 `4916 -> ~1127 us`, FFN L30 `3246 -> ~2499 us`; DERIVED 42-layer 64-tok `4832.5 -> ~2467.5 us/tok` (saves **~2365 us/tok**).
- Refuted if accuracy/determinism fails, or in alternating 64-row A/B on card 0: sparse attn > 2200 us, window attn > 2000 us, or FFN L30 > 2800 us.
