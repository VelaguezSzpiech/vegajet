# neonmtp lane notes — Mistral 5 Nano MTP Decode >= 2x Raw on Ordinary Prose

Branch: `m5n/neon-mtp` (merged `m5n/wins` @ `96f29a9`, includes `cool_down()`, `v28` wave sums, `DraftGate`, kernel-in-VRAM check).
Goal: `>= 2.0x` raw decode on ordinary prose (`~418+ tok/s`, `<= 2.39 ms/tok` vs same-day raw `~209 tok/s`), lossless greedy, real weights on 3x MI50.

## Scoreboard (Change | Before | After | Measured or Forecast)

| Change | Before | After | Status |
|---|---|---|---|
| Baseline `v26` (`run1_real.log`, 6 held-out prose x 219 tok = 1,314 tok) | Raw `201.97 tok/s` (`4.951 ms/tok`) | `mtp32k` `160.49 tok/s` (`0.79x`, `1.838 tok/st`); `mtp262k` `164.37 tok/s` (`0.81x`, `2.022 tok/st`, `dr=1.76ms ver=10.53ms`) | **MEASURED** (3 cards, real weights, 6/6 EXACT) |
| Merge `m5n/wins` `v29` (`probe_real.log`, disjoint dev prose `dev_aqueduct`/`dev_ferment` x 159 tok) | `v26` raw `202.0 tok/s` | Raw `208.5-208.8 tok/s` (`4.79 ms/tok`); `C1..C16` trunk (no head): `4.52 / 6.42 / 7.65 / 8.80 / 23.35 / 52.22 / 54.46 ms`; `k=3` full262k `164.7 tok/s` (`0.79x`, `1.83 tok/st`, `dr=1.76ms ver=9.33ms`); `mtp_shift=0` == `mtp_shift=1` (`0.825 / 2.925` on same steps 0..39) | **MEASURED** (3 cards, real weights, 100% EXACT) |
| Real-weight DFS `blk.40` tree probe (`probe_real.log`, 210 disjoint prose + 70 code positions, full 262k softmax) | Linear `K=3` jumping `E[tok]=2.087` (`1.60x` even with fast-M) | Dynamic EAGLE-2 tree on `prose_sh0`: `M=4 -> 2.281`, `M=6 -> 2.614`, `M=8 -> 2.805`, `M=12 -> 3.057`, `M=16 -> 3.171`; true-jumping cost-aware Dinkelbach tree (`avgM~4.5, avgD~3.3`): `E[tok]=2.36-2.42` (`1.86-2.03x` at `M2/M4=4.4-4.6/5.0-5.3ms, dr=0.15-0.18ms`; hard HBM@840 bound `3.53x`; opt floor `2.37x`) | **MEASURED** `E[tok]` & calibration (`probe_real.log`), **FORECAST** speed |
| Fast multi-row verify (`M=2..16`): 0-LDS 6-wave MUBUF `gemv_set_fast_m*` + free `write_mix` Q8 + `stage1_fast_m` (`gdp_step8` 64-WG 36-VGPR + 4-wave parallel `router_plan` 15-VGPR) + `stage2_fast_m*` (40 VGPR, 10.9 KB `.text`, `PF=3/2`) + `down_mix_fast_m` & `up_lat_fast_m*` BAR0 overlap + single-flush `M<=16` | `v29` `M=4` verify `9.33 ms` (`8.80` trunk + `0.53` head), `M=8` `23.35 ms`, `M=16` `54.46 ms` | Target `M=2/4/8` verify `~4.4-4.6 / 5.0-5.4 / 6.6-7.2 ms` | **BUILT & STRICT-GATED** (1-card smoke running, 3-card A/B next) |
| 2-stage full-262k draft head (`vj_m5n_draft_head.co`: 1-bit `37.75 MB` 39 VGPR + 2-bit Lloyd-Max `71.3 MB` 35 VGPR + exact Q8 top-192/rank rerank 21 VGPR + fused `blk.40` `write_mix` + 6-wave `eh_proj`) | Full 262k draft `0.586 ms/step` (`1.76 ms` / 3 drafts) | Target `~0.16-0.21 ms/step` (`~0.50-0.63 ms` / 3 drafts, `-1.15 ms`) | **BUILT & STRICT-GATED** (measuring exact 1-bit vs 2-bit recall & wall time next) |
| Lossless adaptive cost-aware EAGLE-2 tree decode (`M<=16, D<=6`, NoPE `tree_mask[16]`, `gdp_step8` `tree_mode=1`, `gdp_tree_commit`, `attn_tree_commit`) | Fixed `k=3` linear | Target `>= 2.0x` raw (`>= 418 tok/s`) on ordinary prose, 0 token diffs | **KERNELS STRICT-GATED**, engine loop next after Phase 3 measurements |

## Key Measured Facts (`probe_real.log`, 2026-12-22)

1. **`mtp_shift = 0` vs `1`**: Bit-identical acceptance on `dev_aqueduct` (`1.83`, `hit=[47,18,7]`) and steps 0..39 of `tree_probe` (`d1=0.825`, `linK3=2.925`); `mtp_shift=0` won by 1 token on `dev_ferment` (`1.83` vs `1.81`). Keep `mtp_shift=0`.
2. **All-depth `cum_p` calibration (`prose_sh0`, 210 positions, 38,400 edges)**:
   `[0.0,0.1): 0.9%`, `[0.1,0.2): 14.7%`, `[0.3,0.4): 30.1%`, `[0.6,0.7): 44.4%`, `[0.8,0.9): 83.6%`, `[0.9,1.0): 88.8%`. Sharp calibration across all 8 depths enables exact cost-aware tree pruning!
3. **Architecture & NoPE**: `blk.40` is Sparse Attention (NoPE!) + MoE; trunk has 20 GDP+MoE, 8 Attn+MoE (NoPE!), 12 GDP+Dense. Zero positional encoding in attention makes tree verification exact with a 16-bit ancestor mask (`tree_mask[16]`) and in-place KV/ikey compaction.
4. **Strict-gate summary of all new kernels (`work/build_fastm/*.co`)**:
   - `vj_m5n_gemv_m.co`: `quant_q8_rows` 15 VGPR, `gemv_set_fast_m{2,4,8}` 36-39 VGPR (6-wave, 0 LDS/spill/flat, `x4/wait=2.33-3.50`), `m{12,16}` 47-48 VGPR (5-wave).
   - `vj_m5n_overlap_m.co`: `down_mix_fast_m` 48 VGPR (`15.5 KB` `.text`, 0 spill/flat), `up_lat_fast_m{4,8}` 39 VGPR (6-wave, 48 B LDS), `stage2_fast_m{4,8}` 40 VGPR (`10.9-11.4 KB` `.text`, 3,456 B LDS, `PF=3/2`, 0 spill/flat).
   - `vj_m5n_stage1_m.co`: `stage1_fast_m` 48 VGPR (`13.4 KB` `.text`, 0 spill/flat, 64-WG `gdp_step8` + parallel `router_plan`), `attn_tree_commit` 11 VGPR.
   - `vj_m5n_gdp_step8.co`: `gdp_step8` 36 VGPR (6-wave, 0 spill/flat), `gdp_tree_commit` 12 VGPR.
   - `vj_m5n_moe_m.co`: `moe_up_m` 40 VGPR, `moe_down_m` 39 VGPR (both 6-wave, 0 spill/flat, 0-1 `mul32`, `LDavg=50-57`).
   - `vj_m5n_draft_head.co`: all 7 kernels (`pack_1bit/2bit`, `1bit/2bit_screen`, `rerank_q8`, `cand_topk8`, `bar0_top1`) 15-39 VGPR (all 6-wave PASS, 0 spill/flat).

## Next Step
- Verify 1-card `synth6m.gguf` parity (`m5n-fastm-smoke`), then run single-load 3-card `work/bench_fastm_real.jsonl` via `gq3.sh` to measure exact `fast_m` `C1..C16` timings, `--profile` stage breakdown, and 1-bit vs 2-bit draft head recall/speed.
