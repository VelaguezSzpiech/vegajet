# Proof: csa-idx-mx4-q4 (60-CU Fine-Grained 4-Lane/Key MX4 Index Scorer + Fused Packed Q Dispatch)

## Measured Critical-Path Block
From `clstep/work/tl1200_cv0.arm0.tsv` (`pos1200_m1.txt`, `pos1200_m6.txt`, MEASURED):
- `r0 wave_score_mx4_m6` (8 sites: L2, L8, L14, L20, L25, L30, L35, L39):
  - **M=6**: **847.2 us/step (105.90 us/site)**
  - **M=1**: **391.3 us/step (48.92 us/site)**
- `r0 idx_q_prep_m6` (8 sites): 91–92 us/step (11.4–11.5 us/site).

## Bottleneck Analysis (Floors & Utilization)
At `pos=1200`:
- Sites L2, L8, L14 (`compress_ratio=2`): `n_max = 600` keys (`600 * 68 B = 40.8 KiB`).
- Sites L20, L25, L30, L35, L39 (`compress_ratio=1`): `n_max = 1201` keys (`1201 * 68 B = 81.7 KiB`).
- Current `vj_ds41_iq1m_wave_score_mx4_m6` processes 256 keys/WG (1 lane/key, `k_i8[32]` = 32 VGPRs, 14.2 KiB LDS, 57 VGPRs):
  - Launches only **3 WGs** (`n=600`, 12 waves = 5% of 240 SIMDs) or **5 WGs** (`n=1201`, 20 waves = 8.3% of 240 SIMDs) on a 60-CU MI50!
  - Redundantly performs FP32->int8 MX4 query quantization inside every WG despite `idx_q_prep_pack_m6` already existing (measured 11.44 us vs `idx_q_prep_m6` 11.60 us in Round 3 `csa-index-mx4s2`).
  - Processes 6 tokens sequentially in 2 passes inside the same 3–5 WGs.

## Hardware Floor for `vj_ds41_iq1m_wave_score_mx4_q4_m6`
- Layout: **1 Wave64 (64 threads) per WG = 16 keys × 4 lanes/key** (`qb = lane & 3` owns one 32-dim MX4 block).
- Grid: `x = ceil(n_max / 16) * 64`, `y = m_tokens` (1 token per `blockIdx.y`).
  - `n=600`: 38 WGs (M=1) / 228 WGs (M=6, 3.8 waves/CU).
  - `n=1201`: 76 WGs (M=1, fills all 60 CUs) / 456 WGs (M=6, 7.6 waves/CU).
- Resources: `k_i8[8]` (8 VGPRs vs 32), `k_sc` (1 VGPR pre-decoded outside the 32-head loop), 4,096 B LDS (16 WGs/CU = 16 waves/CU, avoids 40-wave/CU cliff), <= 40 VGPRs, 0 spills, ~2 KiB `.text` (well below 16 KiB L1I cliff).
- Per-wave compute & LDS (32 heads × 1 token):
  - 32 × 8 = 256 `v_dot4_i32_i8` + 32 × 7 VALU/DPP = ~480 VALU cycles (0.28 us/wave).
  - 32 × 2 = 64 `ds_read_b128` (bank-conflict-free: `qb=0..3` hits banks `0..3, 8..11, 16..19, 24..27`) × 8.1 cyc = 518 LDS cycles (0.30 us/wave).
  - `q_sc` (4 floats/head) and `w_c` (1 float/head) via wave-uniform scalar `address_space(4)` `s_load` (0 LDS traffic).
  - Q L2 read: 4 KiB/WG × 456 WGs = 1.8 MiB (~0.9 us at 2 TB/s L2).
- Total floor at `n=1201`:
  - M=1 (76 waves): ~0.6 us compute/LDS + ~1.5 us loads + ~6 us launch = **~8–12 us/site** (vs 48.9 us).
  - M=6 (456 waves): ~2.3 us compute/LDS + ~2.0 us loads + ~6 us launch = **~12–20 us/site** (vs 105.9 us).

## Exactness Proof
- `q_sc` and `k_sc` are exact E8M0 powers of two (`2^e`), and `acc` is an exact int32 in `[-4608, +4608]` (<= 13 mantissa bits), so `float(acc) * (q_sc * k_sc)` has zero rounding error and equals `fmaf(float(acc), q_sc * k_sc, 0.0f)` bit-for-bit.
- Left-to-right quad DPP sum `((t0 + t1) + t2) + t3` into lane `qb == 0` reproduces the exact summation order of `wave_score_mx4_m6`, and the 32-head `sum += fmaf(fmaxf(dot, 0.0f), wc, 0.0f)` loop is identical -> **0 bit diffs** on every score.

## Wiring & Runtime Switch
- Add `FlowM6Layout::idx_q_pack` (28,416 B = 2 × 14,208 B, 256B-aligned) and `FlowM6AttnSite::pack_idx_q`.
- Controlled by per-step runtime switch `VJ_FLOW_IDX_FAST=1` (default OFF, toggleable between steps of one process for `VJ_IQ_SWEEP_OPTS`):
  - When `cv_min > 512` and `!copy_idx_to_host`, `enqueue_attn_aux` launches `vj_ds41_iq1m_idx_q_prep_pack_m6` into `lay.idx_q_pack`.
  - `select_index` dispatches `vj_ds41_iq1m_wave_score_mx4_q4_m6` for `n_max <= 8192` and `vj_ds41_iq1m_wave_score_mx4s_m6` for `n_max > 8192`.
  - Crossing steps (`cv_min <= 512`) fall back cleanly to unmodified `idx_q_prep_m6` + `wave_score_mx4_m6`.

## Forecast & Refutation
- **Forecast (DERIVED, conservative)**:
  - **M=6 pos=1200**: 105.9 -> <=30.9 us/site (**-75 us/site × 8 = -600 us/step**).
  - **M=1 pos=1200**: 48.9 -> <=15.0 us/site (**-33.9 us/site × 8 = -271 us/step**).
- **Refuted if**: Any score has >0 bit diffs vs `wave_score_mx4_m6`, strict or compiler gate fails, single-card probe at `n=600/1201` saves < 50 us/site at M=6 or < 25 us/site at M=1, or `VJ_IQ_EXACT=1` fails at pos=1200.
