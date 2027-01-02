# Proof: Compact 1x-Rolled Look-Ahead One-Row Dense Kernels (`attn-dense-row1-v3s`)

## 1. Whole-Step Refutation of v3 (`4c165f6e`) & Model Correction
- **Warm probe claim (v3 `4c165f6e`)**: 6-shape dense `126.92 -> 120.70 us/layer` (`-6.22 us/layer`) + fused `qa_kv+prep` `-2.49 to -5.00 us/layer`.
- **Whole-step measurement (`COMMON.md` UPDATE 66)**: one-row whole step moved from `14.92 / 15.00 / 15.15 ms` to `15.30 / 15.71 ms` (`+300 to +710 us` = `+7.5 to +17.5 us/layer` regression!).
- **Model correction**:
  1. Our warm probe ran each kernel 40x back-to-back with a **100% hot L1I cache**, hiding the cold-I-cache fetch penalty of code bloat!
  2. In `v3`, the 2x-unrolled `while (left >= 2)` loop + prolog + `left == 1` + `else` + `n == 1` + `side == 4` tail emitted **5 to 7 copies** of `eval_q5_tuple` / `eval_q8_tuple`, bloating `.text` from `2796 -> 4884 B` (`q5k_row1`), `2184 -> 3040 B` (`q5k_gu_row1`), `1772 -> 3444 B` (`q8_0_row1`), and **`8684 B`** (`q8_0_prep_row1`, whose cold `prepare` epilogue also unrolled 5x and inlined `e4m3_enc` twice).
  3. On `gfx906` (MI50), L1I is **32 KB shared per 4 CUs** (64 B lines). With 6+ other kernels running between launches in the real step, every launch enters with a **cold L1I**; a 4.9–8.7 KB kernel incurs 77–136 L1I cache-line fills per 4-CU cluster.
  4. Additionally, `oa` at `6/CU` (`360 WGs`) exceeds 4 WGs/CU co-residency (`56 VGPR -> 4 waves/SIMD = 16 waves/CU`), creating a 50%-occupied tail wave (`120 WGs = 2/CU`); reverting `oa` default to `4/CU` (`240 WGs = 80/grp`, exact 4 quads/WG, 0 tail, 100% co-resident) avoids tail-wave imbalance.

## 2. Compact 1x-Rolled Clamped-Prefetch Design (`v3s`)
- **Single-copy loop (`#pragma nounroll`) with clamped next-row address**:
  - Issue `nxt = fetch(w, nxt_off)` at the top of the single loop body, where `nxt_off = valid_next ? (off + step) : off` (clamping on the final iteration re-reads the already-L1D-hot last row -> 0 extra HBM/L2 traffic, 0 branch divergence, 0 epilogue copies!).
  - Fold `side == 4` tail rows into the **same single loop** by setting `n_steps = (side == 4) ? ((n + 3) >> 2) : n`, clamping `off` for out-of-range sub-rows `rs`, and guarding the LDS store with `r_idx < n`.
  - Result: **EXACTLY ONE** copy of `eval_q5_tuple` in `q5k_row1` and `q5k_gu_row1`, and **EXACTLY ONE** copy of `eval_q8_tuple` in `q8_0_row1` and `q8_0_prep_row1`!
  - In `q8_0_prep_row1`, replace `#pragma unroll` on the 5-iter QA epilogue with `#pragma nounroll` re-reading L1D-hot `raw_proj` (5 KB < 16 KB L1D), and fold the dual `e4m3_enc` call into a 2-iter `#pragma nounroll` loop -> shrinks `q8_0_prep_row1` from `8684 B` to `< 3.8 KB`.
- **Pipeline / look-ahead analysis**:
  - Top of loop issues 3 loads (Q5_K) or 2 loads (Q8_0) for row `i+1` into `nxt`.
  - `eval(cur)` (~85 VALU + 4 DPP + LDS store) executes **100% overlapped** with `nxt` loads in flight (`s_waitcnt vmcnt(3)` / `vmcnt(2)` before `eval`, then `s_waitcnt vmcnt(0)` AFTER `eval` right before `cur = nxt`!).
  - Trade-off vs 2x unroll: `cur = nxt` adds 8 `v_mov_b32` (Q5_K) / 5 `v_mov_b32` (Q8_0) (~5 ns) and keeps 1 row in flight across the wait instead of 2, while cutting `.text` by **2x–3x** (`< 2.0 KB` per dense kernel!).
  - Also evaluate a **2x-compact** variant (clamped address, 0 epilogue copies, `< 2.8 KB`) if needed, comparing `v2`, `v3`, and `v3s` **COLD** (6+ other kernels across all 60 CUs between every two launches) AND **WARM** on Card 2!

## 3. Verification Plan
1. Run `iron-rule ram-prove` (baseline/forecast checked before code).
2. Verify all 4 symbols in `v3s` have `.text < 2800 B` (for `q5k_row1`, `q5k_gu_row1`, `q8_0_row1`) and `< 4000 B` (`q8_0_prep_row1`), `0` spills, `0` flat ops, `0` `v_mul_lo_u32`, `0` DPP hazards (`vj_strict_gate.py`, `vj_hsaco_gate`, `iron_rule_compiler_gate.py VERIFIED_1TO1`).
3. Run CPU ASan+UBSan exactness check (`test_iq_dense_row1`, including all odd/tail row counts) -> `relL2 < 1e-6`.
4. Run Card 2 **COLD** (6 other kernels across all 60 CUs between every two launches) AND **WARM** same-card A/B comparing `v2`, `v3`, and `v3s` on all 6 dense shapes + fused `qa_kv+prep`.
5. Record measured numbers below (refuting or confirming the I-cache hypothesis before committing).
