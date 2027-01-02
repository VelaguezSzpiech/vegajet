# Proof: `attn-dense-row1-v4` — Compact 2-Load Q5_K (`<=48` VGPR, 20w/CU) + Fused `shared_gu+shared_down` & `oa+ob+P2P publish`

## 1. Bottleneck & Floors
- **Measured baseline (`4c165f6e`, `r31_row1_v3.log`, Card 2 MI50)**:
  - `qb`: `26.29 us` (HBM floor `12.22 us`, effective `443 GB/s` ex-launch)
  - `oa`: `20.49 us` (HBM floor `8.44 us`, effective `404 GB/s` ex-launch)
  - `ob`: `24.22 us` (HBM floor `10.55 us`, effective `419 GB/s` ex-launch) + `p2p_pub_m6` on R1/R2
  - `shared_gu`: `17.59 us` (HBM floor `5.44 us`, effective `310 GB/s` ex-launch)
  - `shared_down`: `12.99 us` (HBM floor `3.97 us`, effective `326 GB/s` ex-launch)
  - `qa_kv`: `19.13 us` (HBM floor `11.31 us`, effective `587 GB/s` ex-launch)
  - **6-shape total**: `120.70 us/layer` (HBM floor `55.84 us/layer`).
- **Root cause of Q5_K trailing Q8_0 (310–443 GB/s vs 587 GB/s)**:
  - In v3 `fetch_q5`, all 16 lanes issued `global_load_dwordx4` of the same 16B `Q5Header` (16× redundant L1D broadcast = 16 TCP return cycles/wave) and 4×4 lanes issued `global_load_dwordx2` of the same 8B `qh` (4× redundant = 8 TCP cycles/wave) plus `qs` `dwordx2` (8 TCP cycles/wave) = **32 TCP return cycles/wave for 704 B**, AND held `8` VGPRs per `Q5Tuple` (`16` VGPRs for `t0+t1`), pushing `q5k_row1` to `56 VGPR` (4 waves/SIMD = 16 waves/CU).
- **Launch & BAR0 write overhead**:
  - `shared_gu` -> `shared_down` (`ea[768]` = 3 KB) and `oa` -> `ob` -> `p2p_pub_m6` (`oa_buf[3072]` = 12 KB) currently run as 2 and 3 separate launches respectively, and `ob` writes 5,120 uncoalesced 4B floats over BAR0 on Ranks 1 & 2.

## 2. Mechanisms (Raw 176B Q5_K Layout, Zero Extra VRAM, Exact FP32 `relL2 < 1e-6`)
1. **Compact 2-Load Q5_K (`global_load_dword + global_load_dwordx2 + 6x ds_bpermute_b32`)**:
   - Lanes `t = 0..11` load the 48-byte header+qh (`bytes [0..47]`) via ONE `global_load_dword` (4 TCP cycles/wave, 1 VGPR `meta`), while all 16 lanes load `qs` (`bytes [48..175]`) via ONE `global_load_dwordx2` (8 TCP cycles/wave, 2 VGPRs `lo`).
   - Total = **2 VMEM loads/row** (`s_waitcnt vmcnt(2)`), **12 TCP return cycles/wave (`2.67×` reduction)**, and **`3` VGPRs per `Q5Tuple` (`-10` VGPRs across `t0+t1`)**.
   - Grouped `ds_bpermute_b32` (`bperm2_hi` + `s_waitcnt lgkmcnt(0)` before FMAs; `bperm3_sme` + `bperm1_halves` after FMAs) distributes `hi` and `Q5Header` across the 16-lane segment using 0 LDS storage.
   - Brings ALL Q5_K kernels to **`<= 48` VGPR (5 waves/SIMD = 20 waves/CU, 0 spills)**!
2. **Fused `shared_gu + shared_down` (`vj_ds41_iq1m_dense_q5k_gu_down_row1_f32`)**:
   - Single launch: `G = 120` WGs × `320` threads (`2 WGs/CU × 5 waves = 10 waves/CU <= 20 waves/CU`, 100% co-resident).
   - Phase 1 (`shared_gu`, 20 sub-warps = 100% active) writes `ea_f32[768]` (3 KB in L2) -> self-resetting co-resident generation barrier (`ws.csa_status + 8/12`, bounded 5s `s_memrealtime` timeout) -> Phase 2 (`shared_down`, 18 sub-warps = `6` rows × `3` blocks = 90% active, `ld_f32_glc` L2 hit on `ea[768]`) writes `y_out[5120]`.
   - On Rank 0, `hc_mix_m6` is launched with `barrier=false` right AFTER `shared_gu_down` (overlapping with routed experts instead of competing with `shared_gu_down`'s co-resident barrier).
3. **Fused `oa + ob + coalesced float4 BAR0 + last-WG P2P publish` (`vj_ds41_iq1m_dense_q5k_oa_ob_row1_f32`)**:
   - Single launch: `G` WGs (`120`, `180`, or `240` WGs = `2..4 WGs/CU × 4 waves = 8..16 waves/CU <= 20 waves/CU`, 100% co-resident!) × `256` threads (`4` waves).
   - Phase 1 (`oa`, `ng` in `{2,3}` groups × `1024×4096`, all 16 sub-warps = 100% active) writes `oa_buf[ng*1024]` (8–12 KB in L2) -> co-resident generation barrier (`ws.csa_status + 16/20`, bounded 5s timeout) -> Phase 2 (`ob`, `5120 × ng*1024`, `side = 2` for `ng=2` [100% active] / `side = 1` for `ng=3` [75% active], `ld_f32_glc` L2 hit on `oa_buf`, 4-row-aligned WG partitions) writes **coalesced 16-byte `float4` stores** to `y_out` (4× fewer BAR0 PCIe writes on R1/R2!) -> Phase 3: last arriving WG (`ws.csa_status + 24`) executes `s_waitcnt vmcnt(0) + __threadfence_system()` and writes `pub_flag_va = pub_epoch` (`ep_attn_done`), eliminating standalone `vj_ds41_iq1m_p2p_pub_m6` on R1/R2!

## 3. Expected Outcome & Refutation Criteria
- **Forecast**: 6-shape dense drops from `120.70 us/layer` to **`~102.0 us/layer`** (`-18.7 us/layer` single-card: `qb ~23.0`, `oa+ob ~36.5`, `sgu+sdn ~24.0`, `qk 19.1`), plus `-5 us/layer` from removing R1/R2 `p2p_pub_m6` (~`-0.95 ms/tok` over 40 layers).
- **Refuted if**: any `relL2 > 1e-6`, any arrival/pub counter fails to self-reset, strict/compiler gate fails, or same-card 6-shape total (with fused `sgu+sdn` and `oa+ob`) is not below `112 us/layer`.
