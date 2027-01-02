# 6-Row Routed Experts Roofline on IQ1_S (`PLAN-200.md` Phase 2)

All numbers below are DERIVED from `meta/iq1s_allocation.txt`, `main/work/t26/long26/all.trace` (held-out `test-code` 4016..5215 and `test-prose` 5216..6415), and `gate/math_engine/specs/hw/3x_mi50_gfx906.json` (60 CU, 1.725 GHz, 862 GB/s HBM).

## 1. IQ1_S Layer Mix and Real 6-Row Sharing
- **Gate / Up (40 layers)**: `Q1_0` = 24, `IQ1_S` = 14, `IQ2_XS` = 2 (`gate == up` in all 40 layers).
- **Down (40 layers)**: `IQ1_S` = 26, `Q1_0` = 4, `IQ2_XS` = 4, `IQ1_M` = 4, `IQ2_XXS` = 2.
- **Held-out 6-row sharing** (200 steps × 40 layers = 8,000 layer-steps per domain, 36 routed picks/layer):
  - `test-code`: mean **21.77** unique experts/layer (p50=22, p90=28); multiplicity `m=1..6`: 65.1 / 18.9 / 7.7 / 3.9 / 2.4 / 2.0 %.
  - `test-prose`: mean **21.86** unique experts/layer (p50=22, p90=28); multiplicity `m=1..6`: 66.8 / 17.5 / 7.2 / 3.7 / 2.4 / 2.4 %.

## 2. Read Floor vs Peak VALU Floor (40-Layer Mean per Layer, `u = 21.8`, `s = 36`, `inter = 768`)

| Path | GU read (us) | Down read (us) | Total read (us) | GU peak VALU (us) | Down peak VALU (us) | Total peak VALU (us) | Target (`reads + 40`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact FP32 (`v_fma_mix_f32` / Q1_0 xor+add) | 33.3 | 20.4 | **53.6** | 92.8 | 48.4 | **141.2** | **93.6** |
| Exact FP32 (even if Q1_0 uses 9 VALU/8w) | 33.3 | 20.4 | **53.6** | 73.1 | 45.0 | **118.1** | **93.6** |
| FP16-act `v_dot2_f32_f16` (pre-converted `x`/`ea`) | 33.3 | 20.4 | **53.6** | 49.0 | 35.8 | **84.9** | **93.6** |

## 3. Structural Implication
1. **Exact FP32 (`iq-m6-opt`, commit `664aedfa`)** is our required exact baseline (relL2 `<= 1.38e-7` vs ggml, bit-exact at `M=1`), eliminating ~40% of unique weight reads/decodes, 10/12 kernel launches per layer, `ed_f32` round-trip, and 11 VALU/slot/block in Down.
2. **Hard FP32 VALU floor**: On gfx906, `v_fma_mix_f32` executes 1 weight/lane/issue (64 FLOPs/CU/cycle). Across 36 routed slots/layer, even at 100% peak VALU with zero memory/DS stalls, exact FP32 has a **118–141 us/layer** floor — above the **93.6 us/layer** (`reads + 40 us`) target.
3. **Next structural lever once `iq_m6_probe` measures `iq-m6-opt` on card**:
   - **Pre-converted FP16 activations (`x_f16`, `ea_f16`) + gfx906 `v_dot2_f32_f16`** (128 FLOPs/CU/cycle, FP32 accumulation, half `x`/`ea` load bandwidth and 4 VGPRs for `x` instead of 8 -> enables fused GU+Up for `m_rows > 1` AND 16-row paired Down in `<= 40 VGPRs`!).
   - Inline FP32->FP16 conversion (`4 v_cvt_pkrtz + 4 v_dot2 = 8 VALU`) saves zero VALU unless amortized across multiple output rows or done once per token (`6 * 5120` floats -> 60 KiB FP16).
   - Must stay strictly **opt-in** until IQ1_S 6,396-token quality (KLD / top-1 / G4) is measured against exact FP32 (expected relL2 `~1.4e-4` vs `1e-2` for Q8).
