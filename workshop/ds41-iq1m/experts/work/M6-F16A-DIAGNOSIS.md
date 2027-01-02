# UPDATE 36 Diagnosis: Opt-In Single-FP16 Activation (`b430fe45`) Failure & Resolution

## 1. Exact Reproduction of `main/work/t62/xf.log` (`7.145e-4 > 5e-4`)
In `main/work/t62/xf.log`, `b430fe45` (`iq-m6-f16a-v2`) failed verification on `IQ1_S add=0` with:
- **MEASURED (MI50 card, `t62/xf.log`)**: `iq1s add=0 y_rel_vs_f32 = 7.145e-04 FAIL` (limit `5.0e-4`).

Reproducing the exact `iq_m6_probe` synthetic test (`H=5120, n_tok=6, n_tasks=7, Rng{1214}`, `clamp=7.0`, `add=0`) on CPU (`experts/work/build/check_f16a_err.cpp`) isolates the exact rounding modes:

| Type | GPU `b430fe45` (`RTZ_x + RTN_ea`) | L2-optimal IEEE-754 (`RTN_x + RTN_ea`) | `x_rtn` only (`ea` FP32) | `ea_rtn` only (`x` FP32) |
|---|---:|---:|---:|---:|
| **IQ1_S** | **`7.145e-04`** (exact 4-digit match!) | `3.266e-04` (PASS) | `2.618e-04` | `2.041e-04` |
| **IQ1_M** | `7.158e-04` | `3.371e-04` (PASS) | `2.641e-04` | `2.018e-04` |
| **IQ2_XXS** | `5.694e-04` | **`5.206e-04` (FAIL)** | `4.480e-04` | `2.621e-04` |
| **IQ2_XS** | `5.837e-04` | **`5.218e-04` (FAIL)** | `4.511e-04` | `2.616e-04` |
| **IQ2_S** | `5.607e-04` | **`5.119e-04` (FAIL)** | `4.362e-04` | `2.639e-04` |

## 2. Two Mathematical Root Causes
1. **`v_cvt_pkrtz_f16_f32` RTZ Shrinkage Bias (explains `7.145e-4` on IQ1_S)**:
   - `vj_ds41_iq1m_cvt_f32_f16_m6` used `v_cvt_pkrtz_f16_f32` (round-toward-zero) on GPU while the CPU host shim used `static_cast<_Float16>` (round-to-nearest-even).
   - RTZ introduces a systematic `-0.5 ULP` (`~-2.44e-4`) magnitude shrinkage bias on every element of `x`, which compounds `~3x` through `swiglu(g, u) = g * sigmoid(g) * u` (`~2x` on `g` + `1x` on `u`) to `7.145e-4` (2.19x larger than RTN's `3.266e-4`).
2. **Intrinsic 10-bit FP16 Mantissa Lower Bound under `clamp=7.0` (fails IQ2_XXS/XS/S even with RTN)**:
   - Even with L2-optimal IEEE-754 round-to-nearest-even (`x_rtn_rel = 1.844e-4`, `g_rel = 1.834e-4`, `u_rel = 1.804e-4`), on `iq2xxs/xs/s` the larger synthetic weight magnitudes (`max|g| ~ 89`) saturate `clamp=7.0`, shrinking `||swiglu||_2` and amplifying unclamped-region error from `2.51e-4` (`clamp=0`) to `4.74e-4` (`clamp=7.0`). Combined with `ea_f16` (`2.62e-4`), `sqrt(4.5^2 + 2.6^2) = 5.12e-4..5.22e-4 > 5.0e-4`.
   - No unscaled single-FP16 rounding mode can beat IEEE-754 RTN in L2 norm.

## 3. Resolution (UPDATE 36): Drop Single-FP16 `f16a`; Use FP16x2 Residual Split Inside Exact FP32 (`iq-m6-f32v5`)
- Single-FP16 `f16a` (`b430fe45` / `iq-m6-f16a-v2`) is **withdrawn** as an opt-in variant.
- Instead, splitting each cooperatively-loaded LDS activation block in place into two exact FP16 halves — `x_hi = f16_rtz(x)` and `x_lo_s = f16_rtz((x - x_hi) * 1024.0f)` (exact same 1024 B/block LDS footprint, 2-way conflict-free `ds_read_b128`) — unlocks full-rate gfx906 `v_dot2_f32_f16` (128 FLOPs/CU/cycle, 0 `v_cvt_f32_f16` weight unpacks, 5-VGPR `Decoded8F16` weights) **inside the exact FP32 ABI**:
  - **MEASURED on CPU (32-lane GPU dot, IQ1_S)**: `RTZ+RTZ*1024` gives `gu_rel = 2.19e-7`, `down_rel = 2.83e-7` (identical with or without FP16 subnormal FTZ), **1,800x below `5e-4`** and well below the `1e-6` exact-FP32 ggml test bound.
  - Zero pre-convert kernel, zero extra VRAM buffers, zero ABI changes, 100% compatible with `IFACE-6ROW` and `q1_0_m6.inc`.
