# Proof: Fused DP4A IQ Routed-Expert Kernels (M=1, All 5 IQ Types, Both Layouts)

All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Workload & Byte Budget (DERIVED)
- Active routed-expert bytes per raw token across 40 layers × 6 experts: `1,794,908,160 B` (`598.30 MB/card` on TP3; **DERIVED** from `meta/iq1m_allocation.txt` with exact GGML block sizes: `IQ1_S=50`, `IQ1_M=56`, `IQ2_XXS=66`, `IQ2_XS=74`, `IQ2_S=82` B per 256 weights).
- Layer breakdown: 90 `IQ1_S`, 19 `IQ2_XXS`, 6 `IQ1_M`, 4 `IQ2_S`, 1 `IQ2_XS` routed expert tensors.
- Both TP3 layouts must execute in one unified dispatch without repacking:
  - Permanent resident VRAM experts: `3/3/3` (`inter = 768` per card).
  - Cold RAM-tier experts: alternating `4/2/3` (`1024/512/768`) and `3/2/4` (`768/512/1024`).

## 2. Arithmetic: Baseline vs Candidate
- **Baseline (unfused FP32 IQ decode, per-row)**:
  - `IQ1_S` carries `0.1953 B/weight`; at `~22` VALU instructions per 8 weights (`v_cvt_f32_i32 + v_fma_f32` + unpack), MI50 (60 CUs × 64 lanes × 1.725 GHz) caps FP32 decode around `~320 GB/s` practical (**ESTIMATE**).
  - Weight read time: `598.30 MB / 320 GB/s = 1,870 us` (**DERIVED**).
  - Unfused launches: `5/layer × 40 = 200` launches (`gate`, `up`, `swiglu`, `down`, `combine`) × `1.27 us` (**MEASURED**) = `254 us`, plus `12.8 MB` intermediate `eg/eu/ed` HBM traffic (`~25 us`).
  - Routed-expert baseline subtotal: `2,149 us`. Total raw token (with `26.7%` random miss PCIe + dense + BAR0 from `split_tp3_alt423`): `23,040 us` (**DERIVED**).

- **Candidate (fused DP4A Q8_32 GU+SwiGLU and Down+Combine, all 5 IQ types)**:
  - Every weight in all 5 IQ types is an exact `int8_t`:
    - `IQ1_S` / `IQ1_M`: `grid[j] ∈ {-1, 0, +1}`, `delta = ±0.125f` folded via exact precomputed `sum8` (`dot(grid, q) + delta * sum8`).
    - `IQ2_XXS` / `IQ2_XS` / `IQ2_S`: `±grid[j] ∈ {-43, -25, -8, +8, +25, +43}`.
  - Per-32-element activation quantization (`Q8_32`, quantized ONCE per step in scratch, per `MEASURED_LESSONS.md`) enables `v_dot4_i32_i8` (2 instructions per 8 weights), raising the VALU ceiling above `1,500 GB/s` so kernels become HBM2-bound.
  - LDS budget fits `<= 10,240 B < 10,922 B` for all 5 types (`IQ1_S/IQ1_M`: `4 KiB iq1s_grid_u16 + 1 KiB u8_to_i8x4 + 5 KiB x_q = 10,240 B`; `IQ2_XXS`: `7,168 B`; `IQ2_XS`: `9,216 B`; `IQ2_S` Down: `9,216 B`), and VGPRs `<= 40` -> **6 WGs/CU × 4 waves = 24 waves/CU (6 waves/SIMD)**.
  - Weight read time at `720 GB/s` (0.85 × 840 GB/s HBM2, **ESTIMATE**, conservative vs 0.965 measured on 2-bit): `598.30 MB / 720 GB/s = 831 us` (**DERIVED**).
  - Launches: `3/layer × 40 = 120` launches (`act_quant`, `gu_swiglu`, `down_combine`) = `152 us` (`-80 launches = -102 us`), zero `eg/eu/ed` intermediate buffers (`-25 us`).
  - Routed-expert candidate subtotal: `983 us` (**saves `1,166 us` = `-1.17 ms/tok`**).
  - Full raw token forecast at 26.7% random miss: `23,040 - 1,166 = 21,874 us` (**DERIVED**).

## 3. Refutation Criteria
Refuted if any `.hsaco` fails `vj_strict_gate.py` or `iron_rule_compiler_gate.py`, weight decode differs from ggml by >0 bits, Q8_32 DP4A FFN cosine vs FP32 ggml oracle is `< 0.999`, or MI50-measured routed-expert bandwidth is `< 550 GB/s`.
