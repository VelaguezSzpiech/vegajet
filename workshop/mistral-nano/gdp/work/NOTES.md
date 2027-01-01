# gdp lane notes
## State 2026-12-22 (commit 65f5e17 on m5n/gdp): kernels done, GPU parity PASS on card 1
- Source: core/m5n_gdp_reference.hpp, ops/kernels/vj_m5n_gdp.hip(+_abi.hpp), tests/test_m5n_gdp_{reference,kernel_emu}.cpp,
  tools/m5n/vj_m5n_gdp_gpu_test.cpp. Signatures + timings: ../../INTERFACES.md (gdp section).
- Build: cmake --preset gpu-gfx906 -B work/build-gpu -DVEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12;
  targets hsaco_vj_m5n_gdp hsaco_vj_gemv_q8_fused. GPU: work/final.sh under gpuq (--cards 1).
- Recurrence read from mistral/Mistral5-NemoChonk-Preview @16916ca (work/ref) and llama.cpp PR diffs (engine/work/ref).
  GGUF header confirms dtypes (Q8_0 alpha/beta/q/k/v/gate/o, F32 conv/a/dt/norm).
## Measured dead ends
- Burst loads in vj_gemv_q8_fused (2 or 4 row groups): <= 10 % at M=1, VGPR over the stream limit. Not kept.
- Overlapping gate-logit loads in step: no gain.
- Step time is a serial chain of ~1.5-5 us phases in one WG per head (ablation: work/prof), no single hot spot.
## Next (not done)
1. Projection GEMV efficiency (about 500 GB/s now): tiled/persistent form, or AQL timing instead of HIP.
2. Split each head over 4 WGs (16 rows each, 8 state floats/thread) to shorten recur/store/load; needs the RMSNorm
   moved after a cross-WG step.
3. No Iron Rule `prove` receipt: the NemoChonk spec has no baseline yet. Only the repo hsaco gate was run.

## Round 2 (owner: raw 200+ tok/s). Ledger: math first, then gate, then card-1 measurement, keep/write off.
No `vj-math prove` for any of these: NemoChonk has no baseline in the sealed specs.
- G0 measured (gemv_bench): ONE workgroup of vj_gemv_q8_fused takes 20.0 us (28 rows). rows 6144 = 38.9 us,
  24576 = 121 us, so the marginal rate is about 900 GB/s and the loss is the per-WG prologue: activation
  quantization does cols/256 = 12 dependent float loads. Idea G1: float4 per thread, 3 loads in flight
  (3 round trips -> 1 per token), bit-identical q8 bytes and scales. Expected: -10..15 us per GEMV launch.
- G1 KEPT (9cb36c7) burst activation quant; G3 KEPT (43ec97e) 2 row groups/pass at M=1. proj 6144x3072: 39 -> 30.6 us.
  written off: unrolled column loads, 4 row groups (VGPR 64 > 48).
- G4/G6 KEPT (6eaafbf, 3679d73): overlapped gate loads, z/o_norm prefetch. step M=1 22.1 -> 18.1 us.
  written off: conv burst alone (-0.3 us), store placement.
- S1 KEPT: step4 (head split over 4 WGs) + hnorm wo GEMV. step 18.0 -> 11.0 us (M=4 61.7 -> 35.1), layer 54 us.
- next: recur4 for chunked path; faster proj GEMV; engine to bind step4 + vj_gemv_q8_fused_hnorm.
