---
name: hip-kernel-optimization
description: "Practical HIP kernel optimization workflow: profiling, memory coalescing, LDS tiling, wavefront primitives, occupancy, unrolling, async copies, compiler checks, and validation."
---

> Hardware override: target hardware here is MI50 (gfx906, Vega 20, Wave64, no MFMA/BF16 ALU). Follow the [MI50 ISA rules](gfx906-mi50-isa.md) for register, LDS, L1I, and gate limits.

# HIP Kernel Optimization

## Workflow
1. Establish a correctness baseline and a timing baseline on real shapes; record the exact command, clocks, and binary hash.
2. Profile with `rocprof`/`rocprofv3` or rocprof-compute counters/PC sampling. Identify whether the kernel is memory-bound, compute-bound, latency-bound, occupancy-limited, or launch-bound.
3. Make one structural change, compile, pass the offline ISA gate, and re-measure same-card with a flanking baseline. Keep only verified wins.
4. Validate numerical and token parity against the reference, then re-measure the full model path; a microbench win can regress end-to-end.

## Priority Order
- Remove unnecessary memory traffic first: fuse producers/consumers, keep intermediates in registers/LDS, and avoid redundant reads or materialization.
- Make global accesses coalesced and vectorized; align vector loads and handle boundaries in a separate slow path.
- Tile compute in shared memory/LDS to reuse data and hide latency. Pad or swizzle tiles to avoid bank conflicts; size tiles to fit occupancy and L1I limits.
- Tune occupancy: inspect VGPRs, SGPR spills, private scratch, and per-workgroup LDS. Prefer fewer registers or smaller LDS when it crosses a discrete occupancy cliff.
- Use warp/wavefront primitives (shuffles, DPP, reductions) for intra-wave communication; reserve LDS round-trips for cross-wave exchange.
- Unroll selectively with `#pragma unroll` or small explicit factors; over-unrolling raises register pressure and instruction-cache pressure. Measure before keeping it.
- Overlap copies and compute only when the runtime/device supports async operations without extra contention. Use double-buffering where lifetimes are clear.
- On AMD, check generated ISA rather than guessing: untracked inline asm can break waitcnt tracking. Prefer LLVM/HIP builtins.

## AMD and gfx906 Notes
- MI50 is Wave64 and has no MFMA or BF16 ALU; use FP32/FP16/INT8 vector instructions appropriate to the format. MFMA guidance applies to CDNA GPUs, not gfx906.
- For quantized integer paths, use packed dot instructions (`v_dot4`, `v_dot8`, DP4A) and XOR/bit-plane tricks where validated; avoid lookup tables that increase traffic or registers.
- Prefer specialized kernels per mixer/format family over one large universal kernel when `.text` approaches 24 KiB or registers cross the 48-VGPR cliff.
- Inspect kernel metadata and disassembly: VGPR/SGPR counts, scratch/private segments, LDS bytes, `.text` size, `s_bfe_i64`, flat ops, and waitcnt patterns.
- Check compiler flags and toolchain version; a newer toolchain can remove spills that an older one leaves in place.

## Validation Checklist
- Numerical parity against CPU/reference with a deliberate negative control where relevant; check edge cases (zero/NaN/tails/partial groups).
- Determinism across repeated runs and token parity against the reference model, not only identical outputs run-to-run.
- Offline gate pass, zero spills, limits respected, and SHA-256 of the loaded binary matches the built artifact.
- Real-shape performance with same-card A/B, warm iterations, stable clocks, and runtime counters; report median and variance, not a single best run.
