---
name: gpu-architecture-fundamentals
description: "Core GPU architecture concepts for kernel optimization: memory hierarchy, execution mapping, block/grid heuristics, occupancy tradeoffs, and HIP/Triton/PyTorch tactics."
---

> Hardware override: target hardware here is MI50 (gfx906, Vega 20, Wave64, no MFMA/BF16 ALU). On conflict, follow the [MI50 ISA rules](gfx906-mi50-isa.md).

# GPU Architecture Fundamentals

## Purpose and Use
Use when planning or reviewing kernels for occupancy, memory bandwidth, latency hiding, grid/block shape, shared-memory use, or cross-framework optimization choices.
Recall the memory hierarchy: registers > shared memory/L1 > L2 > HBM. Treat HBM latency as hundreds of cycles, shared memory as tens of cycles, and registers as near-zero.
Treat spec-sheet bandwidth and FLOPs as orientation only; anchor decisions on measured device copy bandwidth, measured GEMM throughput, and clocks under load.

## Execution Mapping and Sizing
- Map thread/lane -> element or partial tile; warp/wavefront -> contiguous data segment; block/workgroup -> tile sharing memory; grid -> full problem coverage.
- Element-wise kernels: roughly 256-1024 threads/workgroup. Reductions: 256-512. Matmul tiles: commonly 128x128 or 256x128, tuned to register/LDS limits. Convolution tiles: 32x32 or 64x64.
- For row-wise GEMV with short K, consider packing multiple lanes per row rather than assigning a full wavefront per row; idle lanes waste bandwidth.

## Optimization Checklist
- Ensure coalesced, vectorized global accesses; avoid shared-memory bank conflicts with padding or swizzled layouts.
- Target useful occupancy (often >50%) while watching register pressure and shared-memory use; spills and occupancy cliffs can erase gains.
- Fuse operations when the fused kernel stays within register, LDS, and instruction-cache limits; do not fuse just to reduce launches.
- Overlap independent transfers with compute where the runtime exposes async copies; tune block/grid dimensions and unroll only with measured evidence.
- Check achieved bandwidth, compute utilization, and stall reasons before changing structure; change one thing and re-measure on the target hardware.

## Framework Tactics
- Memory: HIP uses explicit strides/shared memory; Triton uses `tl.arange`/block pointers and compiler tiling; PyTorch uses `.contiguous()` and graph/compile passes.
- Compute: HIP uses manual tiling/fusion and unroll; Triton uses `@triton.jit` and `tl.constexpr`; PyTorch uses `torch.compile`/fused attention libraries.
- Parallelism: HIP uses block/grid and occupancy APIs; Triton uses autotune and constexpr block sizes; PyTorch uses compiler launch configuration.

## Quick Checks
- If performance regresses, compare achieved occupancy and resource usage against the intended kernel class.
- If L2/HBM traffic is high, add reuse, tiling, or fusion; if shared-memory stalls dominate, check bank conflicts and padding.
- When hardware changes, re-derive bandwidth, latency, wave width, and register/LDS limits instead of reusing old heuristics.
