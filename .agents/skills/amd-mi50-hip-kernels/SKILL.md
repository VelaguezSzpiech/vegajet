---
name: amd-mi50-hip-kernels
description: Write, review or tune HIP kernels for MI50 (gfx906), check ISA and occupancy limits, or port CUDA code to ROCm without breaking the CUDA build.
---

# HIP kernels on MI50

Start with the ISA rules for gfx906. MI50 uses Wave64 and has no MFMA or BF16 ALU. Its limits take precedence over general GPU advice.

| What are you changing? | Read |
|---|---|
| Register use, LDS, instruction size, wait counters, packed dots or barriers | [MI50 ISA rules and offline gates](references/gfx906-mi50-isa.md) |
| How lanes, waves and workgroups share data | [GPU architecture](references/gpu-architecture-fundamentals.md) |
| Memory traffic, tiling, unrolling or occupancy in an existing kernel | [HIP optimization and validation](references/hip-kernel-optimization.md) |
| CUDA sources, libraries, CMake targets or PyTorch extensions | [CUDA to HIP porting guide](references/moat-cuda-to-rocm.md) |

Run the strict gate before any hardware test. `--audit` reports hazards but does not enforce the gate.

**Interconnect:** Obey invariants in [vegajet-mi50-runtime](../vegajet-mi50-runtime/SKILL.md) -> tune kernels here -> verify counters in [amd-rocprof-compute](../amd-rocprof-compute/SKILL.md) -> gate & benchmark via [vegajet-workflow-and-mri](../vegajet-workflow-and-mri/SKILL.md).
