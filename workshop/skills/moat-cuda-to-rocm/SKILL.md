---
name: moat-cuda-to-rocm
description: "Port CUDA projects to ROCm/HIP and keep the port mergeable: strategy choice, naming/version rules, wavefront portability, build/link traps, validation bar, and reference index."
---

# CUDA to ROCm/HIP

## Naming and Version Rules
- Say "ROCm" for the target platform and "HIP" for the AMD runtime/language; a CUDA-to-HIP port is not a "ROCm port" in prose.
- ROCm product version numbers do not imply a fixed feature set across releases. Gate code on feature tests or `HIP_VERSION_*`, not on the ROCm marketing number.
- Check the installed compiler/runtime targets and wavefront size before choosing intrinsics.

## Choose a Strategy
- Strategy A (preferred for most projects): pure CMake, one `cuda_to_hip.h` compatibility header, `enable_language(HIP)`, and per-source `LANGUAGE HIP` properties so CUDA-spelled sources stay understandable. Details: `references/strategy-a-cmake.md`.
- Strategy B: PyTorch/HIP extension or hipify-style translation when the project is already Python/torch based. Details: `references/strategy-b-torch.md`.
- Assess existing support first (`references/assess-existing-support.md`). Prefer incremental ports and keep the CUDA path buildable.

## Porting and Review Checklist
- Before porting, inventory CUDA runtime/driver calls, libraries, inline ASM, warp-size assumptions (32 vs 64), cooperative groups, textures, streams/events, and build dependencies. Check `references/libraries.md` and `references/no-hip-equivalent.md` early for gaps.
- Shared code must be correct for both wave32 and wave64: guard lane masks, shuffles, reductions, `__ballot`, `__activemask`, and any hardcoded 32. Keep arch-specific fixes behind feature/arch guards.
- Memory and streams: do not assume HIP zeroes allocations or that async copies synchronize implicitly. Check stream ordering, host callbacks, pinned/host-coherent memory, and peer-access semantics. See `references/faults-memory-streams.md`.
- Numerics and textures: match NaN/min/max semantics, precision, rounding, coordinate/filtering behavior, and texture copy-vs-alias expectations. See `references/faults-numerics.md` and `references/faults-textures-interop.md`.
- Build/link: keep the CUDA build a pure passthrough; guard headers/macros, compiler flags, runtime selection, and exported symbols. Windows and clang-cl cases live in `references/windows.md` and `references/build-cmake-link.md`.

## Validation and Mergeability
- Compile both backends; the CUDA build must still build unchanged. For shared fixes, test both wavefront sizes and both vendor paths where possible.
- Run GPU tests on HIP with CUDA-equivalent tolerances and assertion counts; compile-only tests are a lower bound, not proof. See `references/validation.md`.
- Keep the port upstream-friendly: sync with upstream by merge, not rebase of a published branch; add small, documented compatibility patches; avoid dangling "same as project X" references. See `references/upstream-sync.md`.
- Write up the strategy, known limitations, validation commands, and any library workarounds.
- Reference index: `references/build-headers-macros.md`, `references/build-cmake-link.md`, `references/diagnosis.md`, `references/faults-wavefront.md`, `references/platform-limits.md`, `references/naming.md`, `references/linux-host-setup.md`.
