---
name: rocprof-compute-roofline
description: Collect and read rocprof-compute roofline data to place an AMD GPU kernel against measured peak compute and bandwidth ceilings. Use for compute-vs-memory-bound questions, arithmetic intensity, FLOPs per byte, or remaining headroom. Not for CUDA, Windows, or per-instruction analysis.
---

> Hardware override: target hardware here is MI50 (gfx906, Vega 20, no MFMA/BF16 ALU). On conflict, follow the [MI50 ISA rules](../../amd-mi50-hip-kernels/references/gfx906-mi50-isa.md).

# Roofline Analysis

A roofline places arithmetic intensity against measured peak compute and peak bandwidth to answer which ceiling limits a kernel. Run `rocprof-compute profile --help` and `rocprof-compute analyze --help` before choosing flags; read the analyze table rather than only the HTML chart. See the [sample workloads](roofline/evals/samples/).

## Before You Start
- Check `command -v rocprof-compute` and dependency verification (`--debug-verify-deps`; `--verify-deps` on ROCm 10.2). If absent, check `rocminfo`/`amd-smi list` and point to ROCm Core SDK installation.
- Match the GPU gfx ID (`rocminfo | grep -E 'Name:\s+gfx'`) against compatible accelerators; add `--experimental` when required or stop if unsupported.
- On affected gfx115x/gfx120x GPUs, counters can read zero while perf-level is `AUTO`. Check `amd-smi metric --perf-level`; ask the user to set `STABLE_STD` per GPU before profiling and restore `AUTO` afterward.
- Use the matching rocprof-compute environment and confirm dependencies. If the app is Python, record its Python path before activating the environment.

## Collect
- Collect only the roofline block: `rocprof-compute profile --name <workload> --roofline -- <app> <args>` (on ROCm <=10.2 use `-b roof`).
- Avoid a full profile: it replays once per counter pass and runs the roofline benchmarks. A profile collected without block 4 has no roofline data.
- `--roofline-bench-only` runs only microbenchmarks, without the app; `--roofline` alone collects only roofline data.
- `--roofline-device` picks the GPU for microbenchmarks, not the app. Select the app GPU with `HIP_VISIBLE_DEVICES`.
- MI100 (gfx908) does not support roofline microbenchmarks; a missing roofline there is not a run error. Use Speed-of-Light and memory analysis instead and do not ask for a re-profile to obtain roofline.
- Confirm support for new architectures against the compatible-accelerators documentation.

## Read the Result
- Use the roofline table to compare achieved FLOPs and bytes moved against the ceilings at the correct precision and memory level. Do not compare FP16 achieved throughput against an FP32 ceiling.
- Anchor ceilings to measured peaks on this machine (or printed roofline numbers), not spec sheets. Compare kernel time to the larger of the compute-time and memory-time bounds.
- If the kernel is close to the bandwidth ceiling at low arithmetic intensity, treat it as memory-bound: reduce traffic, improve reuse, tiling, or locality.
- If it is close to the compute ceiling at high arithmetic intensity, treat it as compute-bound: improve instruction mix, occupancy, or math path.
- If it is well below both ceilings, it is neither simply compute- nor memory-bound: look for latency, occupancy, LDS/scratch, launch, synchronization, or serialization limits. Do not label it compute-bound just because intensity is high.
- Report the ceiling used, achieved percentage, and the practical next experiment. When roofline data is missing or the architecture is unsupported, fall back to Speed-of-Light/memory counters and state the limitation.
