---
name: rocprof-compute-kernel-bottleneck
description: Profile an AMD GPU application with rocprof-compute to find which kernel is slow and why, using counters, PC sampling, memory/compute/occupancy/wavefront metrics, and run comparison. Not for CUDA tools, Windows, or kernel-source writing.
---

> Hardware override: target hardware here is MI50 (gfx906, Vega 20, no MFMA/BF16 ALU). On conflict, follow the [MI50 ISA rules](../../amd-mi50-hip-kernels/references/gfx906-mi50-isa.md).

# Find an AMD GPU Kernel Bottleneck

Start here for "profile this" or "why is this kernel slow." Run `rocprof-compute profile --help` and `rocprof-compute analyze --help` before choosing flags; options vary by release.

## Data Sources
- Perfmon counters answer how the architecture behaves: bandwidth, cache, occupancy, pipeline utilization. Use counters first because they cover the whole kernel cheaply.
- PC sampling answers where source/instructions stall. Use it when the question is about source lines, hot instructions, or stall reasons, or to trace an architectural limit back to code.
- Once the limit is clear, focus on [roofline analysis](roofline.md), memory, Speed-of-Light or PC sampling. See the [sample workloads](kernel-bottleneck/evals/samples/).

## Before Profiling
- Verify `command -v rocprof-compute` and `rocprof-compute analyze --debug-verify-deps` (on ROCm 10.2 use `--verify-deps`). If missing, check `rocminfo` and `amd-smi list`; point the user to ROCm Core SDK installation rather than installing only this tool.
- Match the GPU gfx ID (`rocminfo | grep -E 'Name:\s+gfx'`) against compatible accelerators. Add `--experimental` if marked experimental; stop if unsupported.
- On affected gfx115x/gfx120x GPUs, counters can read zero when perf-level is `AUTO`. Check `amd-smi metric --perf-level`; ask the user to set `STABLE_STD` per GPU before profiling and restore `AUTO` afterward.
- Activate the compatible rocprof-compute environment and confirm with `--debug-verify-deps`.
- Ask once for the launch command, a short workload `--name`, and which kernels matter. Profiling replays the app once per counter pass, so the workload must be repeatable and short; ask for reduced iterations rather than inventing a timeout.

## Collect and Narrow
- Check specs with `rocprof-compute --specs`; if a feature is unsupported, report it rather than working around it.
- Start with Speed-of-Light for relevant kernels: `rocprof-compute profile --name <workload> --speed-of-light -k <kernel> -- <app> <args>` (on ROCm <=10.2 use `-b sol`). Drop `-k` only when the user has not named kernels.
- Once Speed-of-Light points at a limit, profile only the blocks that test it (for example `wavefront`, `spi`, `cu_pipe`). Avoid full replays for unrelated blocks.
- Output goes to `./workloads/<name>/<gpu_model>/` (or rank subdirectories under MPI). Prefer a fresh directory; use `--overwrite` for a non-empty one. Select the application GPU with `HIP_VISIBLE_DEVICES` (under Slurm derive from `ROCR_VISIBLE_DEVICES`, not `SLURM_STEP_GPUS`).

## Analyze and Compare
- Find the hot kernel first, then narrow to a reason: HBM/L2 traffic, compute utilization, LDS/scratch/register occupancy, wavefront limits, scheduler stalls, or launch limits.
- Read PC sampling when counters show a stall but not the source line. Check resource limits (VGPRs, SGPR spills, LDS allocation, scratch traffic) and instruction mix.
- Normalize units and compare runs only on the same GPU, partition mode, clocks, and workload. Validate replay-sensitive results against a non-replayed run where possible.
- Save the report and state the bottleneck class, supporting counters, and the next experiment. If data is missing, identify the missing block or environment issue instead of guessing.
