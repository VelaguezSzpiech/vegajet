---
name: amd-rocprof-compute
description: Use rocprof-compute on Linux to find slow AMD GPU kernels, explain stalls with counters or PC sampling, and compare performance with measured roofline ceilings.
---

# Profiling AMD GPU kernels

Check that the installed release supports the GPU and the requested counters. Profiling replays the workload, so use a short run you can reproduce.

| Question | Read |
|---|---|
| Which kernel costs the most time, and where does it stall? | [Kernel bottlenecks](references/kernel-bottleneck.md) |
| How close is it to the compute or bandwidth limit at this precision? | [Roofline analysis](references/roofline.md) |

If the kernel falls well below both ceilings, check latency, occupancy and synchronization before calling it compute-bound.

**Interconnect:** Feeds bottleneck/roofline findings into [amd-mi50-hip-kernels](../amd-mi50-hip-kernels/SKILL.md) and [llm-inference-optimization](../llm-inference-optimization/SKILL.md), gated by [vegajet-workflow-and-mri](../vegajet-workflow-and-mri/SKILL.md).
