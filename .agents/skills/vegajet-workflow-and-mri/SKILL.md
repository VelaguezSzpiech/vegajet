---
name: vegajet-workflow-and-mri
description: Build and debug VegaJet, check HSACO and token parity, interpret zero-sync MRI, coordinate experiments, or verify an offline worker handoff.
---

# VegaJet builds, debugging and MRI

If you’re a delegated offline worker, read the worker contract first. Stay in your assigned checkout and leave GPU access, leases and recovery to the coordinator.

| What do you need to do? | Read |
|---|---|
| Check worker limits, CPU tests, retry rules and handoff files | [Offline worker contract](references/offline-gate.md) |
| Check a build or manifest, isolate a mismatch, or pair clean and instrumented runs | [Fast debug loop](references/fast-debug-loop.md) |
| Rank time lost to kernels, dispatch and host work, then assign experiments | [MRI swarm loop (coordinator only)](references/mri-swarm-loop.md) |
| Trace a failure, test one explanation and back a claim with fresh evidence | [Verification and debugging](references/verification-and-debugging.md) |
| Record a verified win, hard bug or dead end in the right guide | [Maintaining the skills](references/self-healing-skills.md) |

A repeatable output can still be wrong. Compare tokens with the reference before reporting a speedup.

**Interconnect:** Orchestrates [llm-inference-optimization](../llm-inference-optimization/SKILL.md), [vegajet-mi50-runtime](../vegajet-mi50-runtime/SKILL.md), [amd-mi50-hip-kernels](../amd-mi50-hip-kernels/SKILL.md), and [amd-rocprof-compute](../amd-rocprof-compute/SKILL.md) in one closed loop.
