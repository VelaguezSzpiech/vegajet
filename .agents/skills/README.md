# VegaJet agent skills

Open a parent guide for the routing table, or go straight to a reference. Offline workers should read [the worker contract](vegajet-workflow-and-mri/references/offline-gate.md), then start with the offline testing guide. The [workshop snapshot](https://github.com/VelaguezSzpiech/vegajet-workshop) is historical evidence, not the supported tool interface.

| Parent guide | References |
|---|---|
| [vegajet-iron-rule](vegajet-iron-rule/SKILL.md) | [Iron Rule offline tooling](../../tools/iron_rule/README.md) — reject impossible proposals before implementation; passing the math gate is not proof of speedup. |
| [vegajet-offline-testing](vegajet-offline-testing/SKILL.md) | No MI50? Start here: [guide](../../docs/OFFLINE_TESTING.md) · [simulator](../../tools/irongate/README.md) |
| [vegajet-mi50-runtime](vegajet-mi50-runtime/SKILL.md) | [BAR0 and TP=3](vegajet-mi50-runtime/references/bar0-tp3.md) · [DS4.1 lessons](vegajet-mi50-runtime/references/ds41-and-lessons.md) · [MTP and speculative decode](vegajet-mi50-runtime/references/mtp-and-spec.md) · [GGUF and kernel ABI](vegajet-mi50-runtime/references/gguf-kquant-abi.md) |
| [vegajet-workflow-and-mri](vegajet-workflow-and-mri/SKILL.md) | [Worker contract](vegajet-workflow-and-mri/references/offline-gate.md) · [Fast debug loop](vegajet-workflow-and-mri/references/fast-debug-loop.md) · [MRI swarm loop](vegajet-workflow-and-mri/references/mri-swarm-loop.md) · [Verification and debugging](vegajet-workflow-and-mri/references/verification-and-debugging.md) · [Skill maintenance](vegajet-workflow-and-mri/references/self-healing-skills.md) |
| [amd-mi50-hip-kernels](amd-mi50-hip-kernels/SKILL.md) | [gfx906 ISA](amd-mi50-hip-kernels/references/gfx906-mi50-isa.md) · [GPU architecture](amd-mi50-hip-kernels/references/gpu-architecture-fundamentals.md) · [HIP tuning](amd-mi50-hip-kernels/references/hip-kernel-optimization.md) · [CUDA to HIP](amd-mi50-hip-kernels/references/moat-cuda-to-rocm.md) |
| [amd-rocprof-compute](amd-rocprof-compute/SKILL.md) | [Kernel bottlenecks](amd-rocprof-compute/references/kernel-bottleneck.md) · [Roofline](amd-rocprof-compute/references/roofline.md) |
| [llm-inference-optimization](llm-inference-optimization/SKILL.md) | [Inference experiments](llm-inference-optimization/references/inference-optimisation.md) · [Techniques library](llm-inference-optimization/references/inference-optimization-library.md) |

`$VJ_REPO` is the checkout root. `$VJ_WORK_ROOT` holds persistent, isolated builds and worktrees.

## How the Skills Interconnect

```text
llm-inference-optimization (pick quant / spec / serving lever)
            |
            v
vegajet-offline-testing (KB and published measurements)
            |
            v
vegajet-iron-rule (offline feasibility; then measure)
            |
            v
vegajet-mi50-runtime (BAR0/TP=3, DS4.1/FITQ, MTP, ABI laws)
            |
            v
amd-mi50-hip-kernels  <--->  amd-rocprof-compute (roofline & counters)
            \                       /
             v                     v
      vegajet-workflow-and-mri (MRI, swarm, offline gates, self-healing)
```
