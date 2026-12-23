---
name: llm-inference-optimization
description: Estimate LLM serving ceilings, compare decode, prefill and time to first token, or research kernels, quantization, KV compression, MoE pruning and KL recovery.
---

# Measuring and improving LLM inference

Pick the metric and the quality constraint first. A faster decode run says little about prefill, and a lossy result needs its own label.

| What do you need? | Read |
|---|---|
| A baseline, a realistic ceiling, controlled experiments and a reporting checklist | [Inference optimization loop](references/inference-optimisation.md) |
| Published techniques, hardware caveats and teacher-logit quality checks | [Inference Techniques library](references/inference-optimization-library.md) |

Consult the library before designing a new technique. Use the local notes when offline; only run online queries when authorized. Verify promising ideas on the target hardware before adopting them.

**Interconnect:** Select algorithmic/quant/spec levers here -> check hardware limits in [vegajet-mi50-runtime](../vegajet-mi50-runtime/SKILL.md) & [amd-mi50-hip-kernels](../amd-mi50-hip-kernels/SKILL.md) -> measure via [amd-rocprof-compute](../amd-rocprof-compute/SKILL.md) & [vegajet-workflow-and-mri](../vegajet-workflow-and-mri/SKILL.md).
