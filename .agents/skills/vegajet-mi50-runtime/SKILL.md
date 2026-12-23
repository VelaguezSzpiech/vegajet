---
name: vegajet-mi50-runtime
description: Check VegaJet on three MI50s for TP=3 and BAR0 stalls, DS4.1 packing and cache errors, MTP or DSpark mismatches, and GGUF or AMDHSA dispatch bugs.
---

# VegaJet on three MI50s

If a rank times out, it may just be waiting for a peer. Record each rank’s last packet and first failed flag before changing anything.

| What are you checking? | Read |
|---|---|
| Cold loads, rank splits, AllReduce ordering, sticky aborts or safe shutdown | [BAR0 and TP=3](references/bar0-tp3.md) |
| Model invariants, FITQ packing across leases, Engram or prefix cache reuse | [DS4.1 lessons](references/ds41-and-lessons.md) |
| Draft acceptance, slot parity, replay, context bounds or lockstep AQL submission | [MTP and speculative decode](references/mtp-and-spec.md) |
| GGUF blocks, Safetensors scales, BF16, kernel arguments or epoch mirrors | [Quantization and dispatch ABI](references/gguf-kquant-abi.md) |

Only the coordinator may admit a cold load. Read the BAR0 checks before loading and follow the drain procedure on exit.

**Interconnect:** Pick levers in [llm-inference-optimization](../llm-inference-optimization/SKILL.md) -> enforce runtime laws here -> implement in [amd-mi50-hip-kernels](../amd-mi50-hip-kernels/SKILL.md) -> orchestrate via [vegajet-workflow-and-mri](../vegajet-workflow-and-mri/SKILL.md).
