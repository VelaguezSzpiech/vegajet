---
name: llama-cpu-reference-no-repack
description: Building a CPU-only llama.cpp reference for big MoE GGUFs on this 62 GB host needs GGML_CPU_REPACK=OFF
metadata:
  type: reference
---
When llama.cpp is built CPU-only to produce ground-truth tokens for large MoE GGUFs (e.g. Ling-3.2-Air Q4_K_M, about 70 GB), configure with `-DGGML_CPU_REPACK=OFF`. Otherwise it repacks the experts (q4_K_8x8) into anonymous RAM and runs out of memory on this 62 GB machine. With repack off, the model is mmap'd and runs slowly but correctly.

Also: `cmake -B dir -D...` without `-S` failed here, so pass `-S` explicitly. The `llama-cli` target may not exist; use `llama-simple` instead.

Bailingmoe3 rope fact: when `rope.dimension_sections` is [8,12,12,0], llama.cpp uses MROPE, which for text equals split-half (NEOX) rope, not interleaved. Related: [[vegajet-offline-kernel-gating]].
