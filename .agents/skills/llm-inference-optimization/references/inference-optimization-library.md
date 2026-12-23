---
name: inference-optimization-library
description: Query Aleksey Smolenchuk's Inference Techniques library (inference-optimization.lxe.co/api/techniques, 890+ validated traces) before designing kernels, quant schemes, KV compression, MoE pruning, or KL healing.
---

# Inference Techniques Library (`inference-optimization.lxe.co`)

Continuously consult this curated corpus of 890+ validated LLM inference optimization traces before designing new quantization formats, MoE pruning/routing schemes, KV/indexer compression, speculative decoding passes, or KL-distillation gates.

## Quick Query Pattern (Coordinator or Online Research)
- Search by keyword (`MoE quantization`, `expert pruning`, `KL`, `MXFP4`, `DeepSeek`, `ROCm`, `speculative`):
  ```bash
  curl -s "https://inference-optimization.lxe.co/api/techniques?q=MoE+quantization" | jq '.[0:10] | map({slug, title})'
  ```
- Fetch full trace details (benchmarks, tradeoffs, cited sources, hardware caveats) by slug:
  ```bash
  curl -s "https://inference-optimization.lxe.co/api/techniques/<slug>" | jq '{title, summary, content}'
  ```

## High-Signal Rules Harvested for VegaJet / MI50
- **`teacher-mass-masked-kl-buckets`**: Report and train teacher-logit KL on high-confidence teacher positions (top-256 mass > 0.995: assistant/prose/long-context spans); mask chat-template system/user prompt tokens, whose high-entropy post-training-masked logits can dominate mean KLD and misrank quants.
- **`teacher-logit-kl-quality-gate`**: Cache sparse top-k teacher log-probs once on a fixed eval set, teacher-force every candidate through the real engine, and gate on `KL(teacher || model)`, top-1 agreement, and PPL.
- **`requant-from-published-lowbit-double-rounding`**: Never double-quantize an already-quantized checkpoint; always pack/refit from the original upstream FP8/FP4 shards.
- **Verification discipline**: Treat every external trace as a hypothesis — always verify against our own `gfx906` ISA gates (`<= 40 VGPR`, `0` spills) and live 3x MI50 silicon measurements before promoting.
