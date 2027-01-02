---
name: torchspec-vegajet
description: Universal offline capture-and-replay speculative draft fine-tuning (TorchSpec v2 fork) for VegaJet engines (DS4.1 DSpark, Hy4.1 DFly2.1, Qwen4 DFlash2/MTP) on MI50 ROCm 6.3 or cloud burst. Use for draft QAT training, repacking, or English A/B draft gates.
---

# TorchSpec-VegaJet (`vj spec` / `torchspec-vj`)

For HY4.1 Flash, keep the stock target frozen and use disjoint English training evidence. See [Pi setup and measured results](../vegajet/references/hy41.md).

Improves speculative acceptance length on **English** workloads (coding, tool traces, long reasoning, prose) with **zero target-quality loss** by training tiny draft models offline on hidden states/logits captured from actual quantized/overlay VegaJet weights.

## Workflow
```bash
vj spec fleet                                  # registered engines & TorchSpec v2 presets
vj spec preflight --engine ENGINE --data DIR   # mandatory CPU-only check before any GPU lease
vj spec capture --engine ENGINE --npz|--vjhs ... --out DIR
vj spec train --engine ENGINE --data DIR --out OUT --gpuq
vj spec repack --format FMT --src CKPT --dst OUT --verify
vj spec eval --mode offline --algorithm ALGO --base BASE --cand CAND --data DIR
vj spec loop --engine ENGINE --data DIR --out OUT
```

## Non-Negotiable Rules
- **CPU preflight first**; never reserve a card for an unvalidated config.
- **English-only** datasets and paired `base -> cand -> base` A/B gates (`0` target token diffs required to promote).
- **MoE Expert LR**: use `10×` (never `≥20×`, which diverged even with frozen router).
- **Single-card MI50 (`gpuq --cards any`)**: target backbone never loads; peak VRAM `< 24 GiB`. ROCm auto-uses exact chunked SDPA + MoE fallback. Optional cloud burst: `vj spec bundle --export`.
- **Storage & isolation**: datasets in `/srv/dev-bulk/datasets/torchspec/`, outputs in `/srv/dev-bulk/builds/torchspec-vegajet/`. Never mutate `nano` workspaces (`read_only_workspace: true`). Live models are never overwritten automatically.

## Reference
Presets, exact binary repack contracts, and full CLI examples: [references/cli-and-presets.md](references/cli-and-presets.md).
