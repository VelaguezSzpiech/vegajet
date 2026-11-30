# Spec — AutoPack v1: automatic quant packaging for any card mix

**Target:** v0.1.4 (Dec 14) · **Owner:** core · **Status:** proposed

## Goal
`vegajet serve model.GGUF` on **any N=1..4 mix** of MI50-16 / MI50-32 / MI60 (later all gfx906 + gfx908) chooses the tensor formats, shard split and KV budget automatically, then caches the result so later loads take seconds.

## Non-goals (v1)
- New formats (VJQ3/VJQ2 → v0.3).
- Raising precision above the source GGUF. **Repacking can't add information the file doesn't contain.** An MXFP4 or Q4_K source caps quality, so to get Q8 you need a BF16/Q8 source.
- Pruning (that's AutoCut).

## Inputs
| Input | Source |
|---|---|
| Per-card VRAM, measured BW, CU count, ISA, `unique_id` | `hw_profile.json` (first-boot calibration, default ON) |
| Tensor map + source quant types | GGUF metadata |
| User priority | `--prefer speed|balanced|quality` (default `balanced`), `--ctx N`, `--batch B` |
| Per-tensor ROI | Roofline knapsack (existing design): bytes saved vs. VALU cost on this card |

## Algorithm
1. **Budget:** `usable = Σ(VRAM_r − reserve_r)`. Reserve = runtime + workspace (static interval-coloured arena) + `KV(ctx, batch, q8_0)`.
2. **Candidate formats per tensor**, limited to what the source allows: `{VJ_Q8_DP4A, VJ_Q4_DOT8, VJ_IQ_PACKED, VJ_Q4_A8, passthrough}`.
3. **0/1 knapsack** maximising Σ(quality_weight × bits) subject to `bytes ≤ usable`. Up-repack only tensors with positive ROI on this card's VALU:byte crossover (e.g. reject `IQ4_NL → Q8` on vocab heads).
4. **Shard plan:** row/col counts ∝ measured BW[r], snapped to 32-element quant blocks with largest-remainder rounding. This makes mixed MI50+MI60 rigs, and uneven cards like your 871/745/747 GB/s set, work at their combined roofline.
5. **Swizzle:** apply dual-plane (qs + dm) L2 XOR swizzle at pack time.
6. **Emit `.vjpack`.**

## `.vjpack` format
```
model.vjpack/
  manifest.json      # gguf_sha256, plan_hash, isa list, card unique_ids, vegajet version, per-tensor format
  shard.<r>.bin      # pre-swizzled, 2 MiB-aligned blob per rank, ready for DMA
  plan.txt           # human-readable plan (same text `vegajet plan` prints)
```
- Cache key = `sha256(gguf) + plan_hash + sorted(card unique_ids) + ISA`. Swapping a card invalidates only the affected ranks.
- Loading: `mmap` → 4 MiB chunked upload over SDMA. Target cold start ≤ 60 s for 122B on Gen3 x16.
- Optional `vegajet pack model.GGUF --for mi50-32:3` builds the pack offline and lets you share it. (Packs of AGPL'd *code* are fine; check the **model** licence before redistributing weights.)

## CLI
```
vegajet plan  model.GGUF            # print the plan, change nothing
vegajet pack  model.GGUF [--for …]  # build .vjpack
vegajet serve model.GGUF            # auto: use cache or plan+pack on first run
```

## Acceptance
- Ornith-122B on 3× MI50-32: ≥175 tok/s, 129/129 parity, plan identical to today's hand-tuned layout or better.
- 2× MI50-16: serves Qwen3-30B-A3B-class MoE fully VRAM-resident.
- Mixed 2× MI50-32 + 1× MI60: aggregate BW used ≥ 95% of Σ measured.
- Prediction error of `vegajet plan` vs measured tok/s ≤ ±10%.

## Week plan
| Day | Work |
|---|---|
| Mon–Tue | Budget + knapsack in C++ (port from `tools/vegajet_plan.py`), plan printer |
| Wed | BW-proportional shard snapping + tests on asymmetric profiles |
| Thu | `.vjpack` writer/reader + cache invalidation |
| Fri | Parity + perf qualification on 3× MI50; 2× MI50-16 config via `--mask` |
| Sat–Sun | Buffer / docs / tag v0.1.4 |
