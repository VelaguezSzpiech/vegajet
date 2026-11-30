# Spec — AutoCut: automatic expert pruning + RAM offload

**Preview:** v0.1.5 (Jan 4, Ornith + Qwen3-MoE family) · **General:** v0.2.0 (Feb 1) · **v2 runtime residency:** v0.3.0

## Your requirement, made testable
> Automatically and dynamically, for any MoE model and any card setup, decide how many experts to cut and what to put in RAM. Keep **≥ 90% of the speed** and **≥ 98% of the model's intelligence**.

| Term | Definition |
|---|---|
| **Speed ≥ 90%** | Predicted and measured decode tok/s ≥ 0.90 × tok/s of the same model at the smallest quant that meets the quality floor, *as if fully VRAM-resident* on this rig |
| **Intelligence ≥ 98%** | `vj-eval` score ≥ 0.98 × the unpruned BF16/Q8 reference on the fixed suite **and** mean KLD ≤ 0.02 on the calibration set |
| **Dynamic** | Decided at load time from (model, rig, RAM bandwidth, context). Hot-expert residency adapts at runtime in v2 |

## Architecture (two halves)

### Offline, once per model (minutes to hours, shareable)
`vegajet score model.GGUF --calib mix.jsonl` →  `model.vjscore`
- Router statistics: activation frequency and gate-weight mass per expert per layer over ~2–5M calibration tokens (code, chat, math, multilingual).
- RAZOR-style routed-consensus residual score per expert (verify the paper first; fallback: REAP-style gate-weighted output norm).
- **Measured quality curve** `q(p)` at p ∈ {0, 5, 10, 15, 20, 25, 35, 50}% via `vj-eval` → replaces the placeholder curve.
- Traffic-skew curve `T(c)`: share of routed traffic landing in the coldest fraction `c` of experts.
- `.vjscore` files are small (KBs). Publish them in the model catalog so users never run scoring themselves.

### Online, at every load (milliseconds)
Solve for (quant, prune p, cold set) from `tools/vegajet_plan.py`, ported to C++:
```
maximize   quality = q_quant × q(p)
subject to quality ≥ 0.98
           t_tok = max(t_gpu, t_cpu) + t_sync ≤ t_ref / 0.90
  t_gpu  = active_bytes / (Σ BW_r × 0.85) + AR + fixed
  t_cpu  = T(cold_frac) × routed_active_bytes / RAM_BW         (activation shipping)
  t_sync = layers × (1 − (1 − T)^topk) × RTT_pcie
```
If no plan meets both targets, AutoCut **does not silently degrade**. It prints the best plan for each target and what hardware change would close the gap:
```
✗ Can't hold 90% speed at 98% quality on this rig.
  Best quality-first : Q4 prune 10%  → 54 tok/s (64%), quality 98.3%
  Best speed-first   : Q3 prune 35%  → 112 tok/s, quality ~93% (capacity mode, opt-in)
  To reach both      : add 1× MI50-32  OR  host RAM ≥ 120 GB/s (8-channel)
```

## Execution path for cold experts
1. Hidden state (8–16 KiB) → pinned host ring (fixed, pre-allocated; no dynamic `io_uring + O_DIRECT`).
2. CPU threads pinned per NUMA node run the cold expert in the same VJ format (AVX2/AVX-512 unpack kernels).
3. Result goes back over SDMA. GPU hot experts run in parallel. Layer `l+1` attention may start speculatively.
4. **v2:** an LRU hot-set promoter swaps experts into VRAM over SDMA when their measured frequency rises. It uses free arena slack, so no re-plan is needed.

## What the planner predicts (placeholder quality curves)
| Rig | Model | Plan | Speed | Quality |
|---|---|---|---|---|
| 3× MI50-32, 40 GB/s RAM | Ornith-122B | Q5, 0% prune, all VRAM | 90% | 99.4% |
| 3× MI50-32, 40 GB/s | Qwen3-235B-A22B | Q4, 10%, 32 GB RAM | **64% ✗** | 98.3% |
| 3× MI50-32, 150 GB/s | Qwen3-235B-A22B | Q4, 0%, 44 GB RAM | 94% ✓ | 98.5% |
| 4× MI50-32, 40 GB/s | Qwen3-235B-A22B | Q5, 15%, 20 GB RAM | 90% ✓ | 98.9% |
| 8× MI50-32, 150 GB/s | DeepSeek-V3 671B | Q4, 10%, 99 GB RAM | 95% ✓ | 98.3% |
| 2× MI50-16, 35 GB/s | gpt-oss-120b | Q4, 10%, 32 GB RAM | **18% ✗** | 98.3% |

Full output: `tools/sample_output.txt`.

## VJ-209 CPU application boundary (not serving qualification)

The internal `apply_autocut` pass consumes explicit per-layer cut/cold IDs.
Removed logits are excluded before top-k and softmax by compacting the routing
axis and expert banks; an explicit compact-to-original map preserves identities.
Mixtral renormalizes selected mass; Qwen3-MoE obeys `norm_topk_prob` over remaining
experts; gpt-oss keeps its lowered selected-softmax policy. A cut must leave at
least top-k experts. Cold SwiGLU results combine once, in routing-slot order.

Internal capacity opt-in chooses whole cold experts and **never cuts or waives
requested floors**; insufficient host/nonexpert capacity or speed yields an
explained refusal. This narrow CPU subset is not the proposed product waiver mode.
It retains estimate-only planner labels and does not authorize pack/serve.
Frozen offload views cannot represent biased/clamped gpt-oss FFNs: cold placement
there refuses pending contract review; cut-only CPU parity is supported.

## Acceptance (preview)
- Ornith-122B and one Qwen3-MoE: measured `vj-eval` within 0.5 pt of planner prediction after `.vjscore` exists.
- Measured tok/s within ±10% of prediction on 3× MI50 at two RAM bandwidths (use `numactl` channel restriction to emulate).
- Refusal message fires correctly on an infeasible rig.

## Risks
- Pruning hurts some skills more than others (formatting, termination, multilingual). `vj-eval` reports **per-task** deltas, and no single task may drop more than 4 pt.
- Router stats depend on the calibration mix. Ship a default mix and allow `--calib` domain overrides (e.g. code-only for coding swarms).
