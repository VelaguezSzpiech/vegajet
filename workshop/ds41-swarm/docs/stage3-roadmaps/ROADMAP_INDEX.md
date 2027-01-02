# VegaJet 3x MI50 Roadmap Index (updated 2026-12-18 19:16)

Anchor: `golden-v70-105toks-raw` (df41fc7), 104.99 tok/s Raw M=1. Never regress below ~104.

| Order | Phase | Plan file | Status |
|---|---|---|---|
| 1 | DS4.1 production finish -> tag `golden-v75-ds41-full` | plan_1 (Part A, Amend. A1–A3) | In progress (waves 72–74); prefill still mostly serial (12,800 pkts/M=256) |
| 2 | Engine de-specialization + playbook (1.0 day, before phase 3) | plan_2 | Queued |
| 3 | DS4.1 IQ recovery (Recipe E): 2a ragged experts, B2 free VRAM, 2b g128 + KL healing | plan_1 Part B + Amend. A4, B | Queued |
| 4 | Mistral 5 Nano 1-day max-out | plan_3 | Queued; verify expert structure from config first |
| 5 | Qwen4 1-day max-out | plan_4 | Queued |

## Open decisions / blockers
1. Recipe E VRAM budget: 136e backbone is 27.999 GiB/rank (not 26.8); must free bytes (ikey FP4 = kernel task, DSpark Q2) before adding experts.
2. No torch/PEFT on GPU; test ROCm 6.3 route (rocblas-gfx906-tensile-6.3 exists) when gpuq is free.
3. Nano: confirm 2-matrix squared-ReLU experts, head counts, scale spread from downloaded config (not yet on disk).
4. `VmModelDesc` location unclear (`core/vm_model_desc.hpp` absent).
5. Disk: /srv/dev-bulk 97% full; ~129 GiB cleanup candidates listed in plan_1; stage on $MNT/ai-active or $MNT/d.

## Tag legend used in amendments
[OURS] our data, [VERIFY] check before acting, [RESEARCH] unproven external claim (A/B gate required).
Add new findings as dated amendments; do not overwrite earlier text.
