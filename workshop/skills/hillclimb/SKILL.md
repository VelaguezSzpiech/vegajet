---
name: hillclimb
description: Fast, self-healing loop for improving a measured number with subagents and CLI lanes on this workstation - speed of a VegaJet engine or kernel above all. Use when hillclimbing, sprinting, or keeping lanes running through crashes, quota stops, and reboots. For Claude prompt evals use /claude-api hillclimb.
---

# Hillclimb: Batch, Measure, Keep

For HY4.1 Flash, keep task completion, draft speed and occupied context separate. See [Pi setup and measured results](../vegajet/references/hy41.md).

Project orders (`HANDOFF.md`, `COMMON.md`, `TRACK.md`) and `irongate-loop` gates always win over this page.

## The Loop
1. **Onboard & Port**: `vj climb-init ENGINE --regime both` (1-file profile), `vj kb brief ENGINE --max-lines 30` (467+ harvested lessons), and `vj playbook status ENGINE` (port proven fleet wins first; `vj kb check "<idea>"` before coding).
2. **Aim & Sweep**: rank largest whole-step gap (`vj ceiling >= 0.5 ms` / `vj playbook mri-diff`); run zero-token `vj sweep` on tiles/cutoffs before waking LLM agents.
3. **CPU Factory → 3-Card Batch Drain**: workers push verified candidates via `vj factory enqueue` (offline check + `irongate/sim` screen); drain 4–6 at once via `vj factory drain` in one warm load (`vj suite` single+swarm replay scorecard + `vj dispatch-gate` per-regime winners).
4. **Keep & Diff**: confirm winner as new base, update `vj playbook mri-diff` (surfaced in `climb.py status`), and cancel stale queued jobs.
5. **Stalled (8 misses)**: change structure, recompute roofline floor, or target an architectural barrier (`torchspec-vegajet`, `vegajet-spine`).

## Ledger, Factory & Sweeper
```bash
C=$HOME/.agents/skills/hillclimb/scripts/climb.py
vj climb-init ENGINE --regime both                   # 1-file onboarding (profiles/*.json|.yaml)
vj factory enqueue FLOW "SW_A=1" --why "..." --check FLOW/check.sh
vj factory drain FLOW --max-batch 6                  # single warm 3-card load; re-queues on exit 75
vj sweep --param SPLIT_K=1,2,4 --strategy coord --screen FLOW/screen.sh --enqueue-flow FLOW
python3 $C status FLOW                               # shows best, mri-next target, queued factory items
```
Runs CPU checks first, confirms winners with a second run, blocks a third run after two identical failures, and exits `75` on closed queue.

## Lanes & Self-Healing
- Unattended supervisor: `python3 $HOME/.agents/skills/hillclimb/scripts/supervise.py add|list|remove`
- Bug/tool healer: `python3 $HOME/.agents/skills/hillclimb/scripts/maintain.py bug "what broke" [--tool mi50-sim]`
- Guardrails: max 1 Gemini Neon lane by default (never >2; [references/neon.md](references/neon.md)); start workers on DeepSeek (`skill agent-cli`).

## Reference (load only when needed)
Score contract, roles, `supervise.py` & `maintain.py` flags: [references/ops.md](references/ops.md). Tools: [references/tools.json](references/tools.json). Lessons: [references/lessons.md](references/lessons.md).
