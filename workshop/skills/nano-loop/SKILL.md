---
name: nano-loop
description: Builds and runs a loop of free local workers (Mistral 5 Nano, HY4.1 Flash, or Qwen4) for research, writing, code, planning, extraction, review, or bulk work. For one question/batch use local-swarm or nano-swarm; for GPU/engine speed use hillclimb.
---

# Nano Loop: Compose, Check, Steer

Nano-loop's direct-delegate workers see only the text in their prompt (no files, tools, or browsing); interactive Vibe workers have the separate parent-placed `WORK` read contract linked below. **Programmatic checks decide quality, not cycle count.** Choose `--effort auto` to adapt to stage and retries or set `max|high|medium|low|off` explicitly. The default is max. Use `--backend nano|hy41|qwen4|ds41|router`.


## Run & Steer
```bash
N=$HOME/.local/bin/nano-loop
$N verify loop.json                                                              # offline check
$N run RUN --task task.md --context facts.md --loop loop.json --serve --detach   # new RUN dir
$N status RUN   |   $N note RUN "hint for workers"   |   $N stop RUN
```
- Give the goal, evidence, and what a good result must accomplish. Let workers choose their own approach and revise it after feedback. Add examples or an exact format when the task needs them.
- If progress stalls, use the evidence to decide whether to change the approach, revise the loop or escalate.
- Shortcuts (`improve`, `map`, `find`) need no `loop.json`; see [references/usage.md](references/usage.md).

## Review & Safety
- Results land in `RUN/` (`output*`, `best.*`, `results.jsonl`, `summary.json`) — nothing is auto-applied.
- Read generated code and run real project tests before applying; never execute unchecked output outside the sandbox.
- Report clearly what was checked by program vs. votes vs. verified directly.
- Never interrupt another user's server on port `8137` or `8100`. For interactive 1–4 Nano chats, default to `nano-vibe-fast` and `nano-vibe-worker`; the nano-loop Nano backend itself remains on `nano-delegate` (Fast for 1–4, `nano-swarm` for 5–10). Interactive Vibe workers may read only parent-placed files in their private `WORK`, not outside it. Use `hy41-c1`/`hy41-c2`/`hy41-c3`/`hy41-c4` (`hy41-multi-v1`, 175 W, `VrMem1 131/126/135`, `--effort max`) for 1–4 lossless HY4.1 Flash lanes (`--backend hy41 --lanes 1..4`).

## Reference (load only when needed)
Building blocks: [references/building-blocks.md](references/building-blocks.md).
Shortcuts, check sandbox limits, and local Nano worker profiles: [references/usage.md](references/usage.md).


## Shared workload scheduling

See [operating notes](/srv/dev/projects/vegajet-public-release/tools/swarm/WORKLOAD.md). Use `swarm metrics --seconds 300` for direct delegate and wave-router requests. Compare verified completions per minute under the same checks. Missing native timings are unknown. Keep explicit model, profile and effort selections. Installed nano-loop defaults to Turbo, with --q8 available. For independent map items, --effort auto escalates failed work. Only opt in to --batch-size 4–8 with a per-item checker or --expected reference file. Never merge unrelated sessions. Preserve project-specific camera rules.
