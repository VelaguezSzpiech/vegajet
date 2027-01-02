---
name: local-swarm
description: Minimal, high-leverage local swarming across HY4.1 Flash (:8100), Mistral 5 Nano (:8137), and Qwen4-35B-A3B (:8090) via wave router (:8150), delegates, clean-room fanout/relay/escalate, and live effort control.
---

# Local Swarm (HY4.1 · Nano · Qwen4 · DS4.1 IQ1_M)

Give workers a goal, evidence and acceptance criteria. Let each choose its approach, challenge the premise and change course when a check fails. For independent tasks choose fanout, for dependent improvements consider relay, and escalate unresolved cases to an eligible model suited to that problem. Use the simplest workflow that can deliver a checked result.

## Model and effort choices

- Treat profile and timing tables as starting points. Consider the warm model, context size, latency, quality and useful completions per minute. Choose worker count and effort as the task changes. Avoid unnecessary reloads.
- Direct delegates default to max. The swarm CLI and nano-loop also support `--effort auto`. An explicit effort wins. DeepSeek IQ1_M is selected explicitly and admits one request at a time.
- Choose Q8 or standard Turbo for the task. Reuse a compatible warm profile when practical. Direct Nano defaults to Q8 and nano-loop defaults to Turbo. Honor explicit settings.
- The scheduler can use up to 4 HY4.1 slots, 4 Fast or 10 Swarm Nano slots and 16 active Qwen4 slots. These are ceilings. The engine can advertise a lower limit.

## Choosing concurrency from outcomes


## Core Commands
```bash
swarm-router --port 8150 [--auto-switch]                    # wave-aware router (:8150/v1)
swarm-delegate --status                                     # probe :8150, :8100, :8137, :8090
hy41-delegate --effort max --context FILE "task"            # HY4.1 Flash (:8100)
nano-vibe-worker WORK PROMPT_FILE                              # Mistral 5 Nano via Vibe CLI (1–4)
nano-delegate --batch --context FILE < tasks.json                # Nano direct batch (5–10)
qwen4-delegate --effort max --context FILE "task"           # Qwen4-35B-A3B (:8090)
swarm fanout --model auto --workers 4 --task task.md --verify 'pytest -q {}' --out /srv/dev-bulk/swarm-work/run1
swarm relay  --model hy41 --legs 3 --task task.md --verify 'cmd {}' --repo /path/to/repo --out /srv/dev-bulk/swarm-work/r1
swarm escalate --failures fails.jsonl --to-model hy41 --out /srv/dev-bulk/swarm-work/esc1
```

## Isolation & Hardware Rails
- Code tasks use ephemeral `git worktree` under `/srv/dev-bulk/swarm-worktrees/` with shared `sccache` (`SCCACHE_BASEDIRS`), auto-pruned after archiving verified artifacts. Never duplicate CMake build trees.
- Keep static system/context prefixes byte-identical for hot KV prefix caches (51–78 ms HY4.1, 176 ms Nano, parked Qwen4).
- All GPU access runs through `gpuq` at **`175 W`**, `1,140 MHz` MCLK, Junction `88/78/95 °C`, HBM `71/64/75 °C`, Card 48 VrMem1 per the current GPUQ policy (raw 133 external trip), `>= 300 MiB` free on Rank 0 (`<= 30.2 GiB/card`), `VmSwap == 0`, `0 UE / 0 DE`. Never kill another user's server.

## Reference (load only when needed)
Full routing table, effort translation matrix, Pi `/effort` & `swarm_run`, and `nano-loop --backend`: [references/guide.md](references/guide.md). Default 1–4 Nano workers: [Vibe worker guide](../nano-swarm/references/vibe-workers.md).


## Shared workload scheduling

See [operating notes](/srv/dev/projects/vegajet-public-release/tools/swarm/WORKLOAD.md). Use `swarm metrics --seconds 300` for direct delegate and wave-router requests. Compare verified completions per minute under the same checks. Missing native timings are unknown. Keep explicit model, profile and effort selections. Installed nano-loop defaults to Turbo, with --q8 available. For independent map items, --effort auto escalates failed work. Only opt in to --batch-size 4–8 with a per-item checker or --expected reference file. Never merge unrelated sessions. Preserve project-specific camera rules.
