---
name: vegajet
description: Start here for any VegaJet work, from any folder. Use for the MI50 (gfx906) engines (Qwen4, DeepSeek V4.1 Flash, Hy4.1 Flash, Mistral 5 Nano), their kernels, BAR0 and TP=3, speculation, speed work, benchmarks, serving or the public release. Says where each engine, its current orders and its results live.
---

# VegaJet

VegaJet is the owner's LLM inference engine for three AMD MI50 cards. This page is a map. It holds no speeds or status numbers: read them in the files below, and quote only measured values with their conditions.

## Engines

| Engine | Run it | Read first | Work on it |
|---|---|---|---|
| Qwen4-35B-A3B | `vegajet-qwen4` (port 8090) | `/srv/dev/opt/vegajet-qwen4/current/README.md` | Parallel-agent speed work: `/srv/dev/projects/qwen4-race` (`swarm/TRIALS.md`, `lanes/COMMON.md`) |
| DeepSeek V4.1 Flash, live | `vegajet-ds41` (port 8080) | `/srv/dev-bulk/vj-ds41-swarm/live_ds41/README.md` | Own frozen copy; never edit it for experiments |
| DeepSeek V4.1 Flash IQ1_S, all experts | in development | `/srv/dev/projects/ds41-iq1m/HANDOFF.md` | `TRACK.md` (owner's orders), `DEAD_ENDS.md`, `loop.py LANE` |
| Hy4.1 Flash | `vegajet-hy41` (port 8100; `--stock` for the original weights) | `/srv/dev/projects/hy41-flash/HANDOFF.md` | Finished 2026-12-27; new speed work only if the owner asks |
| Mistral 5 Nano | `nano-fast` for 1–4 fast or very long chats, `nano-swarm` for 5–10 parallel chats. Both have opt-in Turbo on port 8137 | [Use Nano as a subagent](../nano-swarm/SKILL.md) · [Guide](/srv/dev-bulk/builds/m5n/SWARM.md) | [Engineering handoff](/srv/dev-bulk/builds/m5n/HANDOFF.md). New speed work only if the owner asks |

Qwen4's first speed round is closed; the reopened work is the parallel-agent goal only. In a project folder, the newest UPDATE in its `COMMON.md` or its `HANDOFF.md` is the current order. An order given to one session applies to that engine only.

## One command for every engine: `vj`
```bash
vj status                     # queue, disks, backup, simulator, last runs, failures without a noted cause
vj next ENGINE [LANE]         # what to read, next step of the loop (ENGINE: hy41, qwen4, ds41, nano)
vj check ENGINE -- COMMAND    # all checks before a card run, uses no card
vj run ENGINE LANE NAME -d "what and why" (-p PROOF | -m trace|exact|load|"fix: reason") -- COMMAND
vj why ENGINE [NAME]          # causes of failed runs
vj spec <SUBCMD> [...]        # offline TorchSpec v2 draft tuning (fleet|preflight|capture|train|repack|eval|loop|smoke)
vj save                       # everything into local Git; vj backup also copies it to the backup drive
```
Exit 75 means the queue is closed: nothing is wrong with your change, do not retry in a loop. `vj run` uses the `card.sh` and gates of Hy4.1 and DeepSeek, and its own runner for Qwen4 and Nano. Do not write another card script. Source and tests: `/srv/dev/projects/vegajet-ops`.

## How to work
| You are about to | Use |
|---|---|
| Climb fast toward a speed goal, or keep agent lanes running unattended | skill `hillclimb` (batched card runs, ledger, self-healing supervisor) |
| Make anything faster, or run any GPU test | skill `irongate-loop` (CPU proof first, then cards) |
| Lead subagents, fill the GPU queue, share the machine | skill `mi50-lead` |
| Start a CLI agent (pi, agy, claude, codex, vibe) | skill `agent-cli` |
| Show where the time of a step goes | skill `mri-export` |
| Tune speculative draft acceptance (QAT, offline capture-and-replay) | skill `torchspec-vegajet` (`vj spec` / `torchspec-vj`) |
| Check finished work before merge or a card lease | skill `agent-audit-loop` |

GPU access only as `/etc/workstation/GPUQ.md` says.

Never edit a script while it runs: bash reads it piece by piece and fails half way. Write a temporary file and `mv` it over the old one, or run a copy.

Test the installed server of Qwen4 or Hy4.1 on the cards: `/srv/dev/projects/vegajet-ops/live.sh qwen4|hy41` (starts it through the queue, tests, stops it).

## Engine internals (the shared repository)
In a VegaJet checkout, its own `AGENTS.md` wins. Otherwise read `/srv/dev-bulk/vj-ds41-swarm/repo`:

| Task | File in that repository |
|---|---|
| Goal, permissions, limits, checks | `AGENTS.md` |
| Find a tool | `docs/TOOLS_MAP.md` |
| Kernels and profiling | `.agents/skills/amd-mi50-hip-kernels/SKILL.md` |
| BAR0, TP=3, DS4.1, speculation, formats, ABI | `.agents/skills/vegajet-mi50-runtime/SKILL.md` |
| MRI, A/B tests, gating, debugging | `.agents/skills/vegajet-workflow-and-mri/SKILL.md` |
| Ceilings, quantization, quality | `.agents/skills/llm-inference-optimization/SKILL.md` |
| The `vj-math` proof gate (`iron-rule`) | `.agents/skills/vegajet-iron-rule/SKILL.md` |
| What worked and failed on the cards | `docs/kb/MEASURED_LESSONS.md` |

Porting CUDA code: skill `moat-cuda-to-rocm`.

## Public release
`/srv/dev/projects/vegajet-public-release`, branch `release/engines` (public `main` of the GitHub repository). The push URL is disabled on purpose. Publishing needs the owner; run `tools/privacy_audit.sh` first and never push lane branches, their history holds private paths.

## Record what you learn
A verified win or a refuted idea goes into the project's ledger (`HANDOFF.md`, `DEAD_ENDS.md`, `TRIALS.md`) or `docs/kb/MEASURED_LESSONS.md`, so the next session does not repeat it.

Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. For Fast use `nano-delegate --profile fast`, `pi-nano --profile fast` or `pi-swarm --profile fast`. For Fast Turbo use `--profile fast-turbo`. For the ten-slot server keep the original commands, adding `--turbo` for Turbo.

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->
