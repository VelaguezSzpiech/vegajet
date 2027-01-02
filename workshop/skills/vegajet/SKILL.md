---
name: vegajet
description: "Start here for any VegaJet work on the 3x MI50 (gfx906) workstation: engines (Qwen4, DeepSeek V4.1 Flash, Hy4.1 Flash, Mistral 5 Nano), `vj` workflow, fast_lab, shared spine, speculation, benchmarks, serving, or public release."
---

# VegaJet

For HY4.1 Flash, use `pi-hy41` or `/hy41` for an already running stock endpoint. See [Pi setup and measured results](references/hy41.md).

VegaJet is the owner's LLM inference engine for three AMD MI50 cards. Quote only measured values with their conditions; read current orders in each engine's newest `HANDOFF.md` / `COMMON.md`.

## One Command for Every Engine: `vj`
```bash
vj status                     # queue, disks, backup, simulator, open failures
vj next ENGINE [LANE]         # read-first list + next loop step (hy41|qwen4|ds41|nano)
vj check ENGINE -- CMD        # <2s CPU pre-queue strict gate + gpuq hold-stop
vj run ENGINE LANE NAME -d "why" (-p PROOF | -m KIND) -- CMD
vj spec <SUBCMD> [...]        # TorchSpec v2 offline QAT draft tuning (torchspec-vj)
vj climb-init | factory | suite | sweep | playbook | kb   # 1-file hillclimb, CPU factory, replay suite, 0-token sweep, MRI/playbooks, FTS5 KB
vj ceiling | heat-guard | warm-arms | dispatch-gate | shapes | accuracy | save
```
Exit 75 means the queue is closed: do not retry in a loop. Never edit a running script in place (write temp + `mv`).

## Local work

Use [local-swarm](../local-swarm/SKILL.md) to choose a suitable warm engine and workflow from task requirements. Let workers choose the solution and propose alternative tests. Compare verified results under equivalent conditions with `swarm metrics` and the run receipts. Preserve required tests, GPUQ and project-specific orders.

## Routing
| Task | Use |
|---|---|
| Local swarming (`HY4.1`/`Nano`/`Qwen4`, router `:8150`) | skill `local-swarm` (`swarm`, `swarm-router`, `swarm-delegate`) |
| Speed loop (CPU proof first, then cards) | skill `irongate-loop` |
| Batched hillclimb / unattended lanes | skill `hillclimb` |
| Speculative draft QAT tuning & repack | skill `torchspec-vegajet` (`vj spec`) |
| Shared 1M indexer / SuffixTrie / INT8 BAR0 | `/srv/dev/projects/vegajet-spine` |
| De-siloed `fast_lab` (`VJ_REPO`/`VJ_FAST_LAB`) | `/srv/dev-bulk/vj-ds41-swarm/fast_lab` + `vj warm-arms` |
| Lead workers & GPU queue | skill `mi50-lead` · `/etc/workstation/GPUQ.md` |
| Launch CLI workers (`pi`, `opencode`, `agy`, `claude`) | skill `agent-cli` |
| Whole-step MRI export / audit / CUDA port | skills `mri-export`, `agent-audit-loop`, `moat-cuda-to-rocm` |


## Reference (load only when needed)
Engine paths, live ports, full `vj` flags, `vegajet-spine` modules, and shared repo internals: [references/map.md](references/map.md).
Record every verified win or refuted idea in the project's ledger (`HANDOFF.md`, `DEAD_ENDS.md`, `TRIALS.md`, or `docs/kb/MEASURED_LESSONS.md`).
