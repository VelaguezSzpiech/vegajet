# VegaJet Reference Map

## Engines
| Engine | Live Server | Read First | Workspace |
|---|---|---|---|
| Qwen4-35B-A3B | `vegajet-qwen4` (port 8090; uncensored only; 262K ctx / 16 chats default; `M=128` prefill) | `/srv/dev/opt/vegajet-qwen4/current/README.md` | `/srv/dev/projects/qwen4-race` (`HANDOFF.md`, `swarm/TRIALS.md`, `lanes/DEAD_ENDS.md`) |
| DeepSeek V4.1 Flash | `vegajet-ds41` (port 8080) | `/srv/dev-bulk/vj-ds41-swarm/live_ds41/README.md` | Frozen live copy (never edit); IQ1_S dev: `/srv/dev/projects/ds41-iq1m` |
| Hy4.1 Flash | `pi-hy41` or Pi `/hy41` for the local stock endpoint on 8100 | [Current HY41 handoff and measurements](hy41.md) | 1048576 configured, full-depth certification open |
| Mistral 5 Nano | `nano-swarm` / `nano-fast` (port 8137) | [nano-swarm](../../nano-swarm/SKILL.md) · `/srv/dev-bulk/builds/m5n/SWARM.md` | `/srv/dev-bulk/builds/m5n/HANDOFF.md` |

## Full `vj` Command Suite (`/srv/dev/projects/vegajet-ops`)
- `vj status` — queue, disks, backup, simulator, last runs, unexplained failures
- `vj next ENGINE [LANE]` — what to read and next loop step (`hy41`, `qwen4`, `ds41`, `nano`)
- `vj check ENGINE -- COMMAND` — `<2 s` fail-closed CPU validator (`vj_strict_gate` <=48 VGPR / warn >40, 0 spills, SHA256, `gpuq` hold-stop)
- `vj run ENGINE LANE NAME -d "..." (-p PROOF | -m KIND) -- COMMAND` — gated card run (exit 75 = queue closed, do not retry in a loop)
- `vj why ENGINE [NAME]` / `vj explain ENGINE LANE NAME "cause"` — failure triage
- `vj spec <fleet|preflight|capture|train|repack|eval|loop|bundle|smoke>` — TorchSpec v2 offline QAT draft tuning (`torchspec-vj`)
- `vj ceiling ...` — 5-minute ceiling ablation & roofline gate (`>=0.5 ms` bar, `<0.35 ms` knee)
- `vj heat-guard [--status|--check-cool|-- CMD]` — unified MI50 `mem`, `junction`, and Card 48 `VrMem1` guard
- `vj warm-arms ...` — single-load batched multi-arm runner & de-siloed `fast_lab` (`VJ_REPO` / `VJ_FAST_LAB`)
- `vj dispatch-gate ...` — per-`(shape, M)` auto-dispatch table builder & quality parity gate (`>=630/640`, `KL <0.002`, `3/3` recall)
- `vj climb-init ENGINE [--profile PATH] [--regime single|swarm|both]` — one-file engine onboarding (`profiles/*.json|.yaml` -> flow + wrappers + playbook notes)
- `vj factory <enqueue|list|drain|prune|status> FLOW` — async CPU candidate factory -> single-load 3-card batch drain (auto re-queue on exit 75)
- `vj suite <init-corpus|harvest|score|pareto>` — English single + swarm replay scorecard (thermal-pause effective tok/s) & per-regime Pareto auto-dispatch
- `vj sweep --param ... --strategy grid|lhs|random|coord` — zero-token deterministic parameter/schedule sweeper with Stage-1 screen & Stage-2 batch/factory
- `vj playbook <status|mark|mri-diff>` — cross-model proven win registry (`playbooks.json`) & Auto-MRI next-target diff (`next_target.json`)
- `vj kb <harvest|search|check|brief|ingest-flow|transfer>` — SQLite FTS5 institutional memory across all 4 engines (`/srv/dev-bulk/kb/vegajet_kb.sqlite`, 467+ entries, `<1 ms` queries)
- `vj shapes` / `vj accuracy` — repaired `/srv/dev/projects/irongate/sim` simulator (in-project traces)
- `vj save` / `vj backup [check]` — local Git + backup drive
- Installed server live test: `/srv/dev/projects/vegajet-ops/live.sh qwen4|hy41`

## Shared Architectural Spine (`/srv/dev/projects/vegajet-spine`)
- `vegajet_spine.suffix_trie` — 0 ms CPU `SuffixTrie` + `SpecFitPruner` cache-residency subtree pruner
- `vegajet_spine.sparse_indexer` + `kernels/coarse_fine_indexer.hip` — Two-Stage Coarse-to-Fine 1M Quest indexer + `StrideKV (s=2)` + cross-layer reuse (gfx906 14/11 VGPR)
- `vegajet_spine.bar0_int8_exchange` — INT8 row-quantized BAR0 AllReduce (`KL <0.002`), `AcceptMoEBudget`, W4 dense repack

See [shared workload scheduling](/srv/dev/projects/vegajet-public-release/tools/swarm/WORKLOAD.md) for matching a profile to a job, diagnostics and verification.

## Shared Repository Internals (`/srv/dev-bulk/vj-ds41-swarm/repo`)
In any checkout, its own `AGENTS.md` wins. Otherwise: `AGENTS.md`, `docs/TOOLS_MAP.md`, `docs/kb/MEASURED_LESSONS.md`, and `.agents/skills/{amd-mi50-hip-kernels,vegajet-mi50-runtime,vegajet-workflow-and-mri,llm-inference-optimization,vegajet-iron-rule}/SKILL.md`.
Public release: `/srv/dev/projects/vegajet-public-release` (branch `release/engines`, push disabled; run `tools/privacy_audit.sh`).
