---
name: vegajet-self-healing-skills
description: "Self-healing skill protocol for VegaJet on 3x MI50: update the shared skill tree after any diagnosed failure, verified win, or loop/tooling bottleneck fix, keeping caps and evidence discipline."
---

# Self-Healing Skills Protocol

When a session diagnoses a non-trivial failure, regression, hang, parity bug, ABI trap, verified breakthrough, **or implementation-loop/build bottleneck**, update the shared skill tree at `$VJ_REPO/.agents/skills/` before moving on so future `/goal` runs never repeat the mistake or fall back to slow workflows.

## Where to Patch
- gfx906 ISA, VGPR/L1I/LDS/wave occupancy laws, compiler hazards -> [MI50 ISA](../../amd-mi50-hip-kernels/references/gfx906-mi50-isa.md).
- BAR0/AllReduce, AQL/flag ring, hot-swap cache invalidation, TP=3 sharding, rig limits -> [BAR0 and TP=3](../../vegajet-mi50-runtime/references/bar0-tp3.md).
- Fast loop, zero-CMake/PCH builds, `ccache`, `evald`/twin2/socket workflow, parity dumps -> [fast debug loop](fast-debug-loop.md).
- Coordinator swarm protocol, Kernel-First + autotune/evo search, worker routing, latch recovery -> [MRI swarm loop](mri-swarm-loop.md).
- MTP, speculative verify, AQL guard -> [MTP and speculative decode](../../vegajet-mi50-runtime/references/mtp-and-spec.md).
- GGUF k-quant, native dot8, kernarg/VA/AQL ABI, `rmsnorm_absorb` -> [quantization and kernel ABI](../../vegajet-mi50-runtime/references/gguf-kquant-abi.md).
- Model wins/dead-ends and the DS4.1 Recipe D/mHC/Engram blueprint -> [DS4.1 lessons](../../vegajet-mi50-runtime/references/ds41-and-lessons.md), plus the optimization ledger when in scope.
- Offline worker restrictions -> [offline worker contract](offline-gate.md) (worker-only; never restricts the coordinator's `gpuq` access).

## Discipline
- Keep five parent guides and every `SKILL.md` `<=45` lines (verify `wc -l "$VJ_REPO"/.agents/skills/*/SKILL.md` after edits). Put extended CLI templates in `references/` beside the skill.
- Persist ONLY permanent, model-agnostic mechanics and verified hardware lessons in skills; keep transient wave IDs, task numbers, and active sprint targets in `HANDOFF.md`.
- Merge or replace first: tighten an existing rule instead of spawning an overlapping skill.
- Keep every rule evidence-backed: state the symptom, root cause, fix, and scope.
- Do not put credentials, host-specific secrets, or active GPU-blocking policy inside skills.
- **Freeze during active sprints (Anti-Harness-Churn):** Do NOT edit skills or loop tools during wait times. Batch skill updates at major milestones (e.g. crossing 100 tok/s Raw) or immediately after a diagnosed hard bug/dead end.
- Models may patch skills at milestones, ledger entries, and `DIAGNOSIS` files with evidence, clear transient latches via `gpuq recover`, and resume fixes; ask a human only for hardware refusals, policy decisions, or credentials.
