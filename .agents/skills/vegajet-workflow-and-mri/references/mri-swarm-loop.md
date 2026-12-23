---
name: vegajet-mri-swarm-loop
description: "Coordinator-only closed-loop MRI and Pi swarm protocol for VegaJet on 3x MI50: 100x Fast Loop, kernel-first autotune/evo search, gpuq-aware evald/resident bench, lease-scoped Hot-VRAM socket, and self-healing."
---

# VegaJet Closed-Loop MRI + Pi Swarm Protocol
> Coordinator-only protocol. Offline Pi workers follow their TASK/DIAGNOSIS prompt and the [offline worker contract](offline-gate.md).

See the [MRI playbook](mri/playbook.md) for the wall-time worksheet, run templates, leases and latch recovery.

## 0. Permanent 4-Stage Integration Order & Ambition Law
- **Exact Stage Order (all models — never skip ahead until current stage clears target or hits proven silicon floor):**
  1. **Stage 1 — Raw M=1 Decode** (everything multiplies off this; DS4.1 protected `>= 106.71 tok/s`).
  2. **Stage 2 — MTP / Speculative Decode** (base MTP, throughput-aware dynamic depth, Suffix Cascade).
  3. **Stage 3 — Intelligence Recovery** (non-uniform experts / KL / LoRA healing where pruned; skip if unpruned).
  4. **Stage 4 — Prefill Caching & Prefill Polish** (parked until Stages 1–3 finish).
- **NEVER celebrate any speed under 100 tok/s.** Aim for the physical hardware ceiling and never rest on sub-1 ms polish while multi-ms structural, dispatch, or bandwidth walls remain.

## 1. Speed-of-Light Interrogation & Delete -> 5x-15x Collapse Mode
- Decompose `step_wall = sum(kernel_us) + dispatch_gap_us + host_gap_us` using zero-sync `s_memrealtime()`, `VJ_SUBPHASE_MRI=1`, `VJ_DS41_TAG_MRI=1`, and `rocprofv3` PMCs (`SQ_WAVES`, `SQ_LDS_BANK_CONFLICT`, `TCC_HIT`, `TCC_MISS`). Never time with `VJ_SYNC_STEP`.
- **Rank by physics wasted:** Sort buckets by `actual_ms - floor_ms` and `multiple above floor` (`floor = bytes/sustained_HBM2_BW + BAR0_floor`). Treat any bucket `>=3x` above floor (or `<35%` HBM2) as broken; do not micro-tune kernels already `>=65%` HBM2 unless deleting launches or barriers around them.
- **Delete -> 5x-15x Clean-Slate -> Never Patch:** First try to **delete** the bucket to `0.00 ms` (algebraic fold, load-time absorption, phase/dispatch collapse). Otherwise generate 2–3 radically different clean-slate rewrites from scratch (tiling, LDS staging, sub-wave layout, persistent/phase fusion) and race them — reject timid 5–10% patches on starved buckets.
- **Preserve `ENABLE` Stepping Stones:** Explicitly tag parity-clean rewrites that slash launch count, VGPRs, or LDS as `ENABLE` (with a clear next-step contract, e.g., `W58B` `sol_dual_chain`) even if commit #1 is speed-neutral, and branch the next fusion/prefetch wave off them.
- **Ironclad Anti-Cheat:** Aggressive ambition never loosens `vj_strict_gate.py`, bit-exact parity (explicit `<=5%` turbo arms reported separately), or real uncached `base -> cand -> base` silicon timing.

## 2. Strict 2-Phase Kernel-First + Autotune/Evo Loop
- **Phase 1 (Kernel-First, seconds–minutes):** Workers write ONLY a standalone `.hip` kernel + tiny bench, compiled directly via `fast_lab/fast_compile_gate.py` (real-header `/dev/shm` `.pch` + in-process fail-closed gate) — **zero CMake, zero `vm_engine.cpp` plumbing until Card-0 silicon proves a win!**
- **Autotune & Surgical Evo:** ALWAYS run deterministic `fast_lab/autotune_hsaco.py` before LLM mutations. Use `fast_lab/vj_evo_search.py` ONLY on single `<35%` HBM2 kernels, capped at KernelBlaster `width<=8 / depth<=4`, with KernelPro semantic bottleneck tags (`DIAG[...]`) and `--hot-socket --swap-module` 40L verification every 2 gens. Never use isolated evo to chase multi-kernel/BAR0/L2-thrash gaps.
- **Phase 2 (Plumbing & Promotion):** Wire only Card-0 winners into C++ (validate on `packs/ds41-twin2` in ~15 s first).
- **Card-0/1/2 RPC (`evald.py` & `resident_benchd.py`):** Coordinator-owned, `gpuq`-aware, fail-closed (`vj_strict_gate.py` mandatory before silicon, `TMem < 75 C`, `0 UE / 0 DE`). Auto-pauses during 3-card leases; screens Cards 0/1/2 in parallel when idle; `resident_benchd.py` auto-recycles (`--max-evals 64 --idle-timeout 180`) so VRAM never locks.
- **Lease-Scoped Hot-VRAM Socket + Mandatory Full-MRI Closed Loop:** Load full packs ONCE inside a `gpuq` 3-card lease with `VJ_HOTSWAP_ALLOW_DYNAMIC_M=1 VJ_DS41_VERIFY_MRI=1 VJ_DSPARK_MRI=1` (`vegajet bench --serve-socket <sock> --idle-timeout 300`), run `base -> cand -> base` via `hsaco_dir`/`swap_one` (~0.2 ms ELF swap) + `mri=True`, immediately parse the fresh per-kernel MRI table, and spawn the next Pi Astra fast-mode (`--thinking medium`) / DeepSeek wave directly against the #1–#5 remaining ms/launch walls. Enforces `TMem < 75 C`, `0 UE / 0 DE`, and clean AQL drain on exit.

## 3. Parallel Offline Swarm & Routing (DeepSeek-Heavy + Astra/Opus Escalation)
- **DeepSeek (`deepseek-v4.1-flash --thinking high`):** Primary workhorse for **most heavy lifting** — HIP/ISA kernels, multi-file systems plumbing, verify/prefill batching, caching, and test harnesses in parallel batches of 4–6 (`NODE_OPTIONS=--max-old-space-size=256 setsid nice -n 15 pi -p --provider opencode-go --model deepseek-v4.1-flash --thinking high "$PROMPT"`).
- **Astra Fast Mode (`gpt-6.3-astra --thinking medium` MAX) & Claude Opus (`claude -p --model opus --effort medium` MAX):** NEVER use `high` for Opus or Astra — always cap strictly at `medium`. With `$HOME/.pi/agent/extensions/codex-fast.js` installed, Pi Astra auto-uses priority fast mode (`service_tier="priority"`, 3–12 min turnaround): `pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking medium "$PROMPT"`. Escalate to Opus only after DeepSeek/Astra stalls on a cross-subsystem blocker.
- **Helium (`flash_lite` AGY subagent):** **NEVER use for HIP/ISA kernels or C++ systems patches** (empirically stubs 0-byte patches and hallucinates metrics). Use ONLY for standalone Python scripts/log parsers/harnesses, always verified by running `--self-test`.
- **Fork-and-Flush Coordinator Discipline:** At major milestones (~15–20 commits), hard-flush chat history (no lossy compaction) and restart cleanly from `HANDOFF.md` + fresh `TAG_MRI` + explicit Dead-Ends list.
- **1–2 Day New-Model Attach (Zero-LLM First):** Run `fast_lab/attach_preflight.py <pack>` (`<5 s` CPU audit -> `plan_<hash>.json` + `xray_shapes.json`) -> `build_twin2_pack.py` -> deterministic `autotune_hsaco.py` sweep across the 4 universal gfx906 pillars -> surgical LLM clean-slate ONLY on remaining `>=3x` floor novel ops.
- **Freeze Harness & Skills:** The v1+v2 loop is SOTA. Do NOT tune harness tools or edit skills during wait times; spend 100% of sprint cycles on tok/s and batch skill updates only at milestones or after hard bugs.
- Keep worktrees under `$VJ_WORK_ROOT`, use 40 GiB cross-worktree `ccache` + 4-slot `flock` (`-j2`), `>=16 GiB` free RAM, and `SIGSTOP`/`SIGCONT` during cold loads. Never give offline workers raw `gpuq` or `/dev/kfd` access.
- Brief every worker with exact MRI/PMC numbers, VGPR/L1I/LDS budgets, and top dead ends (`PROVEN_MOVES_AND_DEAD_ENDS.md`). Rebase/flush stale lanes after each winning merge.

## 4. Verification, Rig Safety & Self-Healing
- Promote only live silicon winners beating BOTH `base -> cand -> base` flanks by >1% with bit-exact parity (`output_sha256`) and verified `amd-smi` clocks. Report Lossless Raw M=1, `<=5%` Turbo, MTP/DSpark, and Prefill separately.
- Enforce `<200 W/card`, `TMem < 75 C` hard stop, `0 UE / 0 DE`, `sleep 4` between exclusive runs, `amdgpu.cwsr_enable=0`, and clean `gpuq status` (`mode=managed`, 0 lingering jobs/sockets) on exit. Recover transient latches only via `gpuq recover --dry-run --json` then `gpuq recover`.
- **Milestone Skill Updates (No Churn):** Batch updates to `$VJ_REPO/.agents/skills/` (five parent guides, `<=45` lines per `SKILL.md`; put details in references) at major milestones or after a diagnosed hard bug/dead end — never during wait-time churn.
