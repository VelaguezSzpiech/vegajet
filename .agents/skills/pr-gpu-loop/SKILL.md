---
name: pr-gpu-loop
description: End-to-end closed-loop PR qualification on the 3x MI50 workstation: pull cloud-authored VegaJet PRs, run CPU/IronGate/HSACO gates with Astra 6.3 & local swarm auditors, fix promising bugs, run extended production-level 3x MI50 GPU benchmarks with full MRI telemetry, hillclimb until proven win or dead end, promote verified wins live on the workstation, and publish measured results back to GitHub.
---

# Cloud-PR → Local 3× MI50 Production Qualification, Hillclimb & Live Promotion Loop

Cloud research agents continuously open Draft PRs from offline tooling (`irongate`, `iron_rule`, `kb`). This workstation closes the loop on real 3× MI50 silicon (`gfx906`), promotes proven wins directly into the live local pipelines, and publishes measured results back to GitHub so the cloud scouts learn from hardware truth.

## Non-Negotiable Principles
1. **Never mistake `hipModuleLoad` or a 1-second micro-launch for GPU testing.** Production GPU qualification means running the actual engine / workload on real MI50 cards through `gpuq run` (or `vj run` / `vj warm-arms`) with matched baseline vs candidate arms in the same thermal/power regime, real model weights, exact token/logit parity, extended repetitions, and **full-scale VegaJet MRI telemetry** (per-layer, per-op, per-kernel launch timings on every card + matched uninstrumented timing control, clocks, power, thermals, and errors per the 2026-12-29 owner requirement).
2. **Never throw away a promising speed/feature PR on a fixable P0/P1 bug.** If the idea has real merit (passes resource gates or shows a real simulated/structural win), fix the bug on the PR branch, re-audit on CPU/IronGate, and take it through live MI50 benchmarking and hillclimbing. Only close as a dead end if the idea itself is broken or fails to beat baseline on real silicon.
3. **Never conflate simulated with measured.** Label IronGate forecasts `simulated`, Iron Rule floors `derived`, and only paired whole-step card runs `measured`.
4. **Promote verified wins live.** A verified, parity-clean win does not sit idle on a branch — deploy it into the workstation's live engine/router/Pi pipelines, smoke-test the live endpoint, document it, and merge/push to GitHub.

## Toolchain & Skill Routing
| Stage | Tools & Skills to Use |
|---|---|
| GitHub PR ops (keyring auth) | `env HOME=$HOME XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" gh` |
| Isolated worktrees & builds | `/srv/dev-bulk/pr-review/` (per `/etc/workstation/STORAGE.md`; never touch dirty main checkout) |
| Parallel independent review | `agent-audit-loop` + `agent-cli`: **Astra 6.3** (`pi -p --model openai-codex/gpt-6.3-astra --thinking high`), **DeepSeek** (`opencode` / `pi`), **Mistral 5 Nano** (`nano-vibe-worker`, `nano-swarm`), **Claude Opus** (`claude -p --model opus`) |
| Offline feasibility & ISA gates | `vegajet-iron-rule` (`tools/iron_rule/iron-rule`), `tools/irongate/selftest.py`, `tools/vj_strict_gate.py`, `tools/hsaco_audit.py`, `amd-mi50-hip-kernels` (`-ffp-contract=off`, Wave64, ≤24,576 B `.text`, 0 spills, 0 illegal LDS) |
| Queue & safety | `gpuq explain`, `gpuq run --exclusive --power-cap 175`, `gpuq verify`, `gpuq recover` / `hold_diagnose.py --release` (`/etc/workstation/GPUQ.md`, `/etc/workstation/FANS.md`) |
| Paired A/B & multi-arm runs | `vj next`, `vj check`, `vj run`, `vj warm-arms`, `vj ceiling`, `irongate-loop` |
| Full MRI diagnosis & export | `mri-export` (`--profile --profile-case NAME`, `$HOME/.agents/skills/mri-export/scripts/export.sh CONFIG OUTDIR`, `amd-rocprof-compute`) |
| Iterative hillclimbing | `hillclimb` (`climb.py`, `supervise.py`, `vj climb-init`, `vj sweep`) |
| Speculative draft QAT | `torchspec-vegajet` (`vj spec`) |
| Public handoff & hygiene | `tools/vj_handoff.py`, `tools/privacy_audit.sh --source-only`, `tools/kb/search.py` |

---

## The 6-Stage Closed Loop

### Stage 1 — Triage & Parallel Offline Audit (CPU only, no GPU lease)
1. List all open PRs (`gh pr list --state open --limit 50`) and fetch `origin/main` + `refs/pull/<N>/head`.
2. Check mergeability (`git merge-tree --write-tree origin/main origin/pr-<N>`), diffstat, file overlaps, and `tools/kb/search.py` for prior dead ends.
3. Fan out independent auditors (**Astra 6.3** via `pi -p` or **Nano** via `nano-vibe-worker`) on isolated worktrees under `/srv/dev-bulk/pr-review/wt-*`:
   - Run all PR Python tests, targeted CMake CPU builds + `ctest`, and `tools/privacy_audit.sh --source-only`.
   - For kernel/HIP PRs: compile with vendor ROCm/TheRock `hipcc -O3 -ffp-contract=off --offload-arch=gfx906 --cuda-device-only --no-gpu-bundle-output`, run `tools/vj_strict_gate.py` + `tools/hsaco_audit.py`, and run IronGate bit-exact / numerical oracles.
   - Add at least one boundary/negative check per PR (`agent-audit-loop`).
4. Split PRs into two tracks:
   - **Track A — Infra / CI / Privacy / Tooling / Pure Bugfix (no GPU perf claim):** If 0 P0/P1, resolve any trivial conflict, verify combined integration, and merge. If P0/P1 and not worth rescuing, close with exact file:line reproducers.
   - **Track B — Performance / Kernel / Runtime / Serving / Model PRs:** Proceed to Stage 2–6.

### Stage 2 — Fix Promising Track-B PRs Before GPU Lease
If a Track-B PR hits a localized P0/P1 (e.g., OOB buffer load on exact-size tensor, missing workstation `core/heat_guard.hpp` / `VrMem1` guard, broken bench CLI flags, stale `main` conflict):
1. Reconcile or patch the defect cleanly on the PR branch (never weaken guards or skip checks).
2. Re-run Stage 1 gates (CPU parity, strict HSACO gate, IronGate bit-exact/numerical checks) and have an independent auditor confirm `VERDICT: PASS`.
3. Build the full `gpu-gfx906` / native engine binary on CPU **before** reserving any GPU.

### Stage 3 — Extended Production-Level Live 3× MI50 Benchmark + Full MRI
Acquire cards through `gpuq run` (or `vj warm-arms` / `vj run`) at the model's qualified power cap (default `175 W`, VrMem1 & thermal guards active, 30.2 GiB/card ceiling):
1. **Short sanity + coverage check first:** Verify the execution path runs on real weights, passes exact greedy token/logit parity (or bounded KL/top-1 over ≥4,096 tokens for explicitly lossy methods), and emits raw ordered per-layer, per-op, per-kernel `MRI layer=.. part=.. card=.. us=.. launches=..` lines.
2. **Extended paired A/B/restore run:** Run `base → candidate → restore` (and reversed order when close) across target context lengths (e.g., `1024`, `4096`, `32768`, or serving concurrency `C=1/4/16/30`) with warmup + ≥5 formal repetitions, uninstrumented timing control, clocks, power, thermals, VRAM peaks, and UMC UE/DE checks.
3. **Full MRI capture & export:** Run `--profile --profile-case NAME` on one named text per trace, export with `$HOME/.agents/skills/mri-export/scripts/export.sh`, and retain raw traces, host/device timings, and CSV tables.

### Stage 4 — Diagnose & Hillclimb Until Proven Win or Dead End
1. Rank gaps above the memory floor from the MRI export (gap = net of stamps minus floor).
2. Check whether kernel-level wins transferred to whole-step uninstrumented tok/s (or were masked by dispatch overhead, BAR0, occupancy, or memory stalls).
3. If promising but leaving headroom on the table, run `hillclimb` + `irongate-loop` iterations (CPU proof → IronGate forecast → paired card run) until either:
   - **Proven Win:** Parity-clean, repeatable end-to-end speedup (or verified VRAM/serving/concurrency win) beyond base-to-restore noise with zero regressions.
   - **Proven Dead End:** No end-to-end win or regression on real MI50s with exact MRI root cause.

### Stage 5 — Promote Proven Wins Live on the Workstation
When Stage 4 achieves a **Proven Win** verified under production conditions:
1. **Deploy into live workstation pipelines:**
   - **Engine/kernel win (prefill, decode, KV cache, MoE, attention, speculation):** Build a clean versioned release directory under `/srv/dev/opt/vegajet-<engine>/<rev>-<tag>/` (with `source.tgz`, `live.sha256`, `COMMIT`), atomically flip `current` symlink, and update any wrapper (`vegajet-qwen4`, `vegajet-hy41`, `vegajet-ds41-iq1m`, `nano-fast`/`nano-swarm`).
   - **Swarm/router win:** Update live `swarm-router` (`:8150`) / delegate configs.
   - **New model / quant / endpoint:** Stage in `/srv/ai/work`, verify SHA-256, place under `/srv/ai/models/<family>/<model>-<quant>/`, register in `swarm-router` and `~/.pi/agent/models.json` so `pi` can run it as a main agent or subagent, and update `$HOME/AI-MODELS.md`.
2. **Post-deploy live verification:** Run a real live production smoke + parity test against the promoted endpoint (`live_test.py` / `vj-eval` / real prompt check) before declaring done.

### Stage 6 — Document & Publish Back to GitHub
1. Record a public-safe handoff in `docs/kb/handoffs/<YYYYMMDD>-<topic>.jsonl` (`tools/vj_handoff.py`) and update `docs/kb/MEASURED_LESSONS.md` or `DEAD_ENDS.md` with exact **measured** MI50 numbers, conditions (cards, power cap, clocks, context, concurrency), and MRI breakdown.
2. Run `tools/privacy_audit.sh --source-only` on all changed files (zero private paths, PCI addresses, or raw transcripts).
3. **If Proven Win:** Push verified fixes & evidence to the PR branch, mark ready (`gh pr ready`), and merge (`gh pr merge --merge`).
4. **If Proven Dead End:** Leave live workstation pipelines untouched, post the exact measured MI50 A/B numbers, MRI diagnosis, and next recommendation on the PR, and close it so the cloud research agent learns for the next cycle.
