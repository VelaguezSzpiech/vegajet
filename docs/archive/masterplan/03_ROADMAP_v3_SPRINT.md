# VegaJet Roadmap v3.1 — Critical-Path Sprint (fastest physically possible)

**Supersedes:** v3 (4 weeks) and v2 (9 months). **Start:** Mon 2026-12-01.
**How to run it:** `04_HARNESS_RUNBOOK.md` (conductor + parallel worker sessions pulling from a git task board).
**Task list (machine-readable):** `backlog/ISSUES_v3_SPRINT.csv` → loaded into the board by `tools/board.py init`.

| Tag | Date | Contents |
|---|---|---|
| `v0.1.3` | **Tue Dec 2** (gate night Dec 2) | Clean: hygiene, hardening, build/CI, golden references. No regression |
| `v0.2.0` | **Thu Dec 11** (gate night Dec 10) | **Your features:** AutoPack · AutoCut · universal IR (any model) · all gfx906 cards (+ MI100 code) · advisor · UI · installer/setup · Windows client · docking API |
| `v0.3.0` | **Fri Dec 18** | Everything else, code-complete: XGMI, speculation stack, VJQ3/2, MonoMoE, AutoCut v2, Live USB, Vulkan/Windows, PP |
| `v1.0-rc` | **Mon Dec 21** | 552B-class capacity mode, disaggregated prefill, `libvegajet-kfd`, SDK freeze |

**Three weeks from start to v1.0-rc.** Hardware-gated items (MI100, XGMI bridge, Radeon VII on Windows, RoCE NICs, gfx900) are code-complete by these dates. Each one becomes claimable on the board the moment its hardware is detected, and is qualified 1–3 days later.

---

## Why this is the physical limit
Two things set the floor. Neither shrinks by adding agents.

**1. The critical path (computed from the dependency graph in the CSV):**
```
VJ-100 contracts (4h) → VJ-104 owner approval (≤2h) → VJ-204 Ornith on IR, bit-exact (24h)
  → VJ-205 IR families (18h) → VJ-209 AutoCut general (10h) → VJ-222 gate (night)
= 58 agent-hours of strictly sequential work ≈ 6 working days + 1 nightly gate → Dec 10/11
```
Everything else in Phase B has slack and runs beside this chain. A delay on this chain moves v0.2.0. A delay anywhere else doesn't. The conductor always gives critical-path tasks priority 0 and its fastest agent.

**2. Rig hours (one machine, single `/dev/kfd` owner):**
| Window | Capacity | Demand at peak (Days 3–9) | Fit |
|---|---|---|---|
| Day, 08–22h, three 1-card lanes | 42 card-hours | ~40 PR smoke runs × 12 min ≈ 8 h + IR parity loops ≈ 10 h + 1-card evals (30B/gpt-oss) ≈ 8 h | ✓ ~60% used |
| Night, 22–08h, whole rig | ~9 h | 3-card qualification 1.5 h + Ornith eval or scoring ≈ 3.2 h + merge-train regression 1 h | ✓ with bisection (a full 7-point prune sweep = 11.2 h ✗) |

A **second test box** (1× MI50 in a used workstation, ~$500) adds ~14 card-hours/day plus a second night queue. It's the cheapest way to buy schedule slack.

## The 12 efficiency rules (waste removed vs. v3)
1. **Don't hand-refactor what the IR replaces.** `ornith_gpu.cpp` is frozen as the legacy **oracle** for parity, not split by hand. Saves ~2 days of Codex work, and the merge conflicts with the IR lane that would follow.
2. **Every rig-free lane starts on Day 1:** vj-eval harness, advisor/catalog, web UI, installer/packaging, docs, CI. They don't wait for Phase A.
3. **Golden references once (night of Day 1):** logits dumps, parity vectors, perf baselines and `hw_profile` are cached. Most checks compare against files, not the rig.
4. **CPU reference tests** for packing, sharding, planning and IR lowering run in GitHub Actions without a GPU. The rig is only for perf and bit-exact parity.
5. **One planner, three consumers:** AutoPack, AutoCut and `vegajet fit` share one solver (VJ-200), so it's written and tested once.
6. **Prune curves by bisection:** 3 screening runs (100 items) + 1 full run per model, not a 7-point sweep, so 3.2 h instead of 11.2 h on Ornith. Small models run on 1-card lanes by day.
7. **Pull, don't push:** agents claim the highest-priority ready task that matches their capabilities from the git board (`tools/board.py`). Nobody waits for a human to hand out work.
8. **Continuous merge queue instead of timed trains:** every green, reviewed PR merges right away. The nightly whole-rig run gates the day, and a regression is bisected and **auto-reverted** by the conductor.
9. **One blocking human step:** approving the contracts (Day 1 by 14:00). Everything else that needs you is asynchronous (morning report, release approvals).
10. **Small units:** ≤ 1 day and ≤ 600 changed lines per task. The conductor splits anything bigger, so leases stay short and handoffs are cheap.
11. **Leases instead of trust:** a claimed task has a 90-min lease renewed by heartbeat. An agent that hits its usage window simply stops renewing, and another agent picks the task up with the handoff note.
12. **Your order is priorities, not idle time:** Phase A/B tasks always rank first. Phase C/D tasks are claimable from Day 3 but are only picked when no A/B task matches an agent's capabilities. No capacity sits idle, and your features never wait.

## Phase plan (day numbers = December dates)
**Phase A, clean (Day 1–2):** contracts (Claude, by noon) · your approval (by 14:00) · repo map (Gemini A) · hygiene + CMake/CI/CPU-test harness (OpenCode) · config/errors (Codex) · T-25/AQL/ELF hardening (Claude) · doctor + API keys (OpenCode) · freeze oracle + flag-merge staged code (Codex) · golden references (night 1) · **gate night 2 → v0.1.3**.

**Phase B, your features (Day 1–10, gate night 10):**
| Lane | Days | Critical? |
|---|---|---|
| Universal IR: Ornith parity → families | 2–9 | **Yes** |
| AutoCut: solver 3–4 · CPU cold path 3–8 · scoring/bisection nights 4–6 · general 9–10 | 3–10 | **Yes (final step)** |
| Shared planner → AutoPack + `.vjpack` | 2–5 | slack 4 d |
| vj-eval harness → reference runs | 1–4 | feeds AutoCut |
| gfx906 profiles · USERPTR · gfx908 port · qualify tooling | 2–10 | slack |
| Advisor + catalog · web UI · Windows client · docking API | 1–9 | slack |
| Installer · setup wizard · doctor --fix · bench · errors · docs | 1–10 | slack |

**Phase C, everything else (code from Day 3 as capacity allows, focus Day 11–18):** SuffixDecoding (from Day 3, no IR dependency) · XGMI code (Day 5) · Live USB (Day 5) · Vulkan backend (Day 6) · VJQ3/2 (Day 8) · MonoMoE, SlimSpec/DSpark/AcceptMoE, AutoCut v2 (Day 11) · PP over 10GbE (Day 12) → **v0.3.0 Day 18**.

**Phase D (Day 15–21):** 552B-class capacity mode, RoCE (when NICs arrive), disaggregated prefill + radix cache, `libvegajet-kfd` + SDK freeze → **v1.0-rc Day 21**. RL rollout / QLoRA / DiT / HPC start right after.

## Capacity check (agent-hours from the CSV vs. available)
| Vendor | Planned agent-hours | Sessions | Available over 21 days at ~8 productive h/session/day | Load |
|---|---|---|---|---|
| Codex | 193 | 2 workers | ~336 | 57% |
| Claude | 143 + conductor | 1 worker + 1 conductor (shared quota) | ~168 worker | 85% (watch) |
| Gemini (A + B) | 130 | 2 workers | ~336 | 39% |
| OpenCode | 86 | 1 worker | ~168 | 51% |

Claude is the tightest. If its usage window bites, the board moves Claude-preferred systems tasks to Codex automatically: both carry `systems` capability, and preference only affects ranking.

## What can still slip, and the automatic response
| Slip | Detected by | Response |
|---|---|---|
| IR parity drags past Day 6 | board: VJ-204 lease renewals with no PR | Conductor puts a second Codex session on a split sub-task (per-pass PRs); AutoCut general can ship on the legacy path for Ornith only, with the IR follow-up in v0.2.1 |
| Nightly regression | gate report | Bisect + auto-revert before 08:00 |
| Hardware late | `vegajet doctor` sees no new device | Item stays "code-complete"; release notes say so |
| Agent stuck | lease expiry | Another agent reclaims with the handoff note |
| Rig saturated | queue wait > 45 min | Defer P3/P4 jobs to the night; buy the second box |
