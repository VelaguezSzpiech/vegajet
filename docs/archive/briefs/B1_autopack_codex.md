# Brief B1 — AutoPack (Codex lead · Days 2–5 (shared planner VJ-200 first))

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/autopack.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Spec:** `specs/AUTOPACK.md`. **Reference model:** `tools/vegajet_plan.py` (port its planner math 1:1 first, then improve).
**Contracts:** `HwProfile`, `Plan`, `PackFormat`. **Owned paths:** `core/autopack/**`, `cli/plan.cpp`, `cli/pack.cpp`.

Steps: budget + knapsack → BW-proportional shard snapping (b=32, largest remainder) → `.vjpack` writer/reader + invalidation by card unique_id → `vegajet plan|pack|serve` wiring → default-ON calibration.

**Acceptance:** Ornith on 3× MI50 ≥ 175 tok/s with 129/129 parity; masked 2× MI50-16 config serves a 30B MoE; simulated mixed MI50+MI60 profile uses ≥ 95% of Σ BW; `.vjpack` cold start ≤ 60 s; plan vs measured ±10%.
**Rig:** 1-card smoke per PR; one nightly 3-card qualification on Day 7.
