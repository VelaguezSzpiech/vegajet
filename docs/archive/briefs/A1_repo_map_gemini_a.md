# Brief A1 — Repo map + refactor list (Gemini A · Day 1)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/ir.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** give the refactor a factual map, read from the whole repository at once.

**Deliver `docs/archive/REPO_MAP.md`:**
1. Module graph (core/, models/, kernels/, cli/, server/, tools/) with line counts and dependencies.
2. Everything model-specific inside `models/ornith/ornith_gpu.cpp`, tagged by which future IR op or contract it becomes.
3. Inventory of staged code in sidecar tracks and Codex `universal_draft/` worktrees: what's done, what's stubbed, what conflicts with main.
4. Dead code, duplicated kernels, hardcoded rig assumptions (2×32 GB, 30.5 GiB arenas, BDFs, power values), magic numbers.
5. Test coverage holes, ranked by risk.
6. **Refactor list**: ≤ 25 PR-sized items, each with owner lane, files, risk, and "parity-sensitive yes/no".

**Rules:** read-only. No code changes. Cite file:line for every claim.
