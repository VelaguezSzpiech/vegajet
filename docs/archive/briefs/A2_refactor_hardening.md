# Brief A2 — Refactor + hardening (Codex + Claude + OpenCode · Days 1–2)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/error.hpp`, `include/vegajet/planner.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** clean, contract-shaped code with **zero behaviour change**.

| Item | Agent |
|---|---|
| **Freeze** `ornith_gpu.cpp` as the legacy parity oracle. Do **not** hand-split it: the universal IR (VJ-204) replaces it | Codex |
| Merge staged sidecar/Codex code behind feature flags (default OFF) | Codex |
| Golden references on night 1: logits dumps, parity vectors, perf baseline, hw_profile → `rig-results/golden` | Claude |
| One config system (`vegajet.toml` + env + CLI precedence), one error type + logger | Claude |
| T-25 power telemetry · AQL ring deadlock patch · ELF note parser in `load_hsaco` (assert 0 spill, ISA, VGPR/LDS caps) | Claude |
| `doctor` Linux 6.12–7.0 checks (WARN not FAIL) · API keys + bind 127.0.0.1 | Claude |
| CMake presets, clang-format/clang-tidy, test tree reorg, CI matrix (gfx906 + gfx908 build) | OpenCode |
| Hygiene: METRICS_MANIFEST.json, README counts generated, PolyForm purge, DCO bot | OpenCode |

**Gate (Day 2 nightly, whole rig):** 129/129 parity · 175.6 tok/s ±1% · 0 B spill · 0 ECC delta · CI green → owner tags `v0.1.3`.
