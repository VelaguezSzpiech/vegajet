# Brief B3 — Universal IR to production (Codex lead, Claude review · Days 2–9 · CRITICAL PATH)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/ir.hpp`, `include/vegajet/planner.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** any GGUF model runs without model-specific `.hip`: "plug and play any model".

Order: (1) Ornith on the IR with bit-exact parity and ≤ 1% perf loss **before anything else**; (2) dense GQA (Llama/Qwen dense); (3) pure MoE (Qwen3-MoE, gpt-oss with MXFP4 unpack); (4) MLA+MoE stub behind a flag.
Split into PRs per pass: GGUF→IR parser · fusion passes (AR→Residual→RMSNorm→Quant; QKV→QKNorm→RoPE→KVWrite; Router+Shared+GateUp→SiLU*Mul→Down) · interval-coloured workspace · 2-block VM (< 24 KiB `.text`, ≤ 64 VGPR, 0 spill).

**Acceptance:** 4 families pass a logit-cosine ≥ 0.9999 check vs reference; Ornith parity 129/129; `agent/ONBOARD_MODEL.md` lets an agent add a model by registering ops only.
**Rig:** 1-card lane daily; whole-rig parity nightly from Day 8.
