# Brief A0 — Contracts (Claude · Day 1)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/autopack.hpp`, `include/vegajet/autocut.hpp`, `include/vegajet/ir.hpp`, `include/vegajet/transport.hpp`, `include/vegajet/error.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** freeze the interfaces every Phase B lane codes against, so 5 agents can build in parallel without colliding.

**Write `docs/CONTRACTS.md` + headers under `include/vegajet/`:**
- `HwProfile`: per-card unique_id, sku, isa (gfx906/gfx908/gfx900), n_cu, vram_bytes, measured_bw, bar0_size, xgmi_links, ecc_supported, pcie gen/width.
- `Plan`: per-tensor format, per-rank shard ranges, KV budget, offload set (expert ids → host), predicted tok/s + quality, `explain()` text.
- `PackFormat`: `.vjpack` manifest schema (see `specs/AUTOPACK.md`).
- `ModelGraph` / IR op set (~15 ops) + the registration hook for new ops.
- `OffloadBackend`: submit hidden state for (layer, expert set) → future result. Implemented by CPU activation-shipping, stubbed for NVMe/Engram.
- `Transport`: allreduce/allgather over {none, BAR0 P2P, SDMA, USERPTR staging, XGMI}.
- REST: `/v1/*` (OpenAI + Anthropic) and `/vj/v1/{plan,fit,metrics,hot-swap,logprobs}`. OpenAPI stub.
- `CODEOWNERS` mapping lanes → paths.

**Acceptance:** headers compile; each lane brief references the exact header it implements; **the owner approves the PR by end of Day 1**.
