# Brief B4 — AutoCut (Claude lead, Codex support · Days 3–10 · final critical-path step)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/autocut.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Spec:** `specs/AUTOCUT.md`. **Contracts:** `Plan`, `OffloadBackend`. **Owned:** `core/autocut/**`, `core/offload/**`, `cli/score.cpp`.

1. `vegajet score` → `.vjscore`: router frequency + gate mass per expert, RAZOR-style score (verify the paper first; REAP-style fallback), traffic-skew curve `T(c)`, and measured `q(p)` via vj-eval **by bisection**: 3 screening runs (100 items) to locate the 98% crossing, then 1 full confirm run. Not a 7-point sweep (11.2 h vs 3.2 h on Ornith).
2. Online solver (port from `vegajet_plan.py`) with the per-layer sync term and the **refusal/explain** output.
3. Cold-expert CPU path: fixed pinned ring, NUMA-pinned threads, AVX2/AVX-512 unpack of VJ formats, SDMA return, overlapped with GPU hot experts.
4. Capacity mode (opt-in) for > 15% pruning.

**Acceptance:** on ≥ 2 MoE models measured vj-eval is within 0.5 pt of prediction and measured tok/s within ±10%, at two RAM bandwidths (emulate with `numactl` / channel-restricted memory); refusal fires on an infeasible rig; the 98% floor is enforced from **measured** curves only.
**Rig:** nightly scoring nights 4–6; CPU-path benches on 1-card lane.
