# Brief B2 — vj-eval (Gemini B lead, Claude review · Days 1–4)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/autocut.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** measure "intelligence" so AutoCut and new quants can claim numbers honestly.

- `tools/vj-eval/`: runs against any `/v1` endpoint (so it also benchmarks llama.cpp for comparison).
- Metrics: mean/p99 **KLD** vs a reference logits dump on a fixed calibration set; **mini-suite** of 6 tasks (code, math, reasoning, instruction-following, multilingual, long-context retrieval), ~300 items each, deterministic decoding, fixed seeds.
- Output JSON + markdown: overall % of reference, **per-task deltas**, confidence intervals.
- Reference runs: Ornith-122B + two open MoEs (e.g. Qwen3-30B-A3B, gpt-oss-120b) at unpruned/Q8 where they fit.

**Acceptance:** reruns agree within ±0.3 pt; a full run fits in one night on 3× MI50; the report format is consumed by AutoCut (`q(p)` curves).
**Rig:** reference runs night 3–4 (Ornith) + 1-card lanes by day (small models). Add a 100-item **screening mode**: AutoCut bisection uses it.
