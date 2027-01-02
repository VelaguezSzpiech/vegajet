---
name: ds41-iq1m-engine
description: Custom VegaJet engine for DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_M with RAM offload, started 2026-12-23 - owner's requirements, locations, lanes
metadata:
  type: project
---

Started 2026-12-23. The owner wants a smarter DeepSeek beside the fast pruned one: ISTA GSQ-RCO IQ1_M of 1214, all 384 experts, part of them in RAM, full context (1M), DFly2 draft head.
Owner's words: [quote removed] VegaJet; Strata's RAM-offload tricks may be used as ideas, but do not simply run Strata.

- Brief and state: `/srv/dev/projects/ds41-iq1m/COMMON.md` (last UPDATE counts); lanes main (Claude), neon (agy1), astra (pi), Iron Rule required.
- Weights: `/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m/`, to be moved to `/srv/ai/models/deepseek/` after checksum verification.

Owner, 2026-12-23: Neon and Astra must prove every gain with the Iron Rule first. Enforced by `gate/merge_gate.py` in the project (no proof, no merge).

Owner, 2026-12-23: free VRAM for more experts with every trick, but long-context recall must stay fully intact (no lower cache precision).

State 2026-12-23 14:50: all 38 model kernels verified on the cards (synthetic weights); RAM fetch 27-30 GB/s; weights verified, real model loads in 122 s and checks out (UPDATE 19), no real-weight token yet; forecast ~82 tok/s raw, unmeasured. See COMMON.md UPDATE 7-19.


**Why:** quality first, RAM offload is the price; the fast daily engine `vegajet-ds41` stays untouched.
**How to apply:** coordinator merges; lanes run the cards themselves through card.sh since 2026-12-24. Related: [[qwen4-race]], [[m5n-port]].

**Iron Rule (2026-12-23):** the project copy `gate/math_engine` has its own RAM model for `ds41_iq1m_tp3` (`iron-rule ram | ram-prove | ram-replay`, rebuilt by `meta/build_iron_spec.py`). Older proofs used another model and are invalid. It gives upper bounds until a whole step is measured.
**Why:** the user asked for a rule for this exact model that calculates RAM offload accurately.
**How to apply:** quote speeds as bounds; the earlier 82 tok/s forecast is not supported.

**State 2026-12-23 evening:** real model correct on the cards (T1 accepted), 26.1 ms per token (~38 tok/s) from 1000 tokens of context on (kernel set hs42), FP32, no draft. Index selection at 1M solved (144 -> 5.8 ms per token, exact). Open: HC part on rank 0, FFN kernels, DFly2 draft, 1M recall test, server. First card reaches the 82 C junction stop in long full-speed runs. Neon (agy1) needs a new Google login by the user. Details: `COMMON.md` UPDATE 28f.

**State 2026-12-24:** the model is now IQ1_S (all experts), goal 200 tok/s on code with the DSpark draft (`PLAN-200.md`); raw goal 70-80 tok/s without draft (user, 2026-12-24); raw 46 tok/s MEASURED. The user wants ONE session only: the coordinator session took over the former iq1s session's work (`iq1s/HANDOFF.md`). Ten lanes, state in `COMMON.md` (last UPDATE counts). All commits local, nothing pushed.

**State 2026-12-24 19:05:** one row (no draft) 15.0 ms = 66 tok/s, six rows 42.9 ms, position 16, exact check passes (`VJ_IQ_EXACT=1`; build and run with `main/work/step/build.sh` and `run.sh`). At 17:50 it was 19.7 ms. COMMON.md UPDATE 59-64 has the budget per part.


**Reboot 2026-12-24 evening:** resume from `/srv/dev/projects/ds41-iq1m/HANDOFF-REBOOT.md`; overnight mode rules are in COMMON.md UPDATE 70.

**Goal set by the user with /goal, 2026-12-24 23:46:** at least 150 tok/s raw decode, at least 170 on prose with drafts, 1,000 tok/s prefill; keep using and improving the Iron Rule in a loop with MRI in subagents. Time budget and owners: `/srv/dev/projects/ds41-iq1m/GOAL.md`. Report only measured values as reached.
