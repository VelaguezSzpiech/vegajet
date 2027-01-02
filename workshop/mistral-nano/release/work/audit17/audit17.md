## Audit: `0a61bce..f2bb092`

**P1 — Compiler coverage partially closed.** `tools/m5n/vj_m5n_engine.cpp:1405` still dispatches `stage2` and `stage2_m` with **zero dynamic LDS** (`m5n_hsa.hpp:289`), contrary to `../work/irdyn.json:10–11`. This attention+MoE path has `o_wgs=0`, so skips GEMV. Both kernels pass the static gate even with zero declared dynamic LDS. No demonstrated corruption.

The new floor (`vj_m5n_engine.cpp:915,936`) reduces **no modeled workgroup residency**. Strict gate: 36/36 objects, zero waivers; static compiler checks: 132/132 functions.

**P2 — Closed:** duplicate stage1 export (`vj_m5n_lanes_body.hiph:13`), reservation wording (`../work/irrec.py:1–2`), and terminal-step counting (`../work/live/limit.py:21`). However, `limit.py:4,11` still misstates timing provenance; `limit.txt:15` is stale.

**MTP — Claim overstated.** `tree_limit.py:14–26` evaluates overlapping positions independently, not sequential decoding, and searches a restricted threshold grid. Draft cost counts selected depth, ignoring rejected lookahead. Moreover, `l4/mtp.log:16` includes drafting (`m5n_lane_sched.hpp:239`), so the larger-row cost model double-counts it.

**Corrected wording:** “No tested configuration reached 2×. Across 14 prompts, the three-draft oracle estimates 1.57× and 1.99 tokens/step with free incremental costs. Across 210 prose positions, the tested tree policies estimate up to 1.47×, or 1.60× with free drafts. Reaching 1.64× additionally assumes cheaper verification for rows 5–8 (`tree_limit.py:10,25`). These are estimates, not universal ceilings.”

LOCAL USE: PASS  
COMPILER GATE: QUALIFIED - static checks pass; two launch declarations remain inaccurate.  
MTP LIMIT: NOT SUPPORTED - tested policies do not establish impossibility of 2×.
