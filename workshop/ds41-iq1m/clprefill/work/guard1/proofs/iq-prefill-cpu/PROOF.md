# Batched prefill CPU path: exact vector post default + AVX2 router screen

This is a CPU-only change in the prefill loop (`core/ds41_iq1m_prefill_engine.hpp`), no kernel or memory layout changes.

1. **Vector residual post default**: The SSE2 path in `PrefillEngine::post` was already verified byte-exact by `tests/test_iq_prefill_post.cpp` and selected with `VJ_IQ_PREFILL_POST=1`. MEASURED on the same prefill path: `main/work/t43/pre2000.log` post 1298.2 us/input (scalar) vs `main/work/t50/presites.log` post 498.7 us/input (vector) -> **799.5 us/input** saved. Default is now on; `VJ_IQ_PREFILL_POST=0` is the control. No arithmetic change: same `a+b+c` and rank/stream order per element.
2. **Router AVX2 screen in prefill**: `PrefillEngine::step` called scalar `route_top_k(..., gate=scores)` per row. The existing `screen_six` AVX2 top-6/softmax screen (used for 6-row decode and already paranoia-tested) is now called per prefill row; if it returns false (nonfinite or |z|>40) the scalar path still handles that row. MEASURED CPU microbench (`astra/work/bench_router.cpp`, 10,000 rows, 384 experts, top6, bias, norm, scale 1.5): scalar 8.955 us/row vs AVX2 1.316 us/row, 0 differences on all 60,000 ids and weights. At 40 layers per input token that is **305.6 us/input** saved. Sum = **1105.1 us/input**; proof.json books 1100 us/input (40 layers x 27.5 us = 1100) against the sealed 27463.774 us baseline.
 
`ram-prove` on the sealed model only prices the whole-step delta (40 layers x 27.625 us = 1105 us) against the sealed 27463.774 us baseline; it does not model prefill. Real test: `iq_prefill_decode --no-fallback --compare` 129 real tokens at pos 0: exact logits, picks, KV, evicted_ms 0. Refuted if exactness fails or saving below 880 us/input.

## Card result (round 44, real IQ1_S, pos 0, 129 tokens, `--no-fallback --compare`)

Whole stacked batched prefill (all switches: QUERY/SITES/POST/PAIR/LEAN/WIDE/OVERLAP/Q5X4/HC8) MEASURED PASS, exact logits, all 8*512 picks per row, KV bytes equal, evicted_ms=0, peak 50/45/50 C memory, log `astra/work/cards/pre75all2.log`:
- prefill **14.61 ms/input** (was 18.77 ms/input at t50 presites before q5x4/hc8/pair fixes/default post/router screen).
- breakdown us/input: prepare 2852.5, index 18.5, attention 4903.8, router 1504.1, ffn 4599.4, post 57.7, head 563.9.
- M1 reference pass 24.32 ms/input.
- This stack includes several previously merged switch options; isolated A/B of only POST/SCREEN (`VJ_IQ_PREFILL_POST=0 VJ_IQ_PREFILL_SCREEN=0`) was queued twice and refused before starting with "card 0 VRAM not drained" (`pre75ctl.log`), so no isolated card delta. The proof's 1100 us/input forecast is therefore still a forecast for this commit alone; the stacked whole prefill improved 4.16 ms/input and remains exact.
