# Remove a complete pass, not an instruction

MEASURED `real3` last logits only, S302: at 128 rows experts 275.4 ms, total 477.0; at 1200 experts 1635 ms, total 3317.5. Both zero cold copies. No previous comparison on the same input at 512 and 1024. `needleB` measured different text and head work. `block4q1` disproved a shorter serial loop without reducing work. Here one complete set of per-expert tails, dispatches and host turnarounds goes away, without introducing any new GPU kernel. Same buffer capacity 1024 and same input in both arms. Never change routing or fold order.

DERIVED fit `E=n*r+passes*f`: f=(1200*275.4−128*1635)/(1200−3*128)=148.53 ms per pass. Conditional opportunity 742.65 us per six amortized prompt inputs; charge only 740 us to experts (40 x 18.5). No credit for the other stages. Gate blocks are corresponding product proxies; the RAM model is only used to price this delta. An expert shared by the first two tiles may have fewer padded slots and wider jobs; actual routing, unequal occupancy and extra index work can erase this. The target is 1200 ms, not an assertion that this change alone reaches it.

Compare both shapes in one session, reset between arms. Compare choices and window in untimed diagnostics, reject any final logit bit mismatch, report only last-logit wall medians for the measured runs. No scalar parity claim or promotion while why10 is open.

## Result — width14, a871f8ac

`width12` stopped at router scores before timing. The merged loader repacks Q8_0 and Q5_K; stale raw offsets read nonfinite half scales. CPU reproduction on real layer 0: 48,416/71,936 affected values respectively in 1,048,576 per format. Corrected offsets matched every sampled decoded FP32 value. Packed GEMMs and holder span support were common to both arms in the retry.

MEASURED `cards/width14.log`, S302 TP3 shared load, fit-code 1200, four alternating pairs after two diagnostic passes. Last-logit-only median at 512: 3299.24 ms (p25–p75 3297.15–3303.65), 363.72 input tokens/s. At 1024: 3181.63 ms (3180.43–3192.41), 377.16 tokens/s. Final logits bit-equal throughout; diagnostic windows, compressed KV and keys, expert IDs and index picks equal between widths. Peak junction 78 C, memory 60 C, evicted_ms zero on all ranks.

DERIVED 117.61 ms saved per prompt = 588.05 us per six inputs versus 740 forecast. Correct the fixed-cost estimate: expert median 1624.85 → 1541.17 ms, only 83.68 ms per removed pass (56% of the two-point fit); total saving includes router and prepare. Do not extrapolate that fixed cost to another prompt or to a change in kernel math. This does not resolve scalar parity or prove end-to-end generation.
