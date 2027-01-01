# Inputs four tokens ahead in the prompt tile
The tile product with 16 tokens per group multiplies a pair of tokens while the inputs of the next ones are read into scalar registers. With 2 tokens
ahead the groups still wait for them; with 4 (VJ_TG_DB_HALF=4) they wait less. About 97 scalar registers, no spills.
1. Dense Q5_K of attention (q5k_*_w4): built, but shared unpacking (iq-tile-share64) replaces it. No claim.
2. The 16-row jobs of the joined gate/up of the routed experts (Q1_0, IQ1_S, IQ2_XS), only together with the joined launches.
Same launches, same products, same order of sums: bit-equal on real weights, work/h4/same.log (modules of pre34 and pre35, published simulator).
Addresses, arguments and every launch: work/scr/ends-bounds37.log, modes 12 and 13.
The joined gate/up has no trace of
its own: traced time of the five old launches times the simulated share of the joined one; run side1 confirmed 116.6 of 124.8 ms of that change.
No claim for IQ2_XS. Not taken: Q8_0 (no gain), BF16 (8 tokens per group is better).
Off by default, switch bit 0x200. Refuted: any difference, or a paired range that contains 0.
