# Wave 1 (user's plan pasted 25 Dec 2026, about 22:40; checked against the trace of comb2, 1,200 tokens)
Goal of the plan: one row <= 6.3 ms, six rows <= 12 ms, lossless, max 3 workers, disjoint files, stop when a wave brings < 0.25 ms. Priority chosen by the coordinator: passes with 2 to 6 rows (drafts).
| area | six rows, path | weights read once | multiply-adds alone (3,840 x 1.725 GHz) | owner |
|---|---|---|---|---|
| dense Q5_K (o_a/o_b, q_b, shared) | 3,841 + 2,163 + 1,684 us | 1,664 us | 1,846 us | clprefill |
| routed experts (gu_*, down_*) | 5,943 + 4,329 us | 1,374 + 841 us | 1,710 + 855 us | clrace3 |
| attention core csa_m6_t3 (1M: 5,598), later the 1M index | 3,755 us | - | - | clctx |
Checked and different from the plan (DERIVED unless marked):
- Dense kernels do NOT read the weights once per row: six readings alone would take 4,931 us for o_a/o_b, MEASURED 3,841. The time is arithmetic and unpacking; the plan's targets (1.1 / 0.6 / 0.5 ms) are 83 to 86 % of the peak multiply-add rate with free unpacking.
- Sync: all launches started as early as their data allow = 11.07 instead of 11.84 ms (one row) and 30.72 instead of 31.76 (six). Not 2.2 to 2.6 and 4.0 to 4.8. The sends are the link: 122,880 B at 6.85 GB/s = 17.9 us, MEASURED 21.5 (card 1, x8); 9.5 against 12.2 (card 2). P2P uses the same link. Not a wave of its own.
- down_m6_iq1s in layers 23, 31, 32: MEASURED 34 against 21 us, 39 us per step in total. Take it along, no run of its own.
- Front of card 0 cut in three, posts fused, p8: DEAD_ENDS.md. rocprofv3: our programs use their own KFD runtime, not ROCr, so it is not expected to see them (INFERENCE).
- Drafts: 191 tokens in 93 steps, 40 of them one row, then 9/20/12/8/4 with 2 to 6 rows (long3_m12k). With the plan's own wave 2 times that mix gives about 184 tok/s, not 210 to 280; six rows 8 ms faster and one row the same: about 104 (DERIVED, draft counted as 3 ms).
Rules: gate as it is (1 ms per pass, proof, one card alone first), bit-equal, base/new/base in one load, constants by script not by hand, DEAD_ENDS.md after every failure. No 8-bit math in decode.

## Briefs (sent 22:39 and again after the interruption at 22:4x; one area per worker, nobody else touches these kernels)
clprefill, dense Q5_K for 2 to 6 rows (dense_q5k_m6, dense_q5k_gu_m6, mixpair_m6_q5): split today's time (unpacking, multiply-adds, local memory, start and tail); two or three really different designs; say why they do not fall into the hole of p8 (simulator 31.7, card 53.6 us).
clrace3, routed experts for 2 to 6 rows (gu_m6_iq1s, gu_flat_q1_0, gu_m6_iq2xs, down_rows_iq1s, down_m6_*, down_flat_*): first (1) different experts and rows per expert in real draft passes at 2, 3, 4, 6 rows, (2) is each expert unpacked once for all its rows, and why does gu_m6_iq1s (244 us a layer) take 3 times gu_flat_q1_0 (77) for 1.4 times the bytes; is the flat form open to IQ1_S (gu_flat_iq1s: 89 us in one layer)?
clctx, attention core for 2 to 6 rows (csa_m6_t3), then the 1M index: first what six rows share and what is done again per row, and why 1M costs 1.8 ms more; say how your check would have found the wrong values of csaquad and csasix before the card.
All: 3 rows count as much as 6. Bit-equal to today for 1 to 6 rows. Constants by a script. Proof with forecast for whole passes at 3 and 6 rows; under 1 ms per pass stop and write it into DEAD_ENDS.md. Then ONE probe on card 0 as a command for the coordinator. No card jobs of your own.
Idea from the user's paper: unpack to packed FP16 or 8-bit products. Both round differently from today = NOT lossless, so not for decode without a decision of the user. Do say in one line what they would bring.

## Rule for the state of a prompt read by tiles (user approved the kind of rule 25 Dec 22:4x; numbers fixed by the coordinator before the 64K run; PERMANENT)
Floor = mean of flip 1 and flip 2 at 4,096 words (floor_c). Keys and KV of layers 8, 14, 20: median <= 1.5 x floor, 99 % value <= 2 x floor, rows above 0.5 at most 1.0 % (largest share of a flip: 0.54 %).
| | layer 8 keys | layer 8 KV | layer 14 keys | layer 14 KV | layer 20 keys | layer 20 KV |
|---|---|---|---|---|---|---|
| median at most | 0.0545 | 0.0688 | 0.1274 | 0.1563 | 0.1296 | 0.1475 |
| 99 % at most | 0.2528 | 0.2697 | 0.4294 | 0.5160 | 0.5056 | 0.6350 |
Layer 2, the windows of layers 0 to 19 and the rule "behind word 16,384 not worse than before" keep their old limits. n20k has been seen, so it only calibrates; the 64K run (fork, 8 needles) is the test. No change after it.
