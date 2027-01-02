# Trials of lane plain
1. REFUTED ON THE CPU, 12-25 10:37: weights of the next launch in the L2 before it starts. Private copy of the simulator of 10:06 with an L2 that outlives a launch, real argument
   blocks of card 0, layers 14 and 9 (plain/src/tools/hy41_plain_sim.py). My hand estimate was 2.6-3.0 us per place, 260-520 us per step. DERIVED, whole 3.5 MB there in time, best placement:
   q_a+kv_a 12.22 -> 11.94, split_first2 11.17 -> 11.59 (slower), q_b 9.58 -> 6.37, k_b 5.77 -> 4.89, values 6.93 -> 5.21, out 22.26 -> 21.64, attend+gate 24.93 -> 24.55, ffn_out 11.61 -> 10.86.
   At most about 200 us per step if ALL bytes arrive in time, and half of that sits in q_b and k_b, which +lin has already merged. Cause: these launches are bound by the
   depth of their own chain (arguments, x, records one after the other), not by memory. Lesson: bytes / bandwidth differences are no forecast for a launch below 12 us.
2. REFUTED IN THIS FORM ON THE CPU, 12-25 11:47: "ahead" with FIVE vectors beside the FFN site (four old streams + own partial, whole router and routed_down, 8.2 MB, one read).
   Products alone, official simulator a890e46bd983, real weights of layer 14, 32 KB group memory as the site forces (2 groups a unit):
   first form 32 us (three waves of four, a fold per row), depth 2 or 4 rows the same; second form 23.8 us (four waves, 12 columns a lane, a fold per 4 rows, 103 groups). Exact: relL2 <= 1.1e-7.
   Needed: about 12 us, because the site beside it takes 14.1 (MEASURED) and the cells still have to travel. Joined it would replace 27.5 us by 24 or more and make the choice wait longer: no gain (DERIVED).
   Hand estimate was 13. Cause: dram, latency or arithmetic made free one at a time change little (19.97 to 25.6); 39 % of the arithmetic slots used, two waves a SIMD at most.
   LESSON 1: lane exchanges (dpp, swizzle) never inside a condition or ?: , switched-off lanes hand over old registers (relL2 1e3). LESSON 2: card.launch has dry=True, stores are thrown away; pass dry=False to check values.
3. REFUTED ON THE CPU, 12-25 13:4x: form B (own partial Q over all rows beside the site; old streams P for one card's third earlier). Simulator 3d90b9a1ce3b, real weights, exact (relL2 <= 1.1e-7).
   Q, 8.2 MB, 103 groups with 32 KB: 15.6 us (4 rows in flight), 16.1 (8 rows). P, 2.9 MB, four vectors: 12.6 us (20 rows a group), 11.4 (12), 12.2 (8). Limit set beforehand for Q: 12 us.
   Limits of the model taken away one at a time, Q: L2 bandwidth 14.1, all channels even 13.5, arithmetic 15.4, memory latency 16.0, all memory 7.8. Cause: 12 columns a lane move 27 MB through L1 for 8.3 MB of weights
   and every group fetches the vectors again; the site leaves only 120 places. Best case was 34.7 -> about 25 + 4 us a layer, on kernels that would first have to be 25 % faster. Second miss on "ahead": dropped.
4. NOT POSSIBLE AS ORDERED: "gap between launches, 212 us, described queue only". The 212 us are 530 x 0.4 us of PM4 command programs (plain2-launch-gap, ESTIMATE). A described queue can only let launches without
   barrier overlap (never measured); the gap between dependent launches stays 0.80 to 0.96 us. Without PM4 its value is 0 unless an independent pair is found that does not fit in one launch.
5. HANDED TO SYNTH, 12-25 13:12: rows of Engram layer 1 from RAM (@ram, commit 91e7b314, proof plain-row-ram). CPU: 128000 rows equal the source, 3.3 us instead of a wait of 163 us (MEASURED on the CPU / real26a). Forecast -60 us, not measured on the cards.
