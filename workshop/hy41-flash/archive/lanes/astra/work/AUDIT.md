# One raw token — independent check

Units below: µs per token unless specified. Sources: run names refer to `draft2/work/cards/*.log`; MRI = `mri/config.json` and `mri_parts.csv`; layout = `core/hy41_layout.hpp`. Estimates are not additive or promises.

**MEASURED — two1, English NEW, entries 1 and 5:** exact arm 6938.7 / 6942.1 token to token, 6927.4 / 6930.3 on cards. **DERIVED:** outside the card median only 11.3 / 11.8; do not optimize the hundreds of µs reported waiting for Engram as if they were idle GPU time. **MEASURED — far1, NOTES:** 7194 at position 1200.

**MEASURED — next1, current exact arm:** nx-attn 6852 / 6866 versus n-ring-sp 6900 / 6884. **DERIVED — `audit.py trace8.log 6873`, n-ring-sp, before next1.** Stamped sums by fixed rank 7621 / 7616 / 7613. Slowest separately at every part gives 7782: **165 phantom µs** versus mean. Across 484 launches the residual to tail2 entry 4 NEW card median is 1.54/launch, not a measured stamp constant (different load). Mean-rank attribution after subtracting that residual:

|part|µs|part|µs|
|---|---:|---|---:|
|gate/up + expert down|1385|sites incl. head|941|
|out|877|attend + gate|891|
|split_last|659|q_b + k_b + norm|495|
|q_a + kv_a|456|ffn_out|462|
|values|233|Engram incl. close|241|
|head + argmax|165|dense + start|68|

**DERIVED — `audit.py trace7.log 7168.1` (trace6 control median):** 8081 vs 7893 mean, residual 1.50/launch, split_last 790. Stamped site_ffn rank 2 minus rank 0 = +115 stamped, but window attention + out on those ranks = −88. A fast rank waits at the next exchange. The site skew isn't another independent saving. **DERIVED — engine `prof_case`, coordinator correction:** only the LAST entry gets stamps. Trace7 stamps the old control, not the experimental unstamped entry. **MEASURED — tail2 NEW:** SPREAD 6965/6967 → 6899/6900, loop plus SPREAD 6888.

**DERIVED — layout, `audit.py`, MRI bandwidth 862 GB/s.** Rank 0 owns 30×22 + 12×11 heads; Q8 rows cost 34/32 bytes per weight. Gate and out each 768, values 128, q_b+k_b 352, q_a+kv_a 260, ffn_out 318. Split_first including shared and BF16 router about 290. Expert block sizes × format counts × 16×512×1536/256 give 490 and 286. MRI is close for these. But gate alone is 640 + **128**, not 640 + 120; no allowance for cache traffic. The sites’ 36 is a local byte floor, **not** an exchange floor. **DERIVED — plain/work/NOTES, @mix:** 79 × 3.40 = 269 just serializing the slow link; some overlaps local work. **ESTIMATE — RAW-RACE, corrected plain fit:** about 890 GB/s (dram=520), superseding 776. Add nothing: the supposed extra 1.7 was the stamp. **DERIVED — `residual.py`, trace8 less 1.5 per stamp:** fixed-rank expert totals 1382/1400/1383. **SIMULATED — `winner.log`:** IQ4_XS finalizer begins reads before all atomics issue on 7 of 24 tiles; charging the missing time explains only about 6 per step across formats.

## Ranked experiments, not gross gaps

1. **ESTIMATE 50–120 — split_last** (`ffn/work/trips2-48.log`, `proofs/astra-cells`): dispatch short sender groups by outgoing cell, shared work behind them. No extra wait. The last sender gates every rank. REFUTED: SIMULATED `cells.log` last sender 7.49 → 8.43–10.79; try overlapping receive instead.
2. **ESTIMATE 40–115 — exact Engram split** (two1, acc9): preserve the original reduction tree across partitions. **MEASURED** 115 faster with changed bits, English 3.71× nudge against limit 3. Worth decode3's work, not a win yet.
3. **ESTIMATE 35–80 — choice tail** (`vj_hy41_split_last.hip`, ffn trips2): compute probabilities in cell order, bypass the initial LDS transpose and rank compact candidates with a fixed parallel compare. Budget roughly one to two µs per layer; overlaps first proposal. SIMULATED `delayed.log`: direct registers only 0.44 per layer, below target.
4. **ESTIMATE 20–65 — code tails** (two1): select only the actual next target by layer rather than issue both. **MEASURED** 66 between the Engram lists, not transferable wholesale to the exact arm. Check the effective pack after filtering, not the text file.
5. **ESTIMATE 15–50 — site sender start** (plain/work/NOTES, site_duo): prioritize relay senders and stage partial reads before any dependent arithmetic. REFUTED: SIMULATED `site1.log`, moving senders first didn't improve warm issue. ESTIMATE `relay.log`: asymmetric relay 28–35 before discount.

**MEASURED vs SIMULATED — RAW-RACE / LEARNED:** join64 lost 1550 vs 254 saved in simulation; @poll1 saved nothing, so polling alone isn't established as the cause. @core2 lost 95 at long text vs about 100 predicted saved; ffn_out_t lost 54 vs 54 predicted saved. Fake addresses, omitted polling, instruction supply and code tails are distinct confounders. **ESTIMATE:** another isolated ffn_out schedule sweep or shrinking noncritical shared code is poor use of time; the already built small loop is useful as a diagnostic, not a forecast. Multirow work cannot win this raw race but matters for drafted speed.
