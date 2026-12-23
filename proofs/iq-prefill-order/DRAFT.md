# B6 after prefill: blocked speed claim, not an enabled draft

**DISPROVED** by both `ram-prove --model ds41_iq1m_tp3 --proposal draft40-{code,prose}-proposal.json` (run separately in astra/work): rows differ, accepted tokens must be measured. No acceptance knob or licence to equate evaluated and committed rows. Do not start a speed implementation without acceptance on this quant and a ruling on how to price it. Raw stays the fallback. No additive claims with prefill or kernel work.

## Admission and exposure

DERIVED `ram` under UPDATE 27b. At the smallest permitted uniform target count 273 (272 exceeds immovable RAM by 218955776 B), fully resident FP4 B6 would consume up to 34503252224 B/card, Q2 up to 33370790144 B (cap 32427003084). Even DSpark 44 MXFP4 experts per stage alone requires 2481684480 B total before dense; available at 273 is 2352765796 B total. No full-resident path. Don't reduce target recall or permanently borrow context.

A feasible *card budget* to test, not yet host admission: 274 target hot/layer, remove lowest pooled fit count from each 275 set (larger id first on ties). Keep B6 dense resident, stream exactly the routed **top three** FP4 experts per each of six slots per stage, at most 18 distinct, same all ranks. Compact remap per layer and reserve 18 largest shards/rank reused only after all readers finish. From Store::bytes FP4 less 128 times each of three expert strides, plus 5373952 scratch + 61440 seed bytes and 18*3*5120*max_inter/64*34 (max_inter=768/896/768): extra [473923584,496902144,405962752] B. `ram` totals [32377252096,31917639936,32309291264], target pinned 32906649600 before chunk slack. Confirm allocator, code and slack in actual dry run. Keep 7219445760 B draft expert images separately in ordinary CPU storage, **never** GPU userptr. Explicit host copies to driver-owned staging, serialized ownership with target, no disk decoding; reject below 10 GiB available, any swap, eviction or unavailable protected bounce capacity. This is not a request for a larger pinned store.

All-distinct transfer scenario: rank 1 receives 18*3*5120*(768+768+896)*34/64 bytes, 49.89 ms at 7.16 GB/s even with parallel links. CPU-to-stage read/write plus SDMA reads are 3*18*3*3*5120*2304*34/64 B across host memory: 66.21 ms even at 46 GB/s, not additive to PCIe. Measure actual unions by layer; do not assume top-3*6 all distinct or free. B6 MoE-only DERIVED 0.866 ms from coordinator b6.log; missing dense, 6-way state exchanges, seed, correction, successive LM heads, queue waits and packet preparation. The gate clamps **only from above** at 10 and up on both sides, as in vj_dfly2_tiles and w11. Q2 not justified by synthetic cosine or a single changed argmax.

## UPDATE 28e: DFly2 plan against 20 ms RAW (supersedes 29.6 ms sensitivity below)

**Do not enable streaming all 18 FP4 experts per stage.** Even before paying for the missing draft kernels it loses against 20 ms. Depth d proposes d tokens but the bidirectional B6 body always computes all six slots. Verification consumes d+1 inputs, advancing by 1+length of the matching prefix. No double-counting bonus logits. For a fixed placement the decision is min over d of (check + body + heads through d + transfer + rollback)/commits, with depth zero the raw path. Do not mix placement changes into an online choice: charge the raw miss penalty of the smaller resident set even when abstaining.

MEASURED inputs: w11_dfly2/data/accept_gen.pt bidir greedy hit matrix on historical generated continuations (not IQ1_M 1214); t26/split26 test-code and test-prose target routes, 1200 each. DERIVED offline replay `astra/work/price47.py` with `price40.py` configs: within each sequence take the cumulative product of the five hit indicators at the current anchor, advance by 1+min(d,sum(product)), and restart only at document boundaries, as in w11 accept.py. Depth five control reproduces accept_gen.json walk values 4.0105 and 2.2490 exactly to printed precision. No fitted acceptance curve. Results conditional on that historical sample, not a measured gain or permission to run.

Use `ram --model ds41_iq1m_tp3 --config budget47-{domain}{depth}.json`. At 275 target experts raw, counts outside the set 6232/288000 and 13444/288000. Set one common overhead per domain for the 20 ms scenario: 642.7+(20-raw_ms)*25 = 367.630 and 322.592 us/layer; the same number per check, optimistic as row compute is not priced. The 274-hot staged layout above costs 20.0144/20.0510 ms for M1, i.e. +14.4/+51.0 us per raw input due to moving 40 experts. For each d use the actual fraction of distinct experts outside that set in nonoverlapping M=d+1 target windows, not the M1 fraction (at d4: 2.7404/5.8591%). `ram` models reuse within the window imperfectly, no rejected-tail distribution or long-context index. No speed proof from changing rows (`ram-prove` refuses it).

DERIVED pairs code/prose, ms. Budget = 20*commits - check - 0.866; last column = (check + 0.866 + 66.21)/commits with all distinct. Omits dense, seed, correction, heads, exchanges, queue and rollback, so even meeting budget is necessary not sufficient.

|d|walk accepted / checks (code; prose)|commits|check|remaining budget|ms/commit|
|--:|--|--|--|--|--|
|1|353/411; 437/721|1.859/1.606|22.348/24.233|13.964/7.023|48.11/56.85|
|2|474/289; 560/602|2.640/1.930|24.619/28.231|27.317/9.508|34.73/49.38|
|3|526/241; 602/560|3.183/2.075|26.742/32.046|36.044/8.588|29.48/47.77|
|4|554/211; 631/537|3.626/2.175|28.814/35.746|42.832/6.889|26.45/47.27|

DERIVED to break even with host staging, code d4 must average **under 11.65** misses/stage (18*42.832/66.21); prose d2 **under 2.59**, below even the three distinct experts required for one slot without caching. Even counting PCIe alone, all-distinct d4 code is 21.95 ms/commit. Next decision requires measured B6 expert unions and cache-hit counts per walk on this exact quant, not just marginal histograms. Keep the 18 slots per stage workspace keyed by layer+expert only while still valid; never assume persistence across a different layer reusing the bytes. Compare a static hot subset or DSpark only after reserving those additional bytes with `ram` and confirming host admission. No pruned target. Off until costs and actual acceptance beat 20 ms on held-out traces. See gate limit and rollback requirements above/below.

**First union sanity check, not acceptance:** MEASURED `ram_t1_dfly.py` fp4 2,4,7 on real20/base, using W11 on 8 target tokens with the exact GGUF embedding/head, global and paired window states: distinct expert counts [8,8,4], [8,10,5], [8,9,5], respectively. Thus the all-distinct case is not typical of these three short examples. DERIVED no-cache staging floor for these actual unions = total distinct * 3 * (3*5120*2304*34/64) / 46e6 ms = 24.52, 28.20, 26.97 ms. Do not mix these with historical walks: two of three first proposals here disagree with greedy, and the final one is at the last available position. Need joint walks and route measurements on the same long target sequences before deciding, with target misses and actual head timings.

## Historical 29.6 ms sensitivity, not a forecast of deployed speed

MEASURED target route inputs t26/long26 held-out sequences. Split contiguous 1200 rows into nonoverlapping M=2..6 checks, price the actual cold/total distinct fraction at 274 with `ram` rows=M. These are true target continuations, not rejected prefixes. DERIVED ms/check at one common 642.7 us/layer overhead, ignoring extra row arithmetic:

|M|code|prose|minimum commits to beat 29.6 ms raw in PCIe-only scenario, code/prose|
|--:|--:|--:|--:|
|2|33.351|37.037|2.84/2.97|
|3|35.622|41.035|2.92/3.10|
|4|37.745|44.850|2.99/3.23|
|5|39.817|48.550|3.06/3.36|
|6|41.849|52.191|3.13/3.48|

Threshold = (check + 49.89 + 0.866)/29.6. M6 miss fractions 4941/174133 and 10481/174915. The miss model treats rows as independent; read the byte discrepancy in PREFILL.md. W11 `accept_gen.json` historical measured walk 4.0105/2.249 commits would give 23.09/45.78 ms per commit at those incomplete costs. With 66.21 ms DDR floor instead, code leaves only 9.79 ms for **all** omitted costs. Those walk counts are NOT acceptance on this target. Only 1/3 first FP4 proposals hit on our short matched-CPU anchors, no valid long-prefix walks. Measure disjoint code and prose, greedy and sampling separately, first proposal then complete prefix walk, KLD and accepted tokens/wall time including all misses, retries and final bonus exactly once. Require held-out superiority to raw at the same context and placement before changing depth. Charge the extra copy of each unique target miss to the first depth requiring it; B6 body costs six slots even at depth one. Compare DSpark 1214 on the identical accounting, not an assumed acceptance.

## Correctness prerequisites

* Bind the host RamRollback owner to the actual engine (no friend today), capture pre-row frames, refuse overlapping route calibration. Journal host history, Engram, step and normalized hidden, overwritten 528 B windows on every layer/rank, partial value/gate compressor pair and written counts. Reserve through end BEFORE any write. Keep rejected append tails inaccessible, never lend their pages back early.
* Paired device rewind after full TP/SDMA drain: restore each overwritten ring row, truncate latent and replica index cursors, restore selector snapshots at accepted position including L20 list, invalidate compact workspace and recompute it before consumers, reset HC peer edge, status and position cursor. Stage speculative logits, RNG and history; commit exactly through the first mismatch and never expose rejected state to B6. Test every accepted prefix length 0..6 at odd pools, 128 wrap, 512/513, compact/split thresholds, loan edges and full capacity against fresh replay.
* B6 capture committed source 20 with layers 28/32/36 selectors and windows only. Seed from previous normalized hidden and exact anchor/mask embeddings. Verify corrections against w11 CPU first. M1 serial checks are correctness-only; use FP32 batch prefill with all logits, no implicit Q8. Guarded coordinator measurements needed before any throughput path.
