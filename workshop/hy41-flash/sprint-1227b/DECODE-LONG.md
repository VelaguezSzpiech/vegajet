# Session F — long writing, Hy4.1 Flash TP3, 2026-12-27

**Test the host copy index first, then the deep scan separately. Both are off by default.** Branch `hy41/s1227b-spf` from certified M3 `bab54646`, tip `af4c1461`. Offline only. No GPU measurements of the new code, no installation or change to weights, capacity, reader, guards, fans, clocks or temperature limits. Do not add forecasts or call them achieved speed.

| Order | Candidate | Decision and expected effect | Coordinator instructions |
|---|---|---|---|
| 1 | `ee34b0b3` + proof `af4c1461`, `VJ_HY41_COPY_INDEX=1` | Same suffix proposals without rescanning the entire conversation each draft round. **ESTIMATE 0.250 ms/round** on the 980K drafted follow-up. No raw effect. | [F-copy](requests/F-copy.md), [reproduce](patches/F-02-copy-index.md) |
| 2 | `f2f6a08e` + proof `47190ac1`, `VJ_HY41_SCREEN_ROWS=1` | One INT8 pass and lower histogram, independent exact refinement, 655360+ only. **ESTIMATE 0.300 ms/M4** near 980K. Raw simulated +0.046 ms saving is too small to bank. | [F-screen](requests/F-screen.md), [reproduce](patches/F-01-screen.md) |
| 3 | A-06-only `4759572e` + `38c8bc01` | Deferred. 1.295/1.298 ms stamped M4 merge at 200K/980K, ~0.386 ms forecast at 8K. Only 16 waves at M4; cannot meet the current 240-wave gate. Do not pad the grid or assume ready peer lists. | Existing [A notes](patches/A-06-only.md); not in F. |

The `F-01`…`F-04` format patches are in `patches/`. For isolated builds take 02+04 or 01+03, **not** the whole branch. IronGate passed each proof independently. Ready binaries and CPU logs under `$DEV_BULK/builds/hy41/s1227b/spf/`; offline harness, raw summaries and benchmark sources in `spf/work/`. Requests include hashes, exact client sequence, switches and rejection criteria. Roll back to full M3. The shared screen requires its own module; never turn it on with the M3 module.

## What the agent waits for

MEASURED **M3**, live Q5 1,048,576 reservation, uncensored, first fresh long answer then a drafted continuation and raw repeat. `spd/work/cards/cert-bab54646-deep.log` + `SCOREBOARD.md`. Medians are whole verify passes without stamps. Rates are generation only, not reading, cache restore, request tokenization or tool time. Follow-up ≠ first prompt. These are recall/story runs, not a long agent benchmark.

| Input | First M4 ms | Follow M1 / M2 / M3 / M4 ms | Raw repeat ms | Follow drafted / raw tok/s | Follow commits/round vs raw break-even |
|---:|---:|---|---:|---:|---:|
| 62,565 |18.212|8.952 / 12.665 / 15.681 / 18.118|8.929|104.7 / 98.4|1.684 vs 1.582|
| 196,012 |19.463|9.279 / 13.313 / 16.548 / 19.309|9.238|105.1 / 103.7|1.676 vs 1.654|
| 980,144 |23.967|10.385 / 15.487 / 19.941 / 23.814|10.344|96.3 / 96.1|1.781 vs 1.777|

DERIVED break-even = mean wall µs per drafted round / raw wall µs per token. Near 1M the follow-up does 399 tokens in 224 rounds, 108/51/24/41 at widths 1/2/3/4. The round costs 18.491 ms: 2.622 draft + 0.056 before draft + 15.028 verify + 0.785 between. **The 0.785 is not a copy timer**; pacing and other host work are in it. The raw mean is 10.403 ms/token. The first 980K answer gets 2.566 tokens/round with 207/403 M4 rounds; 130 rounds use copy instead of DFly, accepting 299/390 copied tokens. The follow-up copies 29/51 in 17 rounds. Shrinking a full M4 pass by 0.300 ms alone saves just 41×0.300/399 = 0.031 ms/token on that follow-up if everything else stays fixed. Saving 0.250 ms every round instead gives 0.140 ms/token. That is why the host test comes first.

Original ranking: the older unmerged MRI `mri/1227/{steps,passes_all,launch_lists}.csv`, first answer, card 0 only, has 3.451/7.913 ms stamped `index_scan` at 200K/980K M4 (48 scans each) vs plain pass 22.099/26.655 ms. 980K raw scan 2.021 ms stamped vs 11.739 ms plain. Do not subtract these stamps from M3 medians, sum cards, or credit M3's query/RMP/one improvements twice. The direct shared FP32 path stops at 3072 local tiles; 64K already has ~5461, 980K ~81678. Scoring every deep tile in FP32 removes the useful screen, so F shares the **bounded search**, not the winners.

## Copy proposals and DFly2.1 policy

`copy_drafts` searches from the end back to the beginning unless it finds a length-16 match. On fresh code or changing tool arguments it often scans everything. F-02 builds 65,536 bucket heads and a predecessor per preceding end for the minimum length 5. Every accepted intermediate token is inserted. Hash equality never suffices: compare token IDs, newest first for equal lengths, preserve self-overlap and exact continuation. Fall back to the original scan after 128 links. One append-only generation only, no session retention or stale branch index. Roughly 4 MiB host storage at 980K before vector growth, zero device allocation. Enabled for @copy drafts only, initial position >=60000 and >=64 remaining. Early stops can still pay the full build cost; measure first-chunk latency.

MEASURED CPU only, `spf/work/copy2.log` (g++ -O1; alternating median total including teardown and build, divided by lookup rounds). 294 code / 203 tool truth positions from `ffn/work/verify`, synthetic random earlier tokens; edit case plants a previous copy and changes every 39th token. This microbench jumps by accepted copy tokens only, not DFly. The first build took ~12–13 ms at 980K; independent products and pre-sizing brought total indexed search over the whole slice to 5.6–7.5 ms.

| Earlier tokens | Saved µs/lookup fresh code / tool | Saved µs/lookup edited code / tool |
|---:|---:|---:|
| 65,536 |40 / 38|30 / 27|
| 200,000 |122 / 117|91 / 83|
| 980,144 |600 / 574|429 / 400|

Keep **0.80 cumulative confidence, up to three drafts**, existing forced refresh, exact verify/rollback and raw override. No new adaptive switch. Prior held-out B-03 and measured b-80 results do not support lowering confidence. `OPENBLAS_NUM_THREADS=1 python3 -B ../work/agent.py` from `spf/src` independently prices stored contiguous short DFly anchors, stops at gaps, never counts missing rows, no copy. Code 294/129 = 2.279 tokens/round, tool 203/76 = 2.671. With M3 follow-up verification medians and a fixed per-round fitted residual (draft/host/pacing), **DERIVED proxy** code/tool 126.0/131.8, 125.7/130.1, 109.6/111.0 tok/s at 64/200/980K. These are not observed long-context acceptances; no confidence or skip change justified. For an agent compare repeated patch hunks and changing tool JSON separately; log per-turn IDs, widths, copy counts, accepted/offered, raw replay, first streamed chunk and end-to-end committed tokens divided by generation seconds, excluding external tools. Repeated session TTFT belongs to G, not decode.

## Exact deep search

F-01 adapts A-04 `aa38edab`, not the raw direct cap. One 256-thread group per 256 physical keys of the union, with separate mirrored and striped ranges. A masked tail still participates in all barriers. Two independent signed INT8 accumulator chains are safe (absolute subtotal <=128³); combine as integers before the original ordered FP32 head accumulation. For each visible row form its own lower histogram in LDS then add to its zeroed histogram, write only the upper bound into the existing score plane. Fenced refinement reads that plane before reuse, skips the first grid rendezvous, preserves FP32 survivor order, histogram threshold, global fallback for ties, peer cells and original merge. No approximate rejection. At 980143 M4 card 2, **DERIVED logical** 47.05→11.76 MB screen reads per layer plus ~2.61 MB upper writes+rereads (A-04 two-plane ~5.23 MB); excludes query, bins, FP32 rereads and output. Not HBM telemetry. No extension of direct FP32 to depth.

SIMULATED isolated card, fake HIP `d6476e8ccf61`, synthetic Q8/keys, peers local. `spf/work/sim.log` and `split2/sim-*.json`. µs per layer; last column 12× difference, no other launch credit. Forced shapes below cutoff are **counterfactual**, not enabled. The harness's `union` print includes the unused physical mirror gap on cards 0/1; actual records are the two intervals, not that allocation span.

| Position / width / card | M3 scan | shared + refinement | µs saved/pass |
|---|---:|---:|---:|
|65535 / 4 / 1|144.55|151.16|−79|
|200003 / 4 / 0|168.02|161.24|81|
|655360 / 1 / 1|54.15|51.94|27|
|655360 / 4 / 1|216.75|183.63|397|
|980143 / 1 / 0|63.76|59.94|46|
|980143 / 2 / 2|135.76|119.88|191|
|980143 / 3 / 2|209.64|181.40|339|
|980143 / 4 / 2|282.29|241.74|487|

A-04 simulated 459 µs at 980K M4: **only ~28 µs incremental** over that unmeasured alternative. Don't combine. Reserve ~187 µs against the M3 simulator delta for the extra packet, overlap, cache and unknown survivor distribution. Reject raw regression. A true sustained improvement needs paired runs: before the last brake change, long writing reportedly fell from 129 to 70–80 tok/s after about a minute. Compare cold and paced periods separately under identical limits and the current fan mapping; lower logical traffic is not a temperature measurement.

## Offline checks and limits

- 198/198 module gates, screen/refine 53/64 VGPR, 1824/20792 B, no scratch/spills or hot-loop `v_mul_lo_u32`. Earlier 66-VGPR variant rejected. Stock path checker ran out of paths on scan; independent conservative queue-age dataflow (`spf/work/flow.py`, same ISA decoder) reports no hazards for scan, refine or producer. Stock checker passes producer. Original scan recompiled, **not byte-identical**; retest below cutoff too.
- 3,813,644 scalar bound pairs and histograms, 22,995 exhaustive FP32 local/peer cells incl all ties, 2,880 shape/rewind plan cases. Eight successful final ISA runs comparing local and peer cells to M3, no simulator warnings. Early shared-machine simulator pauses hit 180 s timeout and were excluded; final runs kept the automatic pause. No device equivalence claim.
- CPU M3 stand-in, five positions through 1,048,064, 16-token smoke 277,569 launches / 1,816,878 args, zero outside. 96-token copy index on/off traces identical on each rank, 492,438 launches, JUNK PASS. Four heuristic flags in both arms are packed card/tag fields, ABI verified. Host-only M3 module run also passed (490,458 launches); initial wrapper wrongly forced screen with old module and was refused, corrected by explicitly honoring 0. Index test 99,329 checks including ASan/UBSan. See patch notes.
- No real paired device result or actual many-turn coding transcript at depth. Neither a synthetic suffix nor a prior M3 certification proves these new changes. Do not promote on CPU evidence.
