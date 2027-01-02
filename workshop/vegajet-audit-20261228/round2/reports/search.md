I read the sprint notes, DEAD_ENDS, LEARNED, the MRI, and the real kernels (`prod/src/ops/kernels/vj_hy41_index.hip`, `core/hy41_far_step.hpp`, `core/hy41_attn_layout.hpp`), plus Nano's `vj_m5n_stacked_select.hip` and Qwen4's `q4_scan.hpp`. Report:

## 1. Real today? Yes, and worse at width 4.

MEASURED, `mri/1227/decode-long/mri_parts.csv` + `mri/1227/runs.log`, 1227 MRI, 2026-12-27, one token at 1M: step **11,739 µs = 85.1 tok/s**, `index_scan` **2,020.6 µs card 0 over 12 launches = 168 µs/layer**, 17.2 % of the step; the CSV's own floor column says 145.6 µs. Same-day note in `sprint-1227b/DECODE-LONG.md`: at 980K **M4 the stamped scan is 7,913 µs / 48 scans** against a 26,655 µs pass — 29.7 %, because the scan repeats per verify row.

Is it still 2,023 µs in the newest build? The scanner body is unchanged in `prod` (M3 `bab54646`); I found no M3-stamped 1M M1 per-part trace, so treat the figure as current-but-unconfirmed (§4).

**The scan is not near its floor, and the reason is the bound, not occupancy.** DERIVED from the sprint's own simulator (`spf/work/sim.log`, 2026-12-27): 282.29 µs/layer at 980143 M4. The screen pass costs 4 × 11.76 MB = 47.05 MB; A-04 removed 3 of those 4 passes and saved 38 µs ⇒ ~12.7 µs per 11.76 MB (927 GB/s effective). The residual **244 µs** is the FP32 rescore: all 81,678 tiles × 512 B × 4 rows = 167 MB ⇒ 180 µs at 927 GB/s, plus 669 M FMA ⇒ 101 µs. Nothing else fits. **So the int8 bound leaves ~100 % of tiles open at depth.** Cross-check: A-05 pruned 0 of 168 bounds at p2112.

Why: in `vj_hy41_index_scan` phase 2 the bound is `E = err*A + nk*B`, with `err = ‖k−k8‖` from one scale per 128-dim tile (`max|k|/127`, written by `vj_hy41_index_append`) and `A = |wt|·‖q‖`. That is 0.29 × the Cauchy–Schwarz bound, i.e. ≈ 3σ of the score distribution, while the 511th score sits at ≈ 2.5σ. Bin width (`per = kBins/(A·norm_max)`) is irrelevant: the open set is `upper ≥ cut`, fixed by E.

## 2. Fixes

**1. Run the direct exact pass at depth (EXACT).** `core/hy41_far_step.hpp::patch()` picks `vj_hy41_stripe_scan`; the A-03 host cut (`VJ_HY41_DIRECT`, ≤3072 local tiles) forbids `vj_hy41_far_direct` beyond 8K. Raise the cut to all n. Direct scores every tile in FP32 once from the f32 key plane, no screen, no bound, no histogram: 87,381 tiles/card × 512 B = 44.7 MB/layer × 12 = 537 MB/row-pass ⇒ **638 µs at 842 GB/s** (compute 325 µs, hidden). Max: 2,023 → 640 µs, step 10,356 µs, **96.6 tok/s (+13.5 %)**. At 8K direct ran 6.5× the traffic floor (latency-bound, 682 tiles); at 1M each lane gets ~1456 tiles, so I discount to 55 % of peak ⇒ ~1.16 ms, **+6–8 % (≈91 tok/s)**. Exactness already proven (A-02: 312 card rows, ties, 195/195 module gate). Refute: one stamped M1 at 1M, compare the 12 launches; **stop if > 2,023 µs**.

**2. One pass for all verify rows (EXACT).** Same kernel already reads each key once for 16 heads and all rows ("48 scans → 12"). M4: memory 537 MB = 638 µs, compute 4×325 = 1.3 ms ⇒ ~1.3–2.0 ms against 7,913 µs. Over the measured 1M follow-up (224 rounds, 108/51/24/41 at width 1–4, 399 tokens, 4.50 s) fixes 1+2 cut ~0.62 s ⇒ **88.6 → ~103 tok/s (+14 %)** DERIVED; discount half ⇒ **+7 %**. Fallback if 1 is rejected: A-04/F-01 shared screen, already built and CPU-exact, 282→244 µs/layer (13 %). Refute: same run, width-4 rounds only; stop if the 12 launches exceed 48/4 × current.

**3. Replace the bound machinery with Nano's selector (EXACT).** `vj_m5n_stacked_select.hip:choose<>` is the best of the three: 4-pass 8-bit radix on the ordered f32 key, 16 sharded histograms, 48 VGPR, index-ordered ties via `ballot`/`before64`. Qwen4's `q4_scan.hpp` is only row sharding — no method to borrow. Porting `choose<>` into `vj_hy41_index_scan` phases 3–4 deletes the per-tile LDS atomic, the 1024-bin cross-WG histogram and the 64-way LDS merge, and frees the `upper[4608]`+`mark[4608]` arrays — **36 KB of 64 KB LDS**, which is what pins the scan to 1 WG/CU. On top of fix 1 it keeps the top-511 exact over 0.35 MB of L2 scores (≤10 µs/layer); on its own it buys the latency hiding that explains 168 µs vs the 67 µs one-pass floor, ≈ **168 → 120 µs/layer, +4 % step**. Refute: emulator list equality at 512…262,144 tiles plus one card run; stop if the scan does not fall below 140 µs/layer.

**4. fp16 index key plane (LOSSY — strict gate only).** `keys` is f32 [tile][128] (`hy41_attn_layout.hpp`), 512 B; the model's own sparse cache is fp16. Halving to 256 B makes the direct pass 0.32 ms: scan **2,023 → ~0.35 ms at M1**, and halves fix 2's M4 cost. Numerics change ⇒ owner gate (long teacher forcing, route divergence, recall at all depths). Refute cheaply: score one 1M dump both ways and count top-511 list differences; stop at any difference.

**Can bounds skip the scan? No — not on this chip.** Tightening the key term 127× with a second int8 residual plane leaves the query term `nk*B` unchanged, and closing that needs 4 `sdot4` per 4 dims ≈ 100 µs/layer of compute — more than a full exact FP32 read costs (53 µs). Warm start from the last step's threshold is exactly valid (rescore the 512 previous winners, use their 512th exact score as T) but T is ~0.5σ below the bulk of the upper bounds, so it prunes ~0. Reopening A-05 needs only one number, already computed at no cost: phase 3 writes the survivor count per WG to `T(kXCnt)[id]`. Dump it after a 1M scan. **If `found/n > 0.5`, the screen is dead and fix 1 is the answer.**

## 3. Looks like a bottleneck, not worth work

- **Card skew 22.4 µs** on `index_scan` (largest of any part bar `site_ffn`): re-splitting `scan_part` buys ≤ 0.2 % of the step.
- **`index_merge` 382 µs** (32 µs/launch for 1,533 candidates = 24 KB): pure peer-wait; already 131→25 µs standalone. Needs pipelining with the next layer, not a faster merge.
- **`index_query` 296 µs** (24.7 µs for 2 MFLOP): eight `MEET` barriers.
- **The 144 B screen stride** and its nine strided loads: irrelevant once (1) lands; the STRIPE build already coalesced it.

## 4. Could not check

No card runs: every 1M direct/radix number is arithmetic on the simulator and MRI (ESTIMATE, discounted 30–50 %). No M3-stamped per-part trace at 1M M1 exists, and `core/hy41_far_step.hpp` names `vj_hy41_stripe_scan` while `vj_hy41_index.hip` defines `vj_hy41_index_scan` — I could not resolve which symbol the certified module actually loads, so the "which file" of fix 1 must be confirmed against `index_all.txt`. The real open fraction on real deep keys is unknown (A-04 simulated synthetic keys). `hy41_seed_replay` only parsed the short golden file.
