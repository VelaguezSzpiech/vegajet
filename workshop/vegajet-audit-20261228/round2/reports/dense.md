I have the engine files, the kernel bodies, the dispatch paths and both sibling engines. Writing the report.

## 1. Is it real today?

**Yes, in the installed build** — code `60b8abcc652f`, promoted 2026-12-28 (`release/work/ten100.xSt4H2/finalcheck.log`, 12-step device profile, rank 0): **Dense 6.774 ms of 18.209 ms** at M20 / 30 rows. The same handoff's per-shape A/B (`release/work/diag/shape.csv`) sums the ten dense groups to **14.2638 ms at M20** against 5.2945 at M8 and 8.6875 at M10. I cannot reconcile 6.774 with 14.26 (bucket = last-finishing kernel of an overlapped stage; shape.csv = sum of all per-launch device times); both are MEASURED 2026-12-28, they differ 2.1×.

**Floors (DERIVED, arithmetic in full).** Dense weights per rank per step: 1.4395e9 (ten groups of the shape table), ×1.0625 B (Q8 + a uint16 scale per 32 columns) = **1.529 GB**.
- Memory floor: 1.529 GB ÷ 840.5 GB/s (warm TP=3 read, `docs/RIG_POLICY.md` calibration 2026-12-11) = **1.82 ms**; at the 955 GB/s single-card probe, 1.60 ms.
- Arithmetic floor, 20 rows = 28.79 GMAC. gfx906 int8 dot4 runs at 2 MAC/lane/cycle (MI50 26.5 TOPS = 2× FP32 FMA rate), 60 CU × 64 lanes × 1.725 GHz = 14.13 TMAC/s → **2.04 ms**. The kernel's own mix is 4 `sdot4` + 2 float VALU per 16 MACs (`dot16` + `fmaf(ws*xd,…)`), i.e. ×10/8 → **2.55 ms**.
**The higher one binds: ~2.5 ms, not 1.5 ms.**

**So today's limit is neither memory nor the dot.** Measured throughput at M20 is 28.79 GMAC/14.26 ms = **2.0 TMAC/s (14% of int8 peak)**, and 3.82 GB/14.26 ms = **268 GB/s (32% of peak)**. Both are idle. Two measured facts explain it:
- **Weights streamed 2.5×.** A logical call is `m8 + m8 + m4` at twenty rows and `m8+m8+m8+m6` at thirty (`HANDOFF.md`, Dense GEMV section) while every launch walks all output rows. Every segment's M20/M8 ratio is 2.5–2.86 (e.g. 3072×512: 17.7→44.5 µs = 2.52; 87392×3072: 447.6→1280 µs = 2.86). At M30 the multiplier is 4.0.
- **Efficiency collapses on short segments.** The widest segment runs at 629 GB/s (75% of peak: 805 MB in 1.280 ms) and `pmc4` records 137 GB/s weight-only for 1376×3072 at M20 (`HANDOFF.md`, 2026-12-28). The difference is per-block overhead: `seg_wg` fills `(m<<6)` uint4 of activations into LDS per tile per block (`vj_m5n_gemv_m_body.hiph:186`), amortised over only `W = 4` output rows, and 1376 rows give 172 blocks — 2.9 per CU.

## 2. Fixes

### 1. One launch per 20-row (and 30-row) pass — 8 waves per block
Rework `vj_m5n_once20` (`ops/kernels/m5n/vj_m5n_once20.hip`): `__launch_bounds__(512,4)`, 8 waves, tile loaders `8<<6`; select it in the host `vj_m5n_gemv_set_fast` dispatch for m≥17, replacing `m8+m8+m4` (M20) and the 4-launch chain (M30). **Reopens a DROP**, on new evidence: (a) the rejected run used 256 threads, so its activation fill was 5:1 against weight bytes — arithmetic from the source, `(m<<6)` uint4 per block-tile versus `4 × 1 KB` of weights; (b) the M20 comparison was contaminated by an extra GDP dispatch (+0.143 ms); (c) `once10`'s own numbers already show the direction — 87392×3072 saved 0.1983 ms of 0.7956 at M10 (`shape.csv`); (d) DS41 measured the same change as a win: one launch for all six tokens, −772 µs whole step, bit-equal (2026-12-25, `LEARNED.tsv`).
Why it works here: with one launch the weight stream is 1.53 GB (1.82 ms floor) and the arithmetic floor 2.04–2.55 ms is reachable only if blocks also stop re-reading activations, which 8 waves halves.
**Max gain** 14.26 → 5.7 ms at today's 268 GB/s, or → 2.5 ms at floor. **Realistic** 6.78 → 4.6 ms (−2.2 ms, −32%); M30 similar (est. −3 ms). Step 19.9 → 17.7 ms at ten lanes = **80.3 → 90.4 tok/s/chat (+12.5%)**. Discount: 0.5× of the traffic arithmetic, because `once20` already showed the single-launch form regresses per-byte on short segments, and the 24,576-B/64-VGPR gate is tight (20 accumulators ≈ 42 VGPR, est. 4 KB text — the 22,544-B group-8 object shows how fast code size grows with unroll).
**Exact** (same ascending-tile fma chain; must still pass 634/640 + mean KL < 0.005).
**Cheapest refutation:** Card 0, three shapes (1376×3072, 3072×1632, 87392×3072) at M=20, 41 alternating pairs against the production triple. **Stop if the summed gain is under 0.8 ms** (25% of the 3.2 ms predicted), or if VGPR > 64 / text > 24,576 B.
**Portable:** yes — Hy4.1's open idea is exactly "the four rows of a drafted pass in one launch"; DS41 already shipped the shape.

### 2. Twice the waves per block inside the current 8-row form
`seg_wg` in `vj_m5n_gemv_m_body.hiph:124` takes `W = 4u`; `set_wide` (`vj_m5n_set_wide.hiph:34`) never overrides it. Instantiate `seg_wg<MM, 8u>` with `__launch_bounds__(512,4)` for the narrow groups (1376×3072, 3072×1632, 3072×512, 2944×3072, 3072×1536 = 7.06 ms of the 14.26 sum). Halves the activation-fill traffic and doubles loads in flight per block without touching the launch count, so it is independent of fix 1 and can run alone.
**Max** narrow groups → 400 GB/s = 7.06 → 3.5 ms. **Realistic −1.0 ms** bucket; step 19.9 → 18.9 ms = **+4.7 tok/s/chat**. **Exact.** **Refute:** same three shapes; stop if < 0.3 ms or if LDS > 32 KB/block.
**Portable:** yes, any engine whose tile fill is shared by too few waves.

### 3. Write whole 64-byte lines of the dense output
`emit_rows` (`vj_m5n_gemv_m_body.hiph:84`) writes `y[lr*y_stride + row]` — lanes 0…m−1 store 4 B to lines `y_stride*4` apart. 47.3 MB per step, only 8 of 16 floats of each line covered per block. Make the output token-major (`y[row*m + lr]`, 80 B contiguous for 20 tokens) or batch 16 output rows through LDS before storing.
**Why:** DeepSeek's corrective measurement — partly written 64-byte scratch lines cost **117 vs 160 µs/layer at 5–6 rows** (2026-12-26, `LEARNED.tsv` dqwhole1; `DEAD_ENDS.md` correction). This is new evidence for this family, not a closed idea.
**Max** 378–756 MB of amplified write traffic = 0.45–0.9 ms; **realistic −0.25 ms**. **Exact** (layout only). **Refute:** the 3072×512 group (most write-dominated), 41 pairs; stop if write time falls < 25%. **Portable:** yes.

## 3. Not worth work
- **int8 dot rate / int4 `dot8`:** the dot is at 14% of peak; W4 keeps the MAC count, so it cannot beat the 2.04 ms arithmetic floor, and it is LOSSY (owner gate; `dense/scan.csv` 372/405 tensors, best gain 0.284 ms — under the 1 ms bar, AUDIT2 2026-12-28).
- **Registers / the 64-VGPR gate** for a 20-accumulator kernel: ~42 VGPR fits; stop chasing scratch.
- **LDS conflicts** (0 measured at 23 widths) and **fusing router/GDP into the dense launch** (separating the router cost 109.23 vs 97.10 µs, 2026-12-28).

## 4. Could not check
No host dispatch source: `m5n_hsa.hpp` is not in `release/src`, so the `m8+m8+m4` selection and `rg` are second-hand from `HANDOFF.md`. I could not reconcile 6.774 vs 14.26 ms. Every gain above is DERIVED; nothing was run. The 2 MAC/lane/cycle `sdot4` rate is inferred from the 26.5 TOPS datasheet figure — no card microbenchmark of `v_dot4_i32_i8` exists in the tree. I did not read `goal130/q8.log` or `dense/scan.csv` in full. Cooling assumed solved, per the brief.
