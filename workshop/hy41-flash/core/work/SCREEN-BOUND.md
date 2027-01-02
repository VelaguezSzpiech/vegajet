# Screen bound for the Hy4.1 striped index (core handover to attn, 2026-12-25)

All numbers below are ESTIMATE from the CPU study (`screen_study.py`, summary `screen_study.txt`,
seed-long1200.bin keys/screen and golden pos16 indexer q/weights); the only MEASURED values are the
real seed record sizes and the pass rates reproduced with the exact bound formula. No card kernel
change is claimed here.

## 1. What the screen stores today and what it buys

Per sparse pool tile the screen record (`kScreenBytes = 144`) holds:

- `r[128]`: int8 key quantization, all 128 channels share ONE scale;
- `scale` f32: `s_k = peak/127` (`peak = max_d |k_d|`, 1 if peak=0);
- `err` f32: `sqrt(sum_d (k_d - r_d s_k)^2) * 1.00001 + 1e-6 peak` (rounded up);
- `nk` f32: `sqrt(sum_d (r_d s_k)^2) * 1.00001` (rounded up);
- pad f32.

The exact screen score of a tile for the 16 indexer heads is
`S_true = sum_h wt_h * relu(q_h . k)`, `wt_h = all_weights * indexer_weights_h / sqrt(2048)`.
The screen computes a cheap approximation `S_hat` from the int8 query/key records and proves
`|S_true - S_hat| <= E` with
`E = err * A + nk * B + 1e-5 * A * nk`, where
`A = sum_h |wt_h| ||q_h||`, `B = sum_h |wt_h| ||q_h - qhat_h||`.
Proof: `q.k - qhat.khat = q.(k-khat) + (q-qhat).khat`, so per head
`|...| <= ||q_h|| err + ||q-qhat_h|| nk`; `relu` is 1-Lipschitz and `wt` enters with abs.
The last term covers FP32 accumulation/rounding (currently 1e-5).
The screen then needs the true interval `[S_hat-E, S_hat+E]` only for pruning: every tile with
`upper` below the k-th (k=511) lower-bound bin boundary is safely discarded, the rest are rescored
in FP32 exactly; any smaller valid `E` reduces rescore and cannot change the selection.

## 2. Block scales for the key: formula, bytes, rounding proof

Split the 128 channels into `B` blocks (B=4 blocks of 32, or B=8 blocks of 16). For block b:

- `peak_b = max_{d in b} |k_d|`, `s_b = peak_b > 0 ? peak_b/127 : 1`
- `r_d = rint(k_d / s_b)` stored as int8 (round-to-nearest-even, same as today)
- `d_d = k_d - r_d * s_b`, `err = sqrt(sum_b sum_{d in b} d_d^2) * 1.00001 + 1e-6 * max_d |k_d|`
- `nk = sqrt(sum_b sum_{d in b} (r_d * s_b)^2) * 1.00001 + 1e-6 * max_d |k_d|`
- vector decoded by the screen: `khat_d = r_d * s_b`.

The two scalars `err` and `nk` are still single floats per tile; only the per-block scales change.
The same Cauchy proof holds verbatim because `||k-khat|| <= err` and `||khat|| <= nk` are bounds on
the full 128-vector norms, and `khat` is the same blockwise vector computed in FP32. The rounding-up
factors are deliberately larger than the current ones (1.00001 + 1e-6 peak on both norms) so that
FP32 scale division / `rint` / product / sum error cannot push a stored bound below the real norm.
`wt`, `q`, and the `1e-5*A*nk` FP32 margin are unchanged.

Screen arithmetic with blocks (single-term query, or two-term query as in the adaptive study):
per head h and block b compute the integer dot `x_hb = sum_{d in b} r_k,d r_q,d`;
`y_h = sum_b s_b * x_hb` (x `s_q` for a single-term query; for a two-term query use both
`x1_hb, x2_hb` with `s_q1, s_q2`); then `S_hat = sum_h wt_h relu(s_q * y_h)` (with the two-term
variant inside the relu as `sum_b s_b*(s_q1*x1_hb+s_q2*x2_hb)`). The per-block int8 dots are the
same total number of sdot4 instructions as today; the extra work is one float multiply-add of `s_b`
per block plus the same 16 relus. The screen record decode loop must read all block scales.

### Extra bytes per record
- B=4 (blocks of 32): 128 B int8 + 4 scales f32 + err f32 + nk f32 = 152 B; pad to 160 B (16-byte
  alignment for u4 loads) => **+16 B per tile** (144 -> 160, +11.1%).
- B=8 (blocks of 16): 128 + 8*4 + 8 = 168 B; pad to 176 B => **+32 B per tile** (144 -> 176, +22.2%).
- At 1M context, tiles/card = 119126, 12 sparse layers = 1,429,512 records/card:
  old 144B = 205.85 MB/card; B4 160B = 228.72 MB (+22.87 MB = +0.0213 GiB/card);
  B8 176B = 251.60 MB (+45.75 MB = +0.0426 GiB/card).
  Arena used after the fast q8s+stripecore arm is 30.226 GiB of 30.443 GiB, so both fit
  (B8 leaves about 0.174 GiB; B4 about 0.196 GiB).

## 3. What it gains (CPU ESTIMATE, real seed keys + golden pos16 query)

Old and block-quantized key residual norm `err` (actual quantization of seed keys):
`err_block / err_old = 0.78` for B=4, `0.65` for B=8. With the same query and adaptive signed bins
(pass = % of candidate tiles that survive the screen and need FP32 rescore, weighted by scan share):

| variant | pos 200000 | pos 1000000 |
|---|---:|---:|
| old 1-scale, unsigned bins (current), single-term query | 78.3% | 45.1% |
| old 1-scale + adaptive signed bins + two-term query (Eq~0) | 22.4% | 9.6% |
| B=4 blocks + adaptive + single-term query | 54.9% | 33.2% |
| B=4 blocks + adaptive + two-term query | **16.3%** | **5.8%** |
| B=8 blocks + adaptive + two-term query | 13.2% | 3.9% |

The block scale alone (single-term query) is 78.3 -> 54.9% at 200k and 45.1 -> 33.2% at 1M;
most of the gain at the current query quantization is the query error term (two-term query removes
it), and adaptive signed bins remove the negative-score clamping that forced 100% in layers
L1/L5/L9/L21/L37. Combined B=4 + two-term + adaptive reaches 16.3%/5.8%.

## 4. Checks done on real seed data (CPU)

- Bound holds on all 12 sparse layers x 300 seed tiles (3600 tile-layer samples):
  - B=4 blocks, two-term query: 0 violations, worst `|S_hat-S_true| / E = 0.1225`;
  - B=8 blocks, two-term query: 0 violations, worst ratio 0.0948.
- Formula variables: `A` is computed from the exact FP32 query norm per head; for a single-term
  query `B` is the query residual norm after its int8 quantization; for a two-term query `B` is the
  residual after the second int8 term (near zero).
- Exactness of the pruning is independent of the approximation: monotonic bin transform of
  `[S_hat-E, S_hat+E]` plus the histogram cut guarantees every true top-511 candidate has
  `upper >= cut`; the adaptive bin transform is monotone (`floor((x-lo)/(hi-lo)*kBins)` clamped),
  so the cut argument is unchanged.
- Record format change touches: `IndexStoreKA`/`vj_hy41_index_store` and `vj_hy41_index_append`
  writers (write B scales + err + nk), `vj_hy41_index_scan` reader/screen (compute block dots and
  `E`), seed-file layout/converter (seed-long1200.bin records must be regenerated with the new
  bounds; original FP32 keys in the seed file can regenerate them offline), and the allocator
  `kScreenBytes` (16/32 B/tile more). No change to FP32 rescore or stored keys/cache.
