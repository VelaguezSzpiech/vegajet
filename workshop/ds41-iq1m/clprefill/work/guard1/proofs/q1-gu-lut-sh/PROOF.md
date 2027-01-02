# Proof: `q1-gu-lut-sh` — Shared-Expert Multi-Token Planar Q1_0 Routed Gate+Up (`m >= 2`)

**Do not promote this prototype.** CPU comparison after handover found that the probe changes the FP32 evaluation tree. The original bound below is retained for comparison, not a speed claim.

MEASURED `clunlock/work/joint/q1_order.cpp`, 48 real Layer-4 expert masks, `std::mt19937(31)` inputs, `-ffp-contract=off`: 338,938 of 645,120 eight-sign table entries differ in value. First counterexample: fixture 0, row 0, block 0, byte 1, code 78: shipped `-0x1.1cac0cp-3`, paired `-0x1.1cacp-3`. The probe's `sum8_code` adds pairs; shipped `build_q1_tab` adds eight terms sequentially. This is a local counterexample, not a count of changed output tokens. The shared loop also scales before the full 128-weight reduction. A small FP64 reference error cannot certify identity with the original FP32 tree. Exact-path credit: zero until both reductions are preserved. No production change.

Written BEFORE kernel/engine code (Iron Rule).

## 1. Bottleneck Diagnosis (Measured Real Weights vs Physical Floor)
In `experts/work/cards/q1_lut_v4.log` (Card 2, 48 real Layer-4 Q1_0 experts, `e2037d83`), shipped `vj_ds41_iq1m_lut_gu_q1_0` (`T=1024, PASS=36, 31 VGPR, 32 KiB LDS`) + `vj_ds41_iq1m_lut_gu_sum_q1` (`odd` stride) measures:
- `m=6 36dist` (36 unique experts, 36 slots): `59.55 + 8.25 = 67.80 us`
- **`m=6 21x36sh`** (real route: 21 unique experts serving 36 slots): **`50.11 + 8.59 = 58.69 us`**

Why does `21x36sh` still take `50.11 us` in the table kernel when it only has **21 unique experts** (41.7% fewer unique weights than `36dist`)?
- Each workgroup owns ONE `(tok, blk)` (`6 x 20 = 120` WGs).
- A shared expert hit by `m_rows in [2..6]` tokens is loaded **`m_rows` separate times** from HBM by different token WGs. Because all `120` WGs run concurrently across 20 blocks (`23.2 MB` working set vs `4 MB` MI50 L2 cache), L2 thrashes (`q1_lut_l2.log` confirmed L2 block-major scheduling alone saves only `2.3 us` and regresses uneven `coldmix` by `+8.9 us`).
- **HBM floor (per-token reads, current)**: `36 slots x 2 x 768 x 20 x 36 B = 39.81 MB / 842 GB/s = 47.3 us` (+ `4.42 MB` parts write = `5.2 us` -> **`52.5 us`** vs measured **`50.11 us`**!). The kernel is ~95% HBM-bandwidth-bound on redundant shared-expert weight loads.

## 2. New Structure: Shared-Expert Multi-Token Workgroup (`vj_ds41_iq1m_lut_gu_q1_0_sh`)
- **Zero layout change**: reuses exact `planar::q1_0` weights (`VJ_IQ_PLANAR_Q1=1`), exact `Desc` size (`6,080 B`), exact `Args` (`80 B`), and unchanged `vj_ds41_iq1m_lut_gu_sum_q1` (`odd` stride, `block=64`, 15 VGPR).
- **Zero extra descriptor bytes**: overlays `ShDesc` (`16 x ShGroup` (256 B) + `200 x ShItem` (3,200 B) = `3,456 B == sizeof(Desc::chunk)`) inside `Desc::chunk[6][72]`, which is unused by `gu_sum_q1` and `Down`.
- **Two wave-uniform WG modes in one launch (`grid = (20, n_groups)`, `T = 1024`, `<= 32 VGPR`, `32 KiB` union LDS -> 2 WGs/CU = 32 waves/CU)**:
  1. **Mode 1 (Shared-expert multi-token WG)**: processes `MAX_K` (2 or 3) unique shared chunks (`m_rows >= 2`) per 256-row lane (`4 x MAX_K` unique chunks/WG). Loops over the 8 sub-blocks of 32 columns (`s = 0..7`, or 4 sub-blocks of 64 columns with 128-entry sign-symmetric half-tables), building `tab[tok][4][256]` (`24 KiB` LDS) ONLY for tokens in `grp.union_mask`, then loads each unique chunk's `u32 A[s]` **ONCE** from HBM into a VGPR, extracts byte offsets once, and performs wave-uniform scalar-branched `ds_read_b32` lookups across all hitting tokens `k in tok_mask` (`fmaf(d_half, sum_k, acc[j][k])`, static compile-time indices -> 0 spills).
  2. **Mode 0 (Singleton-token WG)**: processes a single token's singleton chunks (`m_rows == 1`) using the full `32 x 256` (`32 KiB`) LDS table with zero inner sub-block barriers, identical to `lut_gu_q1_0`.
- **Automatic bypass**: when `m == 1` or `n_shared == 0` (e.g., `36dist`) or `n_items > 200` or `n_groups > 16`, dispatches existing `lut_gu_q1_0` / `lut_gu_q1_0_r1` unchanged -> zero regression on non-shared shapes.
- **Residency invariance (UPDATE 79)**: output `parts` values per `(tok, blk, ci, row)` are identical modulo FMA ordering (`relL2 ~ 1.7e-7` vs FP64 ggml reference) regardless of hot/cold placement or slot cache order.

## 3. Physical Floors (`m=6 21x36sh`, 21 unique experts / 36 slots, `R=768`, 24 Q1_0 layers)
| Resource | Current `lut_gu_q1_0` | New `lut_gu_q1_0_sh` | Delta |
|---|---:|---:|---:|
| Unique HBM weight bytes | 39.81 MB (re-read per tok) | **23.22 MB** (read ONCE) | **-41.7%** |
| HBM weight + parts floor | 47.3 + 5.2 = **52.5 us** | 27.6 + 5.2 = **32.8 us** | **-19.7 us** |
| LDS reads + writes floor | 21.9 + 0.6 = **22.5 us** | 21.9 + 2.5 = **24.4 us** | +1.9 us (hidden) |
| VALU floor (build + eval) | ~10 us | ~19.7 us (Full) / ~20.2 us (Half128) | +10 us (hidden) |
| Occupancy (VGPR / LDS) | 31 VGPR / 32 KiB (32 w/CU) | <=32 VGPR / 32 KiB (32 w/CU) | unchanged |
| Forecast kernel + sum | 50.11 + 8.59 = **58.69 us** | ~35.1 + 8.6 = **43.7 us** | **-15.0 us/layer** |

## 4. Whole-Step Impact (24 Q1_0 Gate+Up Layers, `rows = 6`)
- `24 layers x 15.0 us/layer = 360.0 us/step` (`-0.36 ms/step`, `-60.0 us/tok` at `rows = 6`).
- Critical-path blocks (`pos16_m6.txt` / `pos1200_m6.txt`): `gu_m6_q1_0 [routed]` + `gu_m1_q1_0 [routed]` + `gu_m1_q1_0` (`2,768.3 us` @16, `2,747.6 us` @1200).
- Measured history (`step_model.py`, `kernel` class, 24 > 20 layers): expects `230.7 us/step` (`>= 200 us` card gate threshold).

## 5. Refuted If
- `relL2 >= 1e-6` vs FP64/ggml reference on real Layer-4 Q1_0 weights,
- any replayed address escapes its buffer,
- strict gate (`<= 32 VGPR`, 0 spills, 0 flat, 0 MUL32, 0 BFE64) or Iron Rule compiler gate fails, or
- interleaved real-weights Card probe shows saving `< 8.0 us/layer` (`< 192 us/step`) on `m=6 21x36sh` or regresses `m=1` / `36dist` / `coldmix`.
