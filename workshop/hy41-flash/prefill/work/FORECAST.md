# Hy4.1 Flash Batched Prefill: Whole-Path Forecast by Row Count

Script: [forecast.py](file:///srv/dev/projects/hy41-flash/prefill/work/tools/forecast.py).
All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Inputs and Sources
- **Hardware (3x MI50, gfx906)**: 60 CUs × 64 lanes × 1.725 GHz = **6.624 TMAC/s per card** FP32 FMA (**19.872 TMAC/s** total); HBM2 streaming **840 GB/s** (MEASURED); x8 PCIe peer write **6.85 GB/s** (MEASURED, `MEASURED_LESSONS.md`); exchange sync latency **9.8 us** (MEASURED, `iron-rule`); launch overhead with `VJ_VRAM_KERNARG=1` **2.98 us** (DERIVED, `iron-rule`).
- **Measured prefill kernels** (`cards/micro32-c0.log` and `cards/micro32-c2b.log`, 32 tokens, synthetic weights):
  - Q8 GEMM (`split 512`): `7168x3072` **213.6 us** (0.498 FP32 peak), `3072x5632` **197.1 us** (0.424 peak), `5632x1024` **145.8 us** (0.191 peak; `split 256` **101.3 us**, 0.275 peak), `61440x3072` **1574.2 us** (0.579 peak).
  - Routed experts v3 (`micro32-c0.log`): e.g. `IQ4_XS` gate+up T16 **387.5 us / 32 tasks** (0.314 peak), T8 **299.2 / 64** (0.406), T4 **452.7 / 128** (0.269), T2 **1190.2 / 256** (0.102), T1 **2489.3 / 512** (0.049); `IQ3_S` gate+up T16 **684.7 / 32** (0.178 peak) down to T1 **4591.7 / 512** (0.026); `IQ4_XS` down T16 **126.4 / 32** (0.481 peak) down to T1 **1225.0 / 512** (0.050).
- **v5 whole-block expert hypothesis** (ESTIMATE, `TRIALS.md` / `proofs/prefill-v5`): replaces cache-line refetching on small tiles (`T = 1, 2, 4`) with whole-block reads at assumed **455 GB/s** effective HBM rate (940 us for 512 `IQ4_XS` T1 gate+up tasks vs 2489.3 us in v3). Unmeasured on cards.
- **Real expert routing** (DERIVED from exact golden routes `/srv/dev-bulk/builds/hy41/ref/golden/exact/{tool,en,de,code}.experts.tsv`, **366 real tokens × 41 MoE layers**): exact `vj_plan_count` tile distributions (`T = 16, 8, 4, 2, 1`) on consecutive real slices for `B = 32..256`, empirical per-layer resampling of those 366 real tokens for `B = 512..2048`.

## 2. Hard FP32 Compute Ceilings (DERIVED, context 1024)
Per-token MACs on busiest card (card 0: 22 window heads, 11 sparse heads, 512 expert inner rows):
- Dense split Q8: **1.871 G MAC**
- Dense repeated Q8 (`kWhole`: `q_a, kv_a, ix_k, routed_down, routed_up, engram_kv`): **0.692 G MAC**
- Routed experts (41 MoE layers × 16 × 3 × 512 × 1536): **1.548 G MAC**
- Attention core at context 1024 (30 window × 512 + 12 sparse × 1024): **0.515 G MAC**
- Router + HC + index compressor (F32/BF16): **0.073 G MAC**
- **Total card 0 (`kWhole`)**: **4.699 G MAC/tok** → hard 100% FP32 FMA ceiling = **1,409.7 tok/s**
- **Ideal (every weight computed once / 3)**: **4.124 G MAC/tok** → hard 100% FP32 FMA ceiling = **1,606.4 tok/s** (matches `iron-rule step`: 1,619.2 tok/s without Engram/index).

## 3. Whole-Path Forecast by Row Count (us/tok on card 0, context 1024)

| Batch `B` | Route source | `exp_v3` (DERIVED) | `exp_v5` (ESTIMATE) | `dense` (DERIVED) | `attn` (ESTIMATE) | `exch` plain x8 (DERIVED) | `launch` (DERIVED) | **v3+plain** (tok/s) | **v5+plain** (tok/s) | **opt FP32** (ESTIMATE tok/s) | Distinct experts / layer |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | REAL_SLICE | 2251 | 1532 | 831 | 173 | 428 | 163 | **260.1** | **319.9** | **560.8** | 169.3 |
| **64** | REAL_SLICE | 1749 | 1306 | 755 | 149 | 415 | 81 | **317.5** | **369.5** | **634.3** | 237.5 |
| **128** | REAL_SLICE | 1359 | 1122 | 716 | 130 | 408 | 41 | **376.9** | **413.9** | **703.6** | 305.6 |
| **256** | REAL_SLICE | 1123 | 1004 | 693 | 130 | 405 | 20 | **421.7** | **444.1** | **754.9** | 383.8 |
| **512** | REAL_RESAMPLED | 954 | 907 | 693 | 130 | 403 | 10 | **456.6** | **466.5** | **800.9** | 400.6 |
| **1024** | REAL_RESAMPLED | 875 | 856 | 693 | 130 | 403 | 5 | **475.0** | **479.4** | **827.9** | 412.4 |
| **2048** | REAL_RESAMPLED | 837 | 828 | 693 | 130 | 402 | 3 | **484.5** | **486.5** | **842.8** | 415.3 |

*`opt FP32` assumes: `kBalanced` split (~55% of replicated dense work removed), Q8 GEMM raised from 0.58 to 0.72 peak, PCIe exchange fully overlapped across two half-batches (0 exposed us), experts 25% faster (e.g. T=32 tiles + lighter unpacking), and layer-41 last-token-only skip (−1.9%).*

## 4. Direct Answer: How Many Rows Are Needed for 1,500 tok/s?
1. **In strict FP32 (`v_fmac_f32`, current precision rule)**: **no batch size reaches 1,500 tok/s.**
   - Under `kWhole`, even 100% FP32 FMA peak with zero unpacking, zero exchange, and zero launches caps at **1,410 tok/s**.
   - Even with `kBalanced` (zero replicated work), 1,500 tok/s is **93.4% of raw FP32 FMA peak** (`1,606 tok/s`), leaving only 6.6% for all Q8/IQ unpacking, softmax, HC, norms, and launches.
   - With current v5 FP32 kernels and plain exchange, throughput rises from **~320 tok/s at B=32** (~100 ms/batch) to **~467 tok/s at B=512** and saturates near **~487 tok/s at B=2048**.
   - With structural FP32 improvements (overlapped two-half-batch exchange hiding 403 us/tok, `kBalanced`, `T=32` expert tiles + lane `math`'s lookup-free IQ re-encoding), FP32 saturates around **B = 512** at **~800–1,050 tok/s** (beyond B=512, gains are <4% for 2× buffer RAM).
2. **To cross 1,500 tok/s**:
   - Batch size needed once compute ceiling is raised: **B = 256 to 512** (at B=256–512, launch overhead is <=20 us/tok and most expert tokens land in wide tiles).
   - Required structural changes:
     1. Measure the **B = 32** whole-model 3-card baseline (`hy41_prefill_engine`) first and replace every ESTIMATE above with MEASURED MRI numbers.
     2. Overlap exchange with compute (two half-batches out of step) — saves **~400 us/tok**.
     3. Wider expert tiles (`T = 32`) + lookup-free IQ unpack (lane `math`) — attacks the **828–1,532 us/tok** expert wall (currently 3.5× above FP32 floor!).
     4. `kBalanced` split + layer-41 last-token skip.
## 5. Int8 `v_dot4_i32_i8` & Packed FP16 Forecast (Owner Approval 2026-12-25 03:22)

### Real-Activation Accuracy Study (`tools/real_quant_study.py`, `real_quant_study.log`)
Measured on **12 real tokens** (`core/dump-first3/{en,de,code,tool}.hyg`, 3 positions each) × **real Part 1 GGUF weights** across layers `L1, L15, L30, L41`:

| Scheme | `L30.attn_q_a` (`pk/rms=47.0`) | `L30.attn_gate` | `L30.iq4xs_gate` (`pk/rms=4.3`) | `L1.attn_gate` | Notes |
|---|---:|---:|---:|---:|---|
| FP32 baseline | `5.60e-7` | `5.69e-7` | `3.24e-7` | `2.46e-7` | 1.0× compute |
| `int8 1-plane per-row` | `1.47e-1` | `2.98e-2` | `8.01e-3` | `4.95e-3` | Outliers break `attn_norm` (15% err) |
| `int8 1-plane per-blk32` | `1.67e-2` | `2.91e-3` | `5.12e-3` | `1.24e-3` | ~3.1× fewer VALU, ~1.7% err on outliers |
| `int8 2-plane per-row` | `6.24e-4` | `1.13e-4` | `3.14e-5` | `1.92e-5` | Clean on low-kurtosis `moe_routed_in` |
| `int8 2-plane per-blk32 (fix256)` | **`6.4e-5`** | **`1.2e-5`** | **`2.0e-5`** | **`4.7e-6`** | **6–18× more accurate than FP16**, zero overflow, 1 scale/blk32, `d=(d0<<8)+d1` |
| `int8 3-plane per-blk32 (fix256)` | **`2.6e-7`** | **`1.1e-7`** | **`1.1e-7`** | **`5.9e-8`** | More accurate than FP32 |
| `packed FP16 (blk32->f32)` | `3.90e-4` (0 ovf) | `3.81e-4` | `3.32e-4` | `8.58e-5` | 2.0× compute, worse relL2 than 2p int8 |

*Router stays FP32 (per owner rule). Fixed 256× shift (`s1 = s0 / 256`) uses full signed int8 range `[-127, 127]` on both planes (15 bits precision, max `|d| = 1.33e8 << INT32_MAX`, zero overflow, zero weight unpacking).*

### Updated Whole-Path Block Forecast (us/tok on card 0, context 1024, split layout + two-half-batch overlapped exchange)

| Batch `B` | `v5` MEASURED/DERIVED (tok/s) | `v6` FP32 parallel (ESTIMATE tok/s) | **`dot4 2-plane` Q8+IQ + overlap + split** (us/tok: dense / exp / attn / site+misc -> **tok/s**) | **`dot4 1-plane` Q8+IQ + overlap + split** (us/tok: dense / exp / attn / site+misc -> **tok/s**) |
|---:|---:|---:|---|---|
| **64** | 207 (no exch, `v5-64-c0`) | ~405 (no exch) / ~345 (w/ exch) | 255 / 445 / 120 / 95 = **915 us/tok (1,093 tok/s)** | 150 / 260 / 120 / 95 = **625 us/tok (1,600 tok/s)** |
| **128** | — | ~450 | 220 / 345 / 105 / 65 = **735 us/tok (1,361 tok/s)** | 125 / 195 / 105 / 65 = **490 us/tok (2,041 tok/s)** |
| **256** | — | ~510 | 200 / 275 / 95 / 45 = **615 us/tok (1,626 tok/s)** | 110 / 155 / 95 / 45 = **405 us/tok (2,469 tok/s)** |
| **512** | — | ~550 | 190 / 245 / 90 / 35 = **560 us/tok (1,786 tok/s)** | 105 / 135 / 90 / 35 = **365 us/tok (2,740 tok/s)** |

**Conclusion (ESTIMATE, to be calibrated by `irongate/sim/forecast` and 64-row card A/B):**
- **`dot4 2-plane` (`fix256`, per-blk32)** crosses the **1,500 tok/s (667 us/tok)** target at **`B = 256` (~1,626 tok/s)** and reaches **~1,786 tok/s at `B = 512`**, while delivering **15-bit precision (`1e-5` to `6e-5` per kernel)** — 6–18× cleaner than FP16 and well positioned to hold the whole-model quality limit!
- **`dot4 1-plane` (per-blk32)** reaches **~1,600–2,740 tok/s**, but has `1e-2` error on outlier `attn_norm` layers; a hybrid (2-plane on outlier-heavy `attn_norm`/`ffn_norm`, 1-plane on low-kurtosis `q_resid`/`moe_routed_in` if whole-model quality holds) would sit in between (~2,100+ tok/s at B=256–512).



## 6. Calibrated v7+v6 Forecast from Real Routing Traces (`tools/forecast_v7.py`, 2026-12-25 05:21)
Anchored directly to Card 0 MEASURED `v6-64-c0.log` (`Win L2 2077.5 us`, `Sp L1(0) 1410.7 us`, `Sp L1(1984) 1922.1 us`) and `v7-64-c0.log` (`FFN L30 v7 2105.6 us`), using real golden routes (`366 tokens × 41 MoE layers`).

### Real Task Shares by Batch Size (41-layer average, `16·B` assignments/layer)

| Batch `B` | Route source | v7 `T=8` tasks (tok%) | v7 `T=4` tasks (tok%) | v7 `T=2` tasks (tok%) | v7 `T=1` tasks (tok%) | v6 `T=16` tasks (tok%) | Distinct experts |
|---:|---|---:|---:|---:|---:|---:|---:|
| **64** | REAL_SLICE | 91.5 (**63.6%**) | 54.0 (18.0%) | 52.0 (10.2%) | 84.5 (8.3%) | 34.5 (44.7%) | 234.7 |
| **128** | REAL_SLICE | 214.3 (**76.7%**) | 79.7 (13.4%) | 60.3 (5.9%) | 83.0 (4.1%) | 89.4 (60.3%) | 304.6 |
| **256** | REAL_SLICE | 468.9 (**86.1%**) | 103.3 (8.7%) | 65.2 (3.2%) | 82.0 (2.0%) | 213.5 (74.0%) | 384.9 |
| **512** | REAL_RESAMPLED | 988.8 (**93.2%**) | 107.3 (4.6%) | 59.8 (1.5%) | 61.8 (0.8%) | 479.1 (87.0%) | 399.9 |

### Calibrated Layer Timings, Memory, Watchdog Margin & Practical FP32 Ceiling

| Batch `B` | Win L2 (us) | Sp L1(0) (us) | Sp L1(2k) (us) | FFN L30 real (us) | FFN 41L avg (us) | Longest launch (us) | Probe VRAM (`layer`/`ffn`) | Engine42 VRAM | 42L v7 noEx (tok/s) | 42L v7+Ex (tok/s) | Opt FP32 (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** | 2,078 (M) | 1,411 (M) | 1,922 (M) | 1,962 (2,106 M synth) | 2,155 | 460 | 92 / 765 MB | 23.27 GiB | 373 | 323 | 771 |
| **128** | 3,876 (E) | 2,848 (E) | 3,585 (E) | 3,485 (3,610 synth) | 3,798 | **1,060** | 125 / 828 MB | 23.37 GiB | 410 | 351 | 916 |
| **256** | 7,497 (E) | 6,124 (E) | 6,950 (E) | 6,463 | 7,018 | 2,300 | 192 / 904 MB | 23.51 GiB | 431 | 367 | 1,028 |
| **512** | 14,758 (E) | 13,766 (E) | 13,711 (E) | 12,205 | 13,254 | 4,843 | 327 / 1,032 MB | 23.79 GiB | 442 | 375 | **1,092** |

- **Practical FP32 saturation**: `B=256–512` at **`~1,030–1,090 tok/s`** (~64–68% of the `1,606 tok/s` balanced / `1,410 tok/s` `kWhole` hard FP32 ceiling). Strict FP32 cannot reach `1,500 tok/s`.
- **3-plane `v_dot4_i32_i8` (settled & refuted on speed)**: PASS accuracy (`1.66e-6 = 1.5× nudge` whole L30 FFN), **FAILS `>= 1.5×` speed gate** (`418.3 us` vs `379.5 us` FP32 = `0.91×` in `irongate/sim/forecast`; hard `gfx906` VALU floor `960..1,056` vs `1,120` ops = `1.06×–1.17×` ceiling).
- **2-plane `v_dot4_i32_i8` (`fix256`, 15-bit)**: breaks `1,500 tok/s` at `B=256` (`~1,626 tok/s`) and `B=512` (`~1,786 tok/s`), 6–18× cleaner than FP16 (`1.2e-5..5.9e-5` per kernel), but fails `<= 3× nudge` (`40.2× nudge` on L30 FFN, `layer_2p_nudge.log`).

## 7. Corrected Forecast Anchored to 128-Row MEASURED Card 0 & Card 2 (`tools/forecast_256.py`, 2026-12-25)
Anchored to BOTH 64-row (`v6-64-c0/c2b`, `v7-64-c0`) AND 128-row MEASURED silicon (`v7-128-c0.log` & `v7-128-c2.log`, RAS=0 on all 12 counters, Card 0 & Card 2 within 1%):
- **MEASURED 128-row (`d6c591e8`)**: Win L2 **`3,162.8 / 3,183.5 us`** (vs 3,876 forecast = **18% faster**), Sp L1(0) **`2,076.9 / 2,093.4 us`** (vs 2,848), Sp L1(1920) **`3,001.0 / 3,012.0 us`** (vs 3,585), FFN L30 v7 **`3,248.0 / 3,242.4 us`** (vs 3,610 synth forecast = **10% faster**; `up_t8` dropped from `4.88` to `3.64 us/task` as persistent WGs filled all 60 CUs!).

| Batch `B` | Win L2 (us) | Sp(0) (us) | Sp(2k) (us) | FFN L30 (us) | FFN 41L avg (us) | Max launch (us) | Engine VRAM/card | 42L v7 noEx (tok/s) | **42L v7+Ex plain (tok/s)** | +(a) Q8 50->85% (tok/s) | +(a)+(b) ExOv (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** (E) | ~1,320 | ~890 | ~1,190 | ~1,260 | ~1,380 | ~310 | 23.16 GiB | ~290 | **~250–275** | — | — |
| **64** (M/D) | 2,078 (M) | 1,411 (M) | 1,922 (M) | 1,962 (2,106 M synth) | 2,155 | 460 | 23.27 GiB | 373 | **~320–330** | — | — |
| **128** (M/D) | **3,163 (M)** | **2,077 (M)** | **3,001 (M)** | 3,068 (3,248 M synth) | 3,344 | **794** | 23.41 GiB | **486** | **~395–410** | 457–482 | 544–594 |
| **256** (E) | 5,836 | 3,988 | 5,524 | 5,487 | 5,958 | 1,719 | 23.62 GiB | 535 | **~440** | 497–524 | 600–658 |
| **512** (E) | 11,358 | 8,204 | 10,752 | 10,160 | 11,032 | 3,617 | 23.98 GiB | 562 | **~458** | 519–548 | 632–696 |

*Notes for the upcoming whole-model 3-card runs (`engine_v7`):*
- Whole-model GPU times include 84 plain x8 exchanges (`~408 us/tok` DERIVED at `B=128`), 4 Engram layers (`engram_rows + engram_kv + engram_apply`, ~35 us/tok), and 12 sparse `index_store` launches (~15 us/tok); wall-clock additionally includes direct-I/O NVMe Engram+embedding row reads (`~2–6 ms/batch`).
- Expected single-batch 3-card GPU duration: **`B=32`: ~125 ms**, **`B=64`: ~205 ms**, **`B=128`: ~315 ms** (longest single launch `< 0.8 ms`, ~12,500× below the 10 s GPU watchdog).
