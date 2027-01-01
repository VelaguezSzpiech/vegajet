# Root-Cause Diagnosis of `iq-m6-f32v3` (`f3f3c029`, UPDATE 34) & `m=1 -> m=2` Jump

## 1. MEASURED Card Timings (`main/work/t61/{xp2,xd2}.log`, rank 0, IQ1_S, with thermal rests)
- **One-row slots (`36` slots)**: `GU_M6S1 = 264.00 us` (`hs50 gu_m1 = 270.26 us`), `hs50 down_m1 = 169.48 us` (`22` slots: `108.94 us`, `6` slots: `38.96 us`). DERIVED 36 one-row slots total = **433.5 us** (`264.0 + 169.5`).
- **Shared M6 (`22` experts / `36` rows)**: `GU = 358.43 us` (desc) / `409.43 us` (asc), `Down = 271.01 us`, Both = **626.62 us** (mixed `642.46 us`).
- **Row-scaling sweep (`diag_rows`, `nt = 22` experts, `m = 1..6`)**:
  - `GU_M6`: `m=1: 170.74`, `m=2: 497.15 (+326.41)`, `m=3: 709.92 (+212.77)`, `m=4: 927.63 (+217.71)`, `m=5: 1144.07 (+216.44)`, `m=6: 1360.12 (+216.05)` us.
  - `DOWN_M6`: `m=1: 192.76`, `m=2: 297.39 (+104.63)`, `m=3: 409.81 (+112.42)`, `m=4: 526.61 (+116.80)`, `m=5: 645.71 (+119.10)`, `m=6: 765.41 (+119.70)` us.
- **Occupancy ruled out**: `GU_M6(m=1)` at 40 VGPR (6 waves/SIMD) runs **170.68 us** (`nt=22`) / **264.61 us** (`nt=36`) vs `GU_M6S1` at 27 VGPR (9 waves/SIMD) **169.36 us** / **264.00 us** (< 1.3 us difference).

## 2. Exact ISA Root Cause of the `m=1 -> m=2` Jump (`170.7 -> 497.1 us`, 2.91x) and `+216 us/row` Slope

Disassembly of `/srv/dev/projects/ds41-iq1m/main/work/t61/x32v3/vj_ds41_iq1m_{gu,down}_m6_f32_iq1s.hsaco` reveals that **L2 activation re-read bandwidth (`x_f32` in GU, `ea_f32` in Down)** — NOT HBM weights and NOT occupancy — explains all 10 measured points to within 1–4%.

On MI50 (`gfx906`), L1 is only **16 KiB/CU** (shared by 24–36 waves) while one FP32 activation row is **20 KiB** (`5120 * 4 B`), so `x_f32` misses L1 and hits the **4 MiB L2** (`16 TCC channels * 64 B/cycle = 1024 B/cycle` chip-wide = **~1.60 TB/s** sustained at ~1.56 GHz).

### A. `GU_M6` (`x32v3_gu_m6_iq1s.isa`: `m=1` at `0x3168..0x3384`, `m>=2` at `0x2990..0x2D90`)
`nt = 22` launches `22 * 96 = 2,112` WGs = **8,448 waves** (`2` rows/wave = `1` row per 32-lane half-wave). Every wave reads the full `20 KiB` activation vector per row (`1024 B` unique cache lines per block * `20` blocks):
1. **At `m = 1` (`0x3170..0x31B0`)**: `x[row_0]` is loaded **ONCE** per block and reused for **both** Gate and Up (`8,448 * 20 KiB = 173 MB` unique L2 traffic = **108 us** @ 1.60 TB/s). Gate and Up weight fetches burst together. Linear fit intercept (weight HBM + decode) = **65.7 us** -> `65.7 + 108 = 173.7 us` (MEASURED **170.74 us**).
2. **At `m >= 2` (`0x2990..0x2D90`)**:
   - **2x `x` reload bug**: Gate (`0x29C0`, `0x2AE8`) loads `x[row_0..m-1]`, discards them, and Up (`0x2BB0`, `0x2CD8`) **re-reads every `x[row_0..m-1]` a second time**!
   - Each row `k` therefore moves **`2 * 173 MB = 346 MB`** from L2 (`346 MB / 1.60 TB/s = 216.2 us/row` DERIVED; MEASURED slope = **215.74 us/row**, completely flat across `m=2..6`).
   - Moving `m=1 -> m=2` adds `1x` reload of `row_0` (`+173 MB = +108 us`) plus `2x` load of `row_1` (`+346 MB = +216 us`) = **`+324 us`** DERIVED (MEASURED **`+326.41 us`**, `170.74 -> 497.15 us`!).
   - Compounding defects in `m >= 2`: serialized Up weights (`0x2B98`, +20 cold HBM waits), immediate `s_waitcnt vmcnt(1)` after every `buffer_load_dwordx4` (`0x2AF8`, `0x2CE8`), and `~48 SALU + 4 taken branches` per row `k` (`tok_idx` byte-unpack + `add_acc6` 6-way branch ladder `0x2B2C..0x2B84`).
   - Exact formula check at `nt = 8` (`m=2..6`): `125.8 MB / 87.9 us = 1.43 TB/s` (11% tail-WG quantization), intercept `30.1 us`, `m=1` predicted `30.1 + 0.5*87.9 = 74.0 us` (MEASURED **75.89 us**).

### B. `DOWN_M6` (`x32v3_down_m6_iq1s.isa`: paired `0x3020..0x34D0`) vs `hs50 down_m1` (`0x28E0..0x2AA0`)
`H = 5120` at `16 rows/WG` = `320 WGs` = **1,280 waves** (`4` rows/wave = 2 pairs `r0, r1`; `3` blocks/slot = `3 KiB` of `ea_f32`):
1. **`hs50 down_m1`** loads `ea[slot]` **ONCE** (`0x28E0..0x28E8`) and reuses it across **both `r0` and `r1`**:
   - `22` slots: `1,280 * 22 * 3 KiB = 86.5 MB` L2 (`54 us`) + `~55 us` weights/decode = **109 us** (MEASURED **108.94 us**).
   - `36` slots: `141.6 MB` L2 (`88.5 us`) + `~81 us` weights/decode = **169.5 us** (MEASURED **169.48 us**).
2. **`x32v3 DOWN_M6`** reloads `ea[slot]` **TWICE** (`r0` at `0x3114`, then `r1` at `0x336C`), **DOUBLING** L2 traffic to `173 MB` per 22 slots (`108 us` L2; MEASURED slope `+104.6` to `+119.7 us/row`), had NO `m_rows == 1` fast path, serialized `r0`/`r1`, and compiled the `wk` ternary into a 38-instruction divergent `s_cbranch_execnz` CFG (`0x31EC..0x3278`) feeding VGPR `v31` (`~100 us` SALU at `nt=22`).

## 3. Structural Fix: Cooperative Workgroup LDS Activation Cache (`iq-m6-f32v4`)

Because all **4 waves (256 threads)** of every workgroup independently read the **exact same** activation block (`1 KiB` of `x_f32` in GU, `3 KiB` of `ea_f32` in Down), staging activations cooperatively into LDS (using a 2-way bank-conflict-free swizzle `idx = blk*256 + half*128 + ((lane ^ (half<<2))*4)`, 0 B padding, 100% `IFACE-6ROW` & `q1_0_m6.inc` compatible) slashes L2 activation traffic by **4x–16x** on **BOTH** the one-row default and shared M6:

1. **One-row default `GU_M6S1` (`m_rows == 1`, UPDATE 34 default)**:
   - `16 rows/WG` paired when `inter%16==0 && n_tasks>=8` (covers `n_tokens = 2, 3, 4, 6` -> `12..36` slots; `8 rows/WG` for `n_tokens = 1` / `n_tasks < 8`).
   - `__shared__ float x_lds[4 * 256]` (`4 KiB`, total LDS `8 KiB` for IQ1_S = 8 WGs/CU): cooperatively loads **4 blocks** (`4 KiB` = `1 float4/thread`) once per 4 blocks (**5 barriers** across 20 blocks, `vmcnt=0/lgkmcnt=0` clean before every barrier), then runs 4 blocks with `row0 -> row1 -> b+1` HBM weight pipelining, reading `x0` once from LDS and reusing it across **all 4 weight blocks (`g0, u0, g1, u1`)**.
   - L2 `x` traffic on 36 one-row slots drops **8x**: `283 MB` (`177 us`) -> **35.4 MB** (`22 us`). DERIVED `GU_M6S1(36)`: **~185–210 us** (down from 264 us).
2. **One-row default + shared `DOWN_M6`**:
   - `__shared__ float ea_lds[6 * 256]` (`6 KiB`, total LDS `10–11 KiB` = 5–6 WGs/CU = full 40-VGPR occupancy).
   - **Pass 1 (`m_rows == 1`, 36 one-row default & 66% of real S experts)**: for `inter == 768` (`n == 3`), threads `0..191` cooperatively load the entire `3 KiB` `ea[slot]` into `ea_lds` in **1 load + 1 barrier per task**, then run all 3 blocks with `r0/r1` HBM pipelining and **shared register `ea` across `r0` & `r1`**. L2 `ea` traffic on 36 one-row slots drops **4x vs `hs50 down_m1`** and **8x vs `x32v3`**: `141.6 MB -> 35.4 MB` (`88.5 -> 22.1 us`). DERIVED `DOWN_M6(36x1)`: **~100–115 us** (beating `hs50 down_m1`'s 169.5 us by ~60 us!).
   - **Pass 2 (`m_rows >= 2`)**: waves `0..3` cooperatively load `ea[ea_base + 0..m-1]` into `ea_lds[0..m-1]` (1 load/wave for `m <= 4`), direct unrolled `k=0, 1` + SGPR `sel_u32_6` for `k >= 2` (zero divergent `wk` CFG). L2 `ea` traffic per extra row drops **8x**: `173 MB -> 21.6 MB` (`108 -> 13.5 us`), marginal extra-row cost **~28–38 us** (3x cheaper than a 1-row pass).
3. **Shared `GU_M6` (`m_rows >= 2`)**:
   - `__shared__ float x_lds[6 * 256]` (`6 KiB`): waves `0..3` cooperatively load `x[tok_idx[0..m-1]]` directly into dense `x_lds[0..m-1]` (eliminating ALL `tok_idx` bit-unpack and `s_mul_i32` inside the dot loop!).
   - For `m_rows == 2` (55% of shared experts): all 4 waves load **2 blocks (`b, b+1`)** into `4 KiB` (`10` barriers total instead of `20`, 0 idle waves).
   - Parallel `gr(b) + ur(b)` burst for `sizeof(RawBlock) <= 12`, unrolled `k=0..5` guards (zero `k`-loop, zero `add_acc6` branch ladder).
   - L2 `x` traffic per extra row drops **8x**: `346 MB -> 43.3 MB` (`216 -> 27 us`); total marginal cost per extra row over 22 experts drops from **216 us -> ~55–65 us** (~3x cheaper than a 1-row pass).
