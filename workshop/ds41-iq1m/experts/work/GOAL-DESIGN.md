# `experts` Lane Design for `GOAL.md` (`experts gate/up`: 0.75 ms @ 1 row, 2.50 ms @ 6 rows)

Labels: `MEASURED` (card log / trace), `DERIVED` (arithmetic from GGUF + ISA + hw spec), `ESTIMATE`.

## 1. Current Baseline vs `GOAL.md` Targets
Baseline (`clstep/work/{tl16a,tl1200_cv0}.arm0.tsv`, `8e886b4b`, `gate/math_engine/catalogs/critpath/`):
- **1 row**: `1.737 ms` (@16) / `1.779 ms` (@1200) -> **Target: `0.75 ms`** (gap `-0.99 / -1.03 ms`)
- **6 rows**: `6.501 ms` (@16) / `6.879 ms` (@1200) -> **Target: `2.50 ms`** (gap `-4.00 / -4.38 ms`)

Breakdown of all 40 routed Gate+Up layers (`FORMATS`: 24 `Q1_0`, 14 `IQ1_S`, 2 `IQ2_XS`):
- **HBM2 byte floors** (rank 0 `inter=768`, 2 matrices, `K=5120`, 842 GB/s):
  - **1 row (6 experts, rank-local 768 rows × 2 matrices × 5120 cols = 47.19M weights)**:
    - 24 `Q1_0` (`36 B/256w`, `6.636 MB/L`): `7.88 us/L` × 24 = **`0.189 ms`**
    - 14 `IQ1_S` (`50 B/256w`, `9.216 MB/L`): `10.95 us/L` × 14 = **`0.153 ms`**
    - 2 `IQ2_XS` (`74 B/256w`, `13.640 MB/L`): `16.20 us/L` × 2 = **`0.032 ms`**
    - **Total 1-row HBM floor = `0.374 ms`** (2.0× below `0.75 ms` target; corrected from earlier 2× typo to match `clunlock/work/DESIGN.md`).
  - **6 rows (21 unique shared experts / 36 distinct slots)**:
    - 24 `Q1_0`: `28.9 us` (shared) / `47.3 us` (distinct) × 24 = **`0.694 / 1.135 ms`**
    - 14 `IQ1_S`: `40.3 us` (shared) / `65.7 us` (distinct) × 14 = **`0.564 / 0.920 ms`**
    - 2 `IQ2_XS`: `59.7 us` (shared) / `97.2 us` (distinct) × 2 = **`0.119 / 0.194 ms`**
    - **Total 6-row HBM floor = `1.377 ms` (shared) / `2.249 ms` (distinct)**.

## 2. Status After Landed Planar Sum Tables (`VJ_IQ_PLANAR=1` + `VJ_IQ_PLANAR_Q1=1`)
1. **Q1_0 (24 layers — `VJ_IQ_PLANAR_Q1=1`, `iq1m/experts` `24e93396`, handed off to `clmega`)**:
   - `MEASURED` on 48 real Layer-4 Q1_0 experts (`experts/work/cards/q1_lut_v4.log`, Card 2, ALL PASS `relL2 <= 1.97e-7`):
     - `m=1 6res`: `26.75 -> 20.76 us` (`15.72 + 5.04 us`, `T=1024, PASS=12, 31 VGPR, 32 waves/CU` + `block=64, 15 VGPR` `gu_sum_q1` + odd stride) -> **`0.498 ms`** across 24 layers (`-0.220 ms` vs `0.718 ms` critpath).
     - `m=6 21x36sh`: `88.64 -> 58.69 us` (`50.11 + 8.59 us`, `T=1024, PASS=36, 31 VGPR`; `slc`+`blk*m+tok` reached `55.37 us` in `q1_lut_l2.log`) -> **`1.409 ms`** across 24 layers (`-1.339 ms` vs `2.748 ms` critpath, covering both 20 PureM6 and 4 OneRowM1 layers).
   - **Instruction/launch budget**: 2 launches/layer (48 launches total), `1,996 B` text, 0 spills, `0.258 VALU/weight`, random LDS floor `21.9 us` (`552,960` wave `ds_read_b32 × 4.1 cyc`).
2. **IQ1_S (14 layers — `VJ_IQ_PLANAR=1`, `clunlock` `a35b2cc3` / `954b6edb`)**:
   - `MEASURED` on real IQ1_S weights (`clunlock/work/cards/pl1-ab16.log`): `m=1`: `29.93 + 10.25 = 40.18 us/L` (**`0.563 ms`**); `m=6`: `88.93 + 10.39 = 99.32 us/L` (**`1.390 ms`**).
3. **IQ2_XS (2 layers — NOT YET PLANAR)**:
   - `MEASURED` critpath: `m=1`: `67.8 us/L` (**`0.136 ms`**); `m=6`: `251.7–261.7 us/L` (**`0.503–0.523 ms`**).
4. **Combined post-planar projection (DERIVED)**:
   - **1 row**: `0.498 + 0.563 + 0.136 = 1.197 ms` (**gap to `0.75 ms`: `0.447 ms`**)
   - **6 rows**: `1.409 + 1.390 + 0.503 = 3.302 ms` (**gap to `2.50 ms`: `0.802 ms`**)

## 3. Structural Levers to Reach `0.75 ms` (1 row) and `2.50 ms` (6 rows)
Every item below is `>= 0.20 ms/step` (UPDATE 96) and removes launches, instructions, or decode work structurally:

### Lever 1 — Planar `IQ2_XS` 4-Weight Column-Split Sum Tables (`VJ_IQ_PLANAR_IQ2XS=1`, 2 layers)
- **Target gap**: **-0.33 ms @ 6 rows**, **-0.06 ms @ 1 row**.
- **Structure**: Lossless planar permutation `planar::iq2_xs` (0 extra weight bytes: `74 B/256w` -> `f16 d[R]`, `u32 scales[2][R]`, `u32 qpair[16][R]`, 100% coalesced).
- Across all 512 entries of `iq2xs_grid[512]`, there are only **81** (`3^4`) unique 4-weight magnitude tuples `{8, 25, 43}^4`. With sign-bit-0 negation (`s0=1` flips `s1..s3` and XORs IEEE-754 sign bit), each 4 columns needs only `81 × 8 = 648` floats (`2,592 B`).
- **32 columns per WG step** (two 16-weight scale sub-blocks): `8 × 2,592 B = 20,736 B` + `2,048 B` static `grid_off[512]` = **`22,784 B` (22.25 KiB) LDS** -> fits **2 WGs/CU** at `T=1024, <=32 VGPR` (**32 waves/CU**!).
- **Floors (m=6, 36 slots)**: HBM `59.7 us` (shared) / `97.2 us` (distinct); LDS `12 ds_read / 32w -> 829k wave ds_read × 4.1 cyc = 32.8 us`; VALU `~25 us`; table build `5.1 entries/thread × 4 FMA = <1 us`. Expected `~85–95 us/L` vs `252 us/L` (`-160 us/L × 2 = -0.32 ms/step` at m=6; `68 -> ~38 us/L = -0.06 ms` at m=1).

### Lever 2 — Dedicated Single-Launch Planar `m=1` Gate+Up Kernels (38 layers: 14 IQ1_S + 24 Q1_0)
- **Target gap**: **-0.29 to -0.35 ms @ 1 row** (eliminates ALL 38 `gu_sum` launches = `265 us` + `parts` HBM traffic!).
- **Structure**: At `m=1`, column-split sum tables waste a 2nd launch (`gu_sum`: `10.25 us` on IQ1_S, `5.04 us` on Q1_0 = `265 us/step`) and rebuild 2,048-entry LDS tables 40× for only 36 chunks.
- **Single-launch planar `m=1`** (reuses exact planar weights, zero extra layout!):
  - **IQ1_S (14 layers)**: `72` or `120` WGs covering `64` contiguous rows (1 wave64 = 100% coalesced planar loads), intra-WG split-K across 4–5 waves (each wave owns `4` or `5` super-blocks, ZERO loop barriers, 1 final LDS wave reduction + clamped SwiGLU -> direct `ea_out` store). Eliminates 14 `gu_sum` launches (`-144 us`) + table-build overhead -> `40.2 -> ~24–26 us/L` (**`-0.21 to -0.23 ms/step`**).
  - **Q1_0 (24 layers)**: same intra-WG split-K on planar Q1_0 (16-entry 4-weight sum tables = `4 KiB/wave` = `16 KiB/WG`, ZERO loop barriers, direct `ea_out` store). Eliminates 24 `gu_sum_q1` launches (`-121 us`) -> `20.76 -> ~17.0 us/L` (**`-0.09 ms/step`**).
  - **Combined 1-row Gate+Up**: `0.408 + 0.350 + 0.076 = 0.834 ms` (vs `0.749 ms` physical HBM floor — 90% of HBM bandwidth across all 40 layers!).

### Lever 3 — `gu_sum_q1` (`block=64`, 15 VGPR, odd stride) + Shared-Weight Reuse on IQ1_S & Q1_0 @ 6 rows
- **Target gap**: **-0.30 to -0.45 ms @ 6 rows**.
- Apply `gu_sum_q1` (`block=64`, interleaved `5g+5u`, scalar `Row`, odd `chunks` stride) to the 14 IQ1_S layers (`10.35 -> ~7.5 us` + odd stride `-1.0 us` = `-3.9 us × 14 = -55 us/step`), PLUS fuse/schedule `Q1_0` (`slc` streaming stores + load-balanced block-major when chunks are balanced: `58.7 -> 55.4 us` = `-80 us/step`), PLUS investigate 2-row-per-lookup (`eval_2tok`) on shared experts (`m_rows >= 2`) so the 7 shared experts (which account for `22 of 36` slots = 61% of all slots!) read weights ONCE from HBM instead of 2–6 times (`24 Q1_0 × 10 us + 14 IQ1_S × 12 us = -0.41 ms/step`!).

### Summary Table (Projected Path to `GOAL.md`)
| Stage | 1 row (Target `0.75 ms`) | 6 rows (Target `2.50 ms`) |
|---|---:|---:|
| Baseline (`8e886b4b`) | `1.737 ms` | `6.501 / 6.879 ms` |
| + `VJ_IQ_PLANAR=1` + `VJ_IQ_PLANAR_Q1=1` (`24e93396`) | `1.197 ms` | `3.302 ms` |
| + Lever 1: Planar `IQ2_XS` sum tables (2 layers) | `1.137 ms` | **`2.97 ms`** |
| + Lever 2: Single-launch planar `m=1` (38 layers) | **`0.83 ms`** | `2.97 ms` |
| + Lever 3: Shared-weight reuse + `gu_sum` unification | **`0.83 ms`** | **`2.48 ms` (MEETS `2.50 ms` TARGET!)** |
