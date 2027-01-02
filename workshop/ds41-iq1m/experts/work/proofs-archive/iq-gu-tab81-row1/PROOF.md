# Proof `iq-gu-tab81-row1`: One-Row IQ1_S 81-Entry 4-Trit LDS Table Gate+Up

## Why Stationary-`x` v3 Stopped at `42.04 us` (Corrected Model)
- `row1_v3` (`s1_m0_a1`, 47 VGPR, `3.0/CU`) dropped 6-slot IQ1_S GU from `62.32 us` to **`42.04 us`** (`-20.3 us`, `relL2 = 2.35e-7`).
- Linear regression (`rpg=26` vs `rpg=32`) + ISA count (`125` insts/row) proved it is **issue-slot bound**:
  - `30.2 us` total issue floor (`48` VALU for `v_dot2 + v_perm`, `12` VALU for per-row DPP, `22` index, `16` scale, `27` overhead, plus `16/15` 5-wave SIMD imbalance) + `6.7 us` stalls + `5.2 us` prologue/launch = `42.1 us`.
- Reaching `<= 35 us` (UPDATE 59 target) requires cutting the inner-loop instruction count by >2x.

## New Structure: 81-Entry 4-Trit Bank-Conflict-Free LDS Table
Why the coordinator's earlier 81-entry table (UPDATE 44/45) failed on 6 rows (`270 us` build cost): it built `81` entries across `1024` inputs (`4,320` builds) for only `32` rows per WG.
For **one row (6 slots = 4,608 output rows = 9,216 weight rows)** sharing **one single `x[5120]`**:
- Per 256-weight superblock (`32` lanes = 8 weights/lane = two 4-trit groups):
  - `float tab[2][81][32]` = `20,736 B`, stride `128 B` -> lane `t` always reads bank `t` (**0 bank conflicts**, `2.15` cyc/read!).
  - `uint32_t pair81[2048]` = `8,192 B`, loaded once per WG (low 16 bits = `k0*128`, high 16 bits = `k1*128`).
  - `sx8 = 0.125f * (tab[0][80][t] + tab[1][80][t])` computed free from entry `80` (`+1,+1,+1,+1`)!
- Low half-wave (lanes `0..31`) computes Gate and high half-wave (lanes `32..63`) computes Up for `kSteps = 5` rows, accumulating in registers across all 20 superblocks (zero `part[]` LDS, single `sum32` + SwiGLU at the end!).
- All `5` rows of a superblock are batched (`15` VMEM loads -> `5` `pair81` LDS reads -> `10` `tab` LDS reads -> `5` FP32 FMAs; UPDATE 45 batching lesson).
- Two power-of-2 wave layouts (zero SIMD imbalance, `4 waves/SIMD`, `<= 64 VGPR` free):
  - **Arm A (`t512`):** `512` threads (`8` waves), `28,928 B` LDS (`2 WGs/CU` = `120` WGs = `16` waves/CU), `40` rows/WG (`20` WGs/slot * `6` = `120` WGs exact). Table build: `7.7 us` LDS.
  - **Arm B (`t1024`):** `1024` threads (`16` waves), **double-buffered `tab[2]`** (`49,664 B` <= `64 KiB` LDS -> `1 WG/CU` = `60` WGs = `16` waves/CU, **1 barrier/block**), `80` rows/WG (`10` WGs/slot * `6` = `60` WGs exact). Table build: **`3.9 us` LDS** (`1,200` builds total!).

## Exact Cycle Floors (`ops1.log`) & Forecast
- Inner loop per 32 weights (equivalent to v3's 125 insts): **~62 insts** -> **`13.8 us` issue floor** (`0 v_dot2`, `0 v_perm`, `0 loop DPP`).
- Inner-loop LDS: `4.06 + 2.15 + 2.15 = 8.36 cyc/8w` -> **`7.4 us`**; total LDS = **`11.3 us`** (`t1024`) / **`15.1 us`** (`t512`).
- HBM floor: `9.216 MB / 841.87 GB/s` = **`10.95 us`**.
- **Forecast:** **`~26.0 us`** (`13.8 us` loop issue + `2.5 us` build VALU + `~9.7 us` stalls/barriers/launch), beating the `35 us` target by `~9 us` (`-36 us/layer` on 14 IQ1_S layers -> `ram-prove`: `22295.8 -> 21719.8 us/tok`, `-576 us/tok`).
- **Refuted if:** `relL2 >= 1e-6`, strict/compiler gate fails, or same-card A/B measured time is `> 35 us`.

## Card Results (REFUTED)
- **Card 2 (`cards/tab81_v1.log`, 150 ms rests, same-card A/B/A):**
  - Baseline: `gu_m1 = 62.64 / 63.14 us`, `gu_m6_m1 = 63.31 / 63.25 us`.
  - `w8_s5` (`512t`, `2.0/CU` = 120 WGs, `42 VGPR`, `28.9 KiB`): **`62.44 us`** (`relL2 = 1.77e-7` PASS).
  - `w8_s4` (`512t`, `2.4/CU` = 144 WGs, `38 VGPR`, `28.9 KiB`): **`89.17 us`** (`relL2 = 1.77e-7` PASS).
  - `w16_s5_db` (`1024t`, `1.0/CU` = 60 WGs, `41 VGPR`, `49.7 KiB` double-buf): **`53.89 us`** (`relL2 = 1.77e-7` PASS).
  - `w16_s5_sb` (`1024t`, `1.0/CU` = 60 WGs, `40 VGPR`, `28.9 KiB` single-buf): **`58.14 us`** (`relL2 = 1.77e-7` PASS).
- **Verdict: REFUTED** (`53.89 us > 35 us` target and slower than stationary-`x` `row1_v3` `42.04 us`).
- **Model correction:** `tab81` suffered 20 per-superblock barriers + 20 un-pipelined `vmcnt(0)` HBM fetches + 20 table builds (`w8_s5` with 2x builds was `+8.55 us` slower than `w16_s5_db`), outweighing its lower dot ALU count. Stationary-`x` (`row1`, zero loop barriers, zero table rebuilds, half-row prefetch) is the winning structure; `tab81` source dropped.

