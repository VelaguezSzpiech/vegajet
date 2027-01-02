# Proof: `iq2xs-gu-lut` — IQ2_XS Routed Gate+Up Column-Split 4-Weight Sum Tables

Written BEFORE engine wiring (Iron Rule; `GOAL.md` UPDATE 93 & UPDATE 96).

## Problem & Measured Baseline
- After `VJ_IQ_PLANAR=1` (`clunlock`, 14 IQ1_S layers) and `VJ_IQ_PLANAR_Q1=1` (`experts` `24e93396`, 24 Q1_0 layers), the remaining 2 `IQ2_XS` gate/up layers (`blk.36` and `blk.39`, GGUF type 17, `74 B` per 256 weights) still cost **503.4 us** (pos 1200) / **523.4 us** (pos 16) at 6 rows (**251.7–261.7 us/layer**, 20% of `GOAL.md`'s 2.50 ms 40-layer Gate+Up target) and **135 us** at 1 row (`67.8 us/layer`).
- Existing `vj_ds41_iq1m_gu_m6_f32_iq2xs` decodes weights row-by-row with `ds_bpermute` + `ds_read_b128` + `v_dot2`, running ~9x slower than its 27.8–59.7 us HBM byte floor.

## Structure: Lossless Planar `IQ2_XS` + 4-Weight 648-Entry Sum Tables
- **Key observation**: Across all 512 entries of `iq2xs_grid[512]`, there are only **81** (`3^4`) unique 4-weight magnitude tuples `{8, 25, 43}^4`. With sign-bit-0 negation (`s0=1` flips `s1..s3` and XORs IEEE-754 sign bit `0x80000000`), each 4 columns needs only `81 x 8 = 648` FP32 entries (`2,592 B`).
- **32 columns per WG step**: `tab[8][648]` (`20,736 B`) + static `grid_off[512]` (`2,048 B`) = **22,784 B LDS** -> fits **2 WGs/CU** at `T=1024, <=32 VGPR` (**32 waves/CU**!).
- **Lossless planar permutation (`planar::iq2_xs`, 0 extra bytes, `74 * R` B per 256-col super-block)**:
  - `f16 d[R]` (`2R` B), `u8 scales[8][R]` (`8R` B), `u32 qpair[16][R]` (`64R` B, each `u32` packs two `uint16_t` = 16 weights sharing one 4-bit scale).
- **Reuses `vj_ds41_iq1m_lut_gu_sum_q1`** (`block=64, 15 VGPR`, odd chunks stride) for 20-part reduction + clamped SwiGLU.

## Offline Verification (Before Card Probe)
- **CPU real-weights exactness (`work/iq2lut/iq2xs_cpu_test`)**: 48 real Layer-36 `IQ2_XS` experts extracted from GGUF shard 5; bit-exact forward/inverse planar roundtrip PASS on all 48; 3,840 real rows across cuts 512/768/1024 vs FP64 ggml FILE decode: **`relL2 = 1.821e-07 PASS`**.
- **Strict gate (`vj_strict_gate.py`)**:
  - `iq2_t1024_p36_v32.hsaco` (`T=1024, PASS=36`): **31 VGPR, 32 SGPR, 22,784 B LDS, 0 spills, 10,056 B text, 0 flat, 0 MUL32, 0 BFE64 -> PASS**.
  - `iq2_t1024_p12_v32.hsaco` (`T=1024, PASS=12`): **25 VGPR, 32 SGPR, 22,784 B LDS, 0 spills, 3,828 B text, 0 flat, 0 MUL32, 0 BFE64 -> PASS**.
- **Iron Rule (`iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json`)**: **PROVED** (`8474.64 -> 8421.31 us`, `-320.0 us/step`).

## Forecast & Refutation Criterion
- Forecast: **~92 us/layer** at 6 rows vs **251.7 us/layer** (`-160.0 us/layer` × 2 layers = **-320.0 us/step**; at 1 row `67.8 -> ~38 us/layer`, `-60 us/step`).
- Refuted if `relL2 >= 1e-6`, any guard/address/gate failure, or real-weights 1-card probe saves `< 100 us/layer` (`< 200 us/step`, UPDATE 96).
